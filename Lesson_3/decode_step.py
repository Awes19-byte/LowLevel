"""
Rung 3 — a decode step you fully control, so the profile has no excuses in it.

Random weights. We are timing shapes, not generating text.

Three KV cache strategies, because the difference between them is the single
largest unforced error in naive JAX inference code, and you should see it in a
trace rather than read about it:

  concat    jnp.concatenate([cache, new]) every step. Grows, reallocates.
  scatter   preallocated buffer, .at[t].set(). No donation.
  donated   same, with donate_argnums so XLA can alias in place.

Predict the relative cost of all three at kv_len 32768 before running.

    python decode_step.py --kv-len 8192 --cache-mode donated
    python decode_step.py --kv-len 8192 --cache-mode donated --profile prof/
    python decode_step.py --sweep
"""

import argparse
import functools
import time

import jax
import jax.numpy as jnp
import numpy as np


CFG = dict(d_model=2048, n_layers=16, n_heads=32, n_kv_heads=8, d_head=64,
           d_ff=8192, vocab=128256)


def init_params(cfg, key, dtype=jnp.bfloat16):
    d, H, Hk, dh, F = (cfg["d_model"], cfg["n_heads"], cfg["n_kv_heads"],
                       cfg["d_head"], cfg["d_ff"])
    ks = jax.random.split(key, cfg["n_layers"] * 7 + 2)
    i = 0

    def rnd(*shape):
        nonlocal i
        x = jax.random.normal(ks[i], shape, dtype=jnp.float32) * 0.02
        i += 1
        return x.astype(dtype)

    layers = []
    for _ in range(cfg["n_layers"]):
        layers.append(dict(
            wq=rnd(d, H * dh), wk=rnd(d, Hk * dh), wv=rnd(d, Hk * dh),
            wo=rnd(H * dh, d),
            w_gate=rnd(d, F), w_up=rnd(d, F), w_down=rnd(F, d),
            n1=jnp.ones(d, dtype), n2=jnp.ones(d, dtype),
        ))
    return dict(embed=rnd(cfg["vocab"], d), layers=layers,
                nf=jnp.ones(d, dtype))


def init_cache(cfg, batch, kv_len, dtype=jnp.bfloat16):
    shape = (cfg["n_layers"], batch, kv_len, cfg["n_kv_heads"], cfg["d_head"])
    return dict(k=jnp.zeros(shape, dtype), v=jnp.zeros(shape, dtype))


def rmsnorm(x, w):
    return (x * jax.lax.rsqrt(
        jnp.mean(x.astype(jnp.float32) ** 2, -1, keepdims=True) + 1e-5
    ).astype(x.dtype)) * w


def rope(x, pos, dh):
    half = dh // 2
    freq = 1.0 / (500000.0 ** (jnp.arange(half, dtype=jnp.float32) / half))
    ang = pos.astype(jnp.float32)[:, None] * freq[None, :]
    c, s = jnp.cos(ang)[:, None, :], jnp.sin(ang)[:, None, :]
    x1, x2 = x[..., :half].astype(jnp.float32), x[..., half:].astype(jnp.float32)
    return jnp.concatenate([x1 * c - x2 * s, x1 * s + x2 * c], -1).astype(x.dtype)


def attend(q, k, v, pos, kv_len, n_heads, n_kv_heads, dh):
    B = q.shape[0]
    rep = n_heads // n_kv_heads
    k = jnp.repeat(k, rep, axis=2)
    v = jnp.repeat(v, rep, axis=2)
    q = q.reshape(B, n_heads, dh)
    logits = jnp.einsum("bhd,bthd->bht", q, k).astype(jnp.float32) * (dh ** -0.5)
    mask = jnp.arange(kv_len)[None, None, :] <= pos[:, None, None]
    logits = jnp.where(mask, logits, -jnp.inf)
    w = jax.nn.softmax(logits, -1).astype(v.dtype)
    return jnp.einsum("bht,bthd->bhd", w, v).reshape(B, n_heads * dh)


def _layer(p, x, kc, vc, pos, cfg, kv_len):
    H, Hk, dh = cfg["n_heads"], cfg["n_kv_heads"], cfg["d_head"]
    B = x.shape[0]
    h = rmsnorm(x, p["n1"])
    q = rope((h @ p["wq"]).reshape(B, H, dh), pos, dh).reshape(B, H * dh)
    kn = rope((h @ p["wk"]).reshape(B, Hk, dh), pos, dh)
    vn = (h @ p["wv"]).reshape(B, Hk, dh)
    kc = kc.at[:, pos[0]].set(kn)
    vc = vc.at[:, pos[0]].set(vn)
    a = attend(q, kc, vc, pos, kv_len, H, Hk, dh)
    x = x + a @ p["wo"]
    h = rmsnorm(x, p["n2"])
    x = x + (jax.nn.silu(h @ p["w_gate"]) * (h @ p["w_up"])) @ p["w_down"]
    return x, kc, vc


@functools.partial(jax.jit, static_argnames=("cfg_key", "kv_len"),
                   donate_argnums=(2,))
def step_donated(params, tok, cache, pos, cfg_key, kv_len):
    return _run(params, tok, cache, pos, dict(cfg_key), kv_len)


@functools.partial(jax.jit, static_argnames=("cfg_key", "kv_len"))
def step_plain(params, tok, cache, pos, cfg_key, kv_len):
    return _run(params, tok, cache, pos, dict(cfg_key), kv_len)


def _run(params, tok, cache, pos, cfg, kv_len):
    x = params["embed"][tok]
    ks, vs = [], []
    for i, p in enumerate(params["layers"]):
        x, kc, vc = _layer(p, x, cache["k"][i], cache["v"][i], pos, cfg, kv_len)
        ks.append(kc)
        vs.append(vc)
    x = rmsnorm(x, params["nf"])
    logits = x @ params["embed"].T
    return logits.argmax(-1), dict(k=jnp.stack(ks), v=jnp.stack(vs))


@functools.partial(jax.jit, static_argnames=("cfg_key",))
def step_concat(params, tok, cache, pos, cfg_key):
    cfg = dict(cfg_key)
    kv_len = cache["k"].shape[2] + 1
    x = params["embed"][tok]
    ks, vs = [], []
    H, Hk, dh = cfg["n_heads"], cfg["n_kv_heads"], cfg["d_head"]
    B = x.shape[0]
    for i, p in enumerate(params["layers"]):
        h = rmsnorm(x, p["n1"])
        q = rope((h @ p["wq"]).reshape(B, H, dh), pos, dh).reshape(B, H * dh)
        kn = rope((h @ p["wk"]).reshape(B, Hk, dh), pos, dh)
        vn = (h @ p["wv"]).reshape(B, Hk, dh)
        kc = jnp.concatenate([cache["k"][i], kn[:, None]], axis=1)
        vc = jnp.concatenate([cache["v"][i], vn[:, None]], axis=1)
        a = attend(q, kc, vc, pos, kv_len, H, Hk, dh)
        x = x + a @ p["wo"]
        h = rmsnorm(x, p["n2"])
        x = x + (jax.nn.silu(h @ p["w_gate"]) * (h @ p["w_up"])) @ p["w_down"]
        ks.append(kc)
        vs.append(vc)
    x = rmsnorm(x, params["nf"])
    return (x @ params["embed"].T).argmax(-1), dict(k=jnp.stack(ks),
                                                    v=jnp.stack(vs))


def run(cfg, batch, kv_len, mode, iters=30, warmup=5, profile=None):
    key = jax.random.PRNGKey(0)
    params = init_params(cfg, key)
    cfg_key = tuple(sorted(cfg.items()))
    tok = jnp.zeros((batch,), jnp.int32)
    pos = jnp.full((batch,), kv_len - 1, jnp.int32)

    if mode == "concat":
        cache = init_cache(cfg, batch, kv_len - 1)
        fn = lambda c: step_concat(params, tok, c, pos, cfg_key)
    else:
        cache = init_cache(cfg, batch, kv_len)
        base = step_donated if mode == "donated" else step_plain
        fn = lambda c: base(params, tok, c, pos, cfg_key, kv_len)

    # In donated mode the input buffer is consumed, so the returned cache must
    # be threaded forward. That is exactly what makes it free. In the other two
    # modes the input survives, which is exactly what makes them expensive.
    def once(c):
        out, c2 = fn(c)
        return out, (c2 if mode == "donated" else c)

    for _ in range(warmup):
        out, cache = once(cache)
    jax.block_until_ready(out)

    if profile:
        jax.profiler.start_trace(profile)

    t0 = time.perf_counter()
    for _ in range(iters):
        out, cache = once(cache)
    jax.block_until_ready(out)
    dt = (time.perf_counter() - t0) / iters

    if profile:
        jax.profiler.stop_trace()
    return dt


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--batch", type=int, default=1)
    ap.add_argument("--kv-len", type=int, default=8192)
    ap.add_argument("--cache-mode", default="donated",
                    choices=["concat", "scatter", "donated"])
    ap.add_argument("--profile", default=None)
    ap.add_argument("--iters", type=int, default=30)
    ap.add_argument("--sweep", action="store_true")
    ap.add_argument("--tiny", action="store_true",
                    help="shrink the config so this runs on CPU for a smoke test")
    args = ap.parse_args()

    cfg = dict(CFG)
    if args.tiny:
        cfg.update(d_model=256, n_layers=2, n_heads=4, n_kv_heads=2,
                   d_head=64, d_ff=512, vocab=1024)

    print(f"device: {jax.devices()[0].device_kind}")

    if args.sweep:
        print(f"\n{'kv_len':>8} {'concat':>12} {'scatter':>12} {'donated':>12}")
        for kv in [1024, 2048, 8192, 32768]:
            row = [f"{kv:>8}"]
            for m in ["concat", "scatter", "donated"]:
                try:
                    dt = run(cfg, args.batch, kv, m, iters=10)
                    row.append(f"{dt*1e3:>11.3f}m")
                except Exception as e:
                    row.append(f"{type(e).__name__:>12}")
            print(" ".join(row))
        return

    dt = run(cfg, args.batch, args.kv_len, args.cache_mode,
             iters=args.iters, profile=args.profile)
    print(f"\nbatch {args.batch}  kv_len {args.kv_len}  mode {args.cache_mode}")
    print(f"  {dt*1e3:.3f} ms / step   {args.batch/dt:.1f} tok/s")
    if args.profile:
        print(f"  trace written to {args.profile}")
        print(f"  next: python attribute.py {args.profile} --step-ms {dt*1e3:.4f}")


if __name__ == "__main__":
    main()
