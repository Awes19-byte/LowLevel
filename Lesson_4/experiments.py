"""
Rung 4 — six controlled experiments.

Each is a set of variants that are algebraically identical. Your job, for every
one, is to predict BEFORE running:

  a) which variants compile to the same thing
  b) if they differ, which opcodes appear or disappear
  c) whether XLA's own flops and bytes-accessed numbers change

Then run it and see. The point is not to learn six facts about XLA. It is to
calibrate how much your Python structure survives the compiler, so that in
rung 5 you can tell the difference between work XLA left on the table and work
you are about to duplicate.

    python experiments.py --list
    python experiments.py qkv
    python experiments.py --all --dump hlo/
"""

import argparse
import functools
import os

import jax
import jax.numpy as jnp

from hlo_tools import analyze, compare


D, H, HK, DH, F = 512, 8, 2, 64, 1024
B, T = 4, 256
REP = H // HK


def _rand(key, *shape, dtype=jnp.bfloat16):
    return (jax.random.normal(key, shape, jnp.float32) * 0.02).astype(dtype)


K = jax.random.split(jax.random.PRNGKey(0), 12)


# --- E1: three ways to write rmsnorm -------------------------------------

def rms_a(x, w):
    v = jnp.mean(x.astype(jnp.float32) ** 2, -1, keepdims=True)
    return (x * jax.lax.rsqrt(v + 1e-5).astype(x.dtype)) * w


def rms_b(x, w):
    v = jnp.sum(x.astype(jnp.float32) ** 2, -1, keepdims=True) / x.shape[-1]
    return (x.astype(jnp.float32) / jnp.sqrt(v + 1e-5)).astype(x.dtype) * w


def rms_c(x, w):
    xf = x.astype(jnp.float32)
    return (xf * jax.lax.rsqrt(jnp.mean(xf * xf, -1, keepdims=True) + 1e-5)
            * w.astype(jnp.float32)).astype(x.dtype)


# --- E2: separate vs merged QKV projection --------------------------------

def qkv_separate(x, wq, wk, wv):
    return x @ wq, x @ wk, x @ wv


def qkv_merged(x, wqkv):
    o = x @ wqkv
    return (o[:, :H * DH],
            o[:, H * DH:H * DH + HK * DH],
            o[:, H * DH + HK * DH:])


def qkv_stacked(x, wq, wk, wv):
    w = jnp.concatenate([wq, wk, wv], axis=1)
    o = x @ w
    return (o[:, :H * DH],
            o[:, H * DH:H * DH + HK * DH],
            o[:, H * DH + HK * DH:])


# --- E3: expanding KV heads for GQA ---------------------------------------

def gqa_repeat(q, k):
    k = jnp.repeat(k, REP, axis=2)
    return jnp.einsum("bhd,bthd->bht", q, k)


def gqa_reshape(q, k):
    qr = q.reshape(q.shape[0], HK, REP, DH)
    return jnp.einsum("bgrd,btgd->bgrt", qr, k).reshape(q.shape[0], H, -1)


def gqa_broadcast(q, k):
    qr = q.reshape(q.shape[0], HK, REP, DH)
    kb = k[:, :, :, None, :]
    return jnp.einsum("bgrd,btgrd->bgrt", qr, jnp.broadcast_to(
        kb, kb.shape[:3] + (REP, DH))).reshape(q.shape[0], H, -1)


# --- E4: donation ---------------------------------------------------------

def cache_write(cache, new, pos):
    return cache.at[:, pos].set(new)


# --- E5: accumulation dtype ------------------------------------------------

def dot_f32(a, b):
    return jnp.dot(a, b, preferred_element_type=jnp.float32)


def dot_bf16(a, b):
    return jnp.dot(a, b, preferred_element_type=jnp.bfloat16)


def dot_default(a, b):
    return a @ b


# --- E6: writing the KV cache ---------------------------------------------

def kv_scatter(cache, new, pos):
    return cache.at[:, pos].set(new)


def kv_concat(cache, new, pos):
    return jnp.concatenate([cache[:, :-1], new[:, None]], axis=1)


# ---------------------------------------------------------------------------

def build():
    x = _rand(K[0], B, D)
    wq, wk, wv = _rand(K[1], D, H * DH), _rand(K[2], D, HK * DH), _rand(K[3], D, HK * DH)
    wqkv = jnp.concatenate([wq, wk, wv], axis=1)
    w = _rand(K[4], D)
    q = _rand(K[5], B, H, DH)
    k = _rand(K[6], B, T, HK, DH)
    cache = _rand(K[7], B, T, HK, DH)
    new = _rand(K[8], B, HK, DH)
    a = _rand(K[9], 512, 512)
    bmat = _rand(K[10], 512, 512)
    pos = 7

    return {
        "rmsnorm": [("mean+rsqrt", rms_a, (x, w), {}),
                    ("sum/sqrt", rms_b, (x, w), {}),
                    ("all-f32", rms_c, (x, w), {})],
        "qkv": [("three matmuls", qkv_separate, (x, wq, wk, wv), {}),
                ("one merged weight", qkv_merged, (x, wqkv), {}),
                ("concat then matmul", qkv_stacked, (x, wq, wk, wv), {})],
        "gqa": [("jnp.repeat", gqa_repeat, (q, k), {}),
                ("reshape einsum", gqa_reshape, (q, k), {}),
                ("explicit broadcast", gqa_broadcast, (q, k), {})],
        "donate": [("no donation", cache_write, (cache, new, pos), {}),
                   ("donate_argnums=(0,)", cache_write, (cache, new, pos),
                    {"donate_argnums": (0,)})],
        "accum": [("f32 accumulate", dot_f32, (a, bmat), {}),
                  ("bf16 accumulate", dot_bf16, (a, bmat), {}),
                  ("default", dot_default, (a, bmat), {})],
        "kvwrite": [("scatter", kv_scatter, (cache, new, pos), {}),
                    ("concat", kv_concat, (cache, new, pos), {})],
    }


NOTES = {
    "rmsnorm": "Predict: do all three fuse into one kernel? Does the f32 "
               "upcast survive as separate convert ops, or vanish into the "
               "fusion? Does XLA's flops count differ?",
    "qkv": "Predict: does XLA merge three matmuls into one? Does it hoist the "
           "concatenate in variant 3 out as a constant, or do it every call? "
           "This is the single most-cited 'obvious' inference optimization — "
           "find out whether it is already done for you.",
    "gqa": "Predict: does jnp.repeat materialise an expanded copy of K, or "
           "does XLA see through it into the dot? Look at temp bytes, not "
           "opcode counts. This directly answers rung 3 Part E.",
    "donate": "Predict: what appears in input_output_alias, and what happens "
              "to temp bytes and to the copy opcode. This is the mechanism "
              "behind the rung 3 sweep. RUN THIS ON GPU — the CPU backend can "
              "alias without being asked, so its numbers here are misleading "
              "in both directions.",
    "accum": "Predict: three variants, how many distinct programs? Which "
             "default does JAX pick, and does the flops count change or only "
             "the dtype of the output?",
    "kvwrite": "Predict: dynamic-update-slice versus concatenate. Compare temp "
               "bytes. One of these can be done in place and one cannot.",
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("name", nargs="?")
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--dump", default=None)
    args = ap.parse_args()

    exps = build()
    if args.list or (not args.name and not args.all):
        for k in exps:
            print(f"  {k:<10} {NOTES[k]}")
        return

    names = list(exps) if args.all else [args.name]
    if args.dump:
        os.makedirs(args.dump, exist_ok=True)

    for name in names:
        print(f"\n{'='*70}\nEXPERIMENT: {name}\n{NOTES[name]}\n{'='*70}")
        results = []
        for label, fn, fargs, kw in exps[name]:
            dump = (os.path.join(args.dump, f"{name}__{label.replace(' ','_')}.hlo")
                    if args.dump else None)
            results.append((label, analyze(fn, *fargs, label=label,
                                           dump=dump, **kw)))
        n = compare(results)
        print(f"\n  -> {n} distinct program(s) from "
              f"{len(results)} source variants")


if __name__ == "__main__":
    main()
