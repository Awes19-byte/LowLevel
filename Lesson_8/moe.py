"""
Rung 8a — MoE, where "active parameters" stops being a useful number.

A dense model reads all its weights every step regardless of batch. An MoE
reads only the experts something routed to — which means its weight traffic
depends on the batch size, and therefore its arithmetic intensity improves with
batch far faster than a dense model's. That single fact is why MoE is a
throughput architecture and an awkward latency architecture, and it is the
thing the phrase "12.9B active parameters" hides.

    python moe.py --demo
    python moe.py --bench            # GPU: dispatch overhead vs dense
"""

import argparse
import functools
import time

import jax
import jax.numpy as jnp
from dataclasses import dataclass


@dataclass
class MoEConfig:
    d_model: int = 512
    d_ff: int = 1024
    n_experts: int = 8
    top_k: int = 2
    capacity_factor: float = 1.25


# --- the model that matters. YOUR WORK. -----------------------------------

def expected_distinct_experts(n_experts: int, top_k: int, n_tokens: int) -> float:
    """Expected number of DISTINCT experts touched by n_tokens, per layer,
    assuming each token routes to top_k experts uniformly at random.

    This is the single most important expression in the rung. Weight bytes are
    paid per distinct expert touched, not per token and not per routed pair, so
    this is what actually appears in the byte model.

    Derive it. One line, via the probability that a given expert is missed by
    every token.

    Limits your answer must satisfy:
      n_tokens = 1        -> top_k
      n_tokens -> inf     -> n_experts
      top_k = n_experts   -> n_experts for any n_tokens >= 1
    """
    # TODO
    raise NotImplementedError


def expert_bytes_per_step(cfg, n_tokens, dtype_bytes=2, gated=True) -> float:
    """HBM bytes of expert weights read for one forward pass of n_tokens.

    Then divide by n_tokens yourself and watch what happens as batch grows.
    That curve is the whole economic argument for MoE serving."""
    # TODO
    raise NotImplementedError


def routing_imbalance(assignments, n_experts: int) -> float:
    """max expert load divided by mean expert load.

    Under expert parallelism every device waits for the slowest expert, so this
    ratio — not the mean — sets the step time. Predict its value for uniform
    random routing at a few batch sizes before measuring it, and note that a
    trained router is more imbalanced than random, not less.
    """
    # TODO
    raise NotImplementedError


def dropped_fraction(assignments, n_experts, capacity) -> float:
    """Fraction of token-expert pairs discarded because an expert hit its
    capacity limit. Zero-capacity-factor MoE does not exist; something is
    always dropped or padded."""
    # TODO
    raise NotImplementedError


# --- implementations -------------------------------------------------------

def route(x, w_gate, top_k):
    """Returns (expert_ids, weights) of shape (n_tokens, top_k)."""
    logits = x @ w_gate
    probs = jax.nn.softmax(logits.astype(jnp.float32), -1)
    w, idx = jax.lax.top_k(probs, top_k)
    return idx, (w / w.sum(-1, keepdims=True)).astype(x.dtype)


def dense_equivalent(x, w1, w2):
    """A dense MLP with the same FLOPs as top_k experts. The honest baseline
    for measuring what dispatch costs."""
    return (jax.nn.silu(x @ w1) * (x @ w1)) @ w2


def moe_masked(x, w_gate, W1, W2, top_k):
    """Every token through every expert, masked afterwards.

    Correct, trivially vectorised, and computes n_experts/top_k times more
    arithmetic than necessary. Included because it is what people write first
    and because it is the wrong baseline to compare a good implementation to.
    """
    idx, gw = route(x, w_gate, top_k)
    h = jnp.einsum("td,edf->etf", x, W1)
    y = jnp.einsum("etf,efd->etd", jax.nn.silu(h) * h, W2)
    n_e = W1.shape[0]
    mask = jnp.zeros((n_e, x.shape[0]), x.dtype)
    for k in range(top_k):
        mask = mask.at[idx[:, k], jnp.arange(x.shape[0])].add(gw[:, k])
    return jnp.einsum("et,etd->td", mask, y)


def moe_dispatched(x, w_gate, W1, W2, top_k, capacity):
    """Gather tokens into fixed-capacity per-expert buffers, one batched
    matmul, scatter back. This is the shape real implementations have.

    The permutation is not free: it reads and writes the full activation
    tensor twice per MoE layer. Count those bytes."""
    T, d = x.shape
    n_e = W1.shape[0]
    idx, gw = route(x, w_gate, top_k)

    flat_e = idx.reshape(-1)
    flat_t = jnp.repeat(jnp.arange(T), top_k)
    flat_w = gw.reshape(-1)

    order = jnp.argsort(flat_e)
    se, st, sw = flat_e[order], flat_t[order], flat_w[order]
    rank = jnp.arange(se.shape[0]) - jnp.searchsorted(se, se, side="left")
    keep = rank < capacity
    slot = se * capacity + jnp.minimum(rank, capacity - 1)

    buf = jnp.zeros((n_e * capacity, d), x.dtype)
    buf = buf.at[slot].set(jnp.where(keep[:, None], x[st], 0))
    buf = buf.reshape(n_e, capacity, d)

    h = jnp.einsum("ecd,edf->ecf", buf, W1)
    out = jnp.einsum("ecf,efd->ecd", jax.nn.silu(h) * h, W2)
    out = out.reshape(n_e * capacity, d)

    y = jnp.zeros((T, d), x.dtype)
    y = y.at[st].add(jnp.where(keep[:, None], out[slot] * sw[:, None], 0))
    return y


def init(cfg, key, dtype=jnp.float32):
    k = jax.random.split(key, 4)
    n, d, F = cfg.n_experts, cfg.d_model, cfg.d_ff
    r = lambda kk, *s: jax.random.normal(kk, s, dtype) * 0.02
    return r(k[0], d, n), r(k[1], n, d, F), r(k[2], n, F, d)


# ---------------------------------------------------------------------------

def demo(cfg):
    print(f"{'tokens':>8}{'E[distinct]':>14}{'bytes/tok':>14}"
          f"{'vs dense':>11}")
    for T in [1, 2, 4, 8, 16, 32, 64, 128, 512, 2048]:
        try:
            e = expected_distinct_experts(cfg.n_experts, cfg.top_k, T)
            b = expert_bytes_per_step(cfg, T) / T
            dense = 3 * cfg.d_model * cfg.d_ff * 2 / 1
            print(f"{T:>8}{e:>14.3f}{b:>14,.0f}{b/dense:>11.2f}")
        except NotImplementedError:
            print("  expected_distinct_experts / expert_bytes_per_step: TODO")
            return


def bench(cfg, dtype=jnp.bfloat16):
    key = jax.random.PRNGKey(0)
    wg, W1, W2 = init(cfg, key, dtype)
    cap = int(cfg.capacity_factor * cfg.top_k * 1)
    print(f"{'tokens':>8}{'dense us':>11}{'masked us':>12}{'dispatch us':>13}"
          f"{'overhead':>10}")
    for T in [1, 8, 64, 512, 4096]:
        x = jax.random.normal(jax.random.PRNGKey(1), (T, cfg.d_model), dtype)
        capacity = max(1, int(cfg.capacity_factor * T * cfg.top_k
                              / cfg.n_experts))
        fs = {
            "dense": jax.jit(lambda a: dense_equivalent(a, W1[0], W2[0])),
            "masked": jax.jit(lambda a: moe_masked(a, wg, W1, W2, cfg.top_k)),
            "disp": jax.jit(functools.partial(
                moe_dispatched, w_gate=wg, W1=W1, W2=W2, top_k=cfg.top_k,
                capacity=capacity)),
        }
        ts = {}
        for k, f in fs.items():
            for _ in range(3):
                o = f(x)
            jax.block_until_ready(o)
            t0 = time.perf_counter()
            for _ in range(20):
                o = f(x)
            jax.block_until_ready(o)
            ts[k] = (time.perf_counter() - t0) / 20
        print(f"{T:>8}{ts['dense']*1e6:>11.1f}{ts['masked']*1e6:>12.1f}"
              f"{ts['disp']*1e6:>13.1f}{ts['disp']/ts['dense']:>9.2f}x")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--demo", action="store_true")
    ap.add_argument("--bench", action="store_true")
    ap.add_argument("--experts", type=int, default=8)
    ap.add_argument("--top-k", type=int, default=2)
    a = ap.parse_args()
    cfg = MoEConfig(n_experts=a.experts, top_k=a.top_k)
    if a.bench:
        bench(cfg)
    else:
        demo(cfg)
