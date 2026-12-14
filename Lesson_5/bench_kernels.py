"""
Rung 5 — correctness, timing, and byte accounting for your kernels.

    python bench_kernels.py --interpret          # CPU, correctness only
    python bench_kernels.py --sweep              # GPU, the real thing

The byte-accounting functions are TODOs. Fill them before you look at any
timing number, because the ratio you care about is measured-time to
predicted-minimum-time, not kernel to kernel.
"""

import argparse
import time

import jax
import jax.numpy as jnp

from pallas_kernels import (flash_decode, attn_ref_good, attn_ref_naive)


def timeit(fn, *a, warmup=5, iters=50):
    for _ in range(warmup):
        o = fn(*a)
    jax.block_until_ready(o)
    t0 = time.perf_counter()
    for _ in range(iters):
        o = fn(*a)
    jax.block_until_ready(o)
    return (time.perf_counter() - t0) / iters


# --- byte accounting -------------------------------------------------------

def bytes_min(B, H, Hk, D, S, itemsize):
    """Bytes that MUST cross HBM for one decode attention, all batches.

    The floor: read K and V once each, read Q, write the output. Nothing else
    is required by the mathematics.
    """
    # TODO
    raise NotImplementedError


def bytes_ref_good(B, H, Hk, D, S, itemsize):
    """Bytes for attn_ref_good. It does not expand K and V, but it does
    materialise the logits, then the probabilities, and reads each back.
    Count every one of those trips. Watch the dtypes — softmax runs in f32."""
    # TODO
    raise NotImplementedError


def bytes_ref_naive(B, H, Hk, D, S, itemsize):
    """Bytes for attn_ref_naive, which expands K and V by H/Hk first."""
    # TODO
    raise NotImplementedError


# --- harness ---------------------------------------------------------------

def run(B, H, Hk, D, S, block_k, interpret, dtype=jnp.bfloat16):
    key = jax.random.split(jax.random.PRNGKey(0), 3)
    q = jax.random.normal(key[0], (B, H, D), jnp.float32).astype(dtype)
    k = jax.random.normal(key[1], (B, S, Hk, D), jnp.float32).astype(dtype)
    v = jax.random.normal(key[2], (B, S, Hk, D), jnp.float32).astype(dtype)

    ref = attn_ref_good(q, k, v)
    try:
        out = flash_decode(q, k, v, block_k=block_k, interpret=interpret)
        err = float(jnp.abs(out.astype(jnp.float32)
                            - ref.astype(jnp.float32)).max())
    except NotImplementedError:
        return None
    if err > 5e-2:
        print(f"  CORRECTNESS FAIL  max abs err {err:.3e}")
        return None

    if interpret:
        print(f"  correctness OK    max abs err {err:.3e}")
        return None

    good = jax.jit(attn_ref_good)
    naive = jax.jit(attn_ref_naive)
    fl = jax.jit(lambda a, b, c: flash_decode(a, b, c, block_k=block_k))

    t_naive = timeit(naive, q, k, v)
    t_good = timeit(good, q, k, v)
    t_flash = timeit(fl, q, k, v)

    it = jnp.dtype(dtype).itemsize
    bmin = bytes_min(B, H, Hk, D, S, it)
    return dict(err=err, t_naive=t_naive, t_good=t_good, t_flash=t_flash,
                bmin=bmin,
                bw_flash=bmin / t_flash,
                bw_good=bytes_ref_good(B, H, Hk, D, S, it) / t_good)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--interpret", action="store_true")
    ap.add_argument("--sweep", action="store_true")
    ap.add_argument("--block-k", type=int, default=128)
    ap.add_argument("--batch", type=int, default=1)
    ap.add_argument("--kv-len", type=int, default=8192)
    args = ap.parse_args()

    H, Hk, D = 32, 8, 64

    if args.sweep:
        print(f"{'batch':>6}{'kv_len':>8}{'naive us':>11}{'good us':>10}"
              f"{'flash us':>10}{'vs naive':>10}{'vs good':>9}{'GB/s':>9}")
        for B in [1, 8, 32]:
            for S in [2048, 8192, 32768]:
                try:
                    r = run(B, H, Hk, D, S, args.block_k, False)
                except Exception as e:
                    print(f"{B:>6}{S:>8}  {type(e).__name__}")
                    continue
                if not r:
                    continue
                print(f"{B:>6}{S:>8}{r['t_naive']*1e6:>11.1f}"
                      f"{r['t_good']*1e6:>10.1f}{r['t_flash']*1e6:>10.1f}"
                      f"{r['t_naive']/r['t_flash']:>9.2f}x"
                      f"{r['t_good']/r['t_flash']:>8.2f}x"
                      f"{r['bw_flash']/1e9:>9.1f}")
        return

    r = run(args.batch, H, Hk, D, args.kv_len, args.block_k, args.interpret)
    if r:
        print(f"  naive {r['t_naive']*1e6:8.1f} us")
        print(f"  good  {r['t_good']*1e6:8.1f} us")
        print(f"  flash {r['t_flash']*1e6:8.1f} us")
        print(f"  flash achieved bandwidth {r['bw_flash']/1e9:.1f} GB/s")
        print("  Compare that to rung 2's measured peak. That percentage, not "
              "the speedup ratio, is the grade.")


if __name__ == "__main__":
    main()
