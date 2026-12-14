"""
Rung 2 — build your GPU's roofline from your own measurements.

JAX, because rungs 3-5 are JAX and you should start living in the profiler you
will be reading later.

    pip install -U "jax[cuda12]"
    python roofline.py --out hw.json

Three things this measures, in increasing order of how much they will surprise
you:

  1. Achieved bandwidth, swept over working-set size. There is a cliff where
     you fall out of L2. Where it sits, and how big the drop is, matters
     enormously for small-batch decode.

  2. Achieved FLOP/s, swept over matmul size. "Peak FLOPs" is a number you
     reach only at large square shapes.

  3. Achieved FLOP/s at DECODE shapes. This is the number that actually
     governs your serving cost, and it is a rounding error next to (2).

The byte and FLOP accounting is left to you. Getting `bytes_moved` wrong by a
factor of two is the single most common way to build a roofline that lies.
"""

import argparse
import json
import time

import jax
import jax.numpy as jnp


def timeit(fn, *args, warmup=5, iters=30):
    for _ in range(warmup):
        out = fn(*args)
    jax.block_until_ready(out)
    t0 = time.perf_counter()
    for _ in range(iters):
        out = fn(*args)
    jax.block_until_ready(out)
    return (time.perf_counter() - t0) / iters


# ---------------------------------------------------------------------------
# 1. Bandwidth
# ---------------------------------------------------------------------------

@jax.jit
def _read_write(x):
    """Reads x, writes a same-sized output."""
    return x + 1.0


@jax.jit
def _read_only(x):
    """Reads x, writes a scalar."""
    return x.sum()


def bytes_read_write(n_elems: int, dtype) -> float:
    """Bytes crossing HBM for _read_write on an array of n_elems.

    Think about it as a compiler would, not as a Python programmer would.
    """
    # TODO
    raise NotImplementedError


def bytes_read_only(n_elems: int, dtype) -> float:
    # TODO
    raise NotImplementedError


def sweep_bandwidth(dtype=jnp.float32):
    """Sweep working-set size across the L2 boundary."""
    itemsize = jnp.dtype(dtype).itemsize
    sizes_mb = [0.5, 1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024, 2048]
    rows = []
    for mb in sizes_mb:
        n = int(mb * 1e6 / itemsize)
        x = jnp.ones(n, dtype=dtype)
        try:
            trw = timeit(_read_write, x)
            tro = timeit(_read_only, x)
        except Exception as e:
            print(f"  {mb:>7.1f} MB  skipped ({type(e).__name__})")
            break
        bw_rw = bytes_read_write(n, dtype) / trw
        bw_ro = bytes_read_only(n, dtype) / tro
        rows.append({"mb": mb, "bw_rw": bw_rw, "bw_ro": bw_ro})
        print(f"  {mb:>7.1f} MB   read+write {bw_rw/1e9:8.1f} GB/s"
              f"   read-only {bw_ro/1e9:8.1f} GB/s")
        del x
    return rows


# ---------------------------------------------------------------------------
# 2. Compute
# ---------------------------------------------------------------------------

@jax.jit
def _matmul(a, b):
    return jnp.dot(a, b, preferred_element_type=jnp.float32)


def matmul_flops(m: int, k: int, n: int) -> float:
    """FLOPs in an (m,k) @ (k,n) matmul. Count multiplies AND adds."""
    # TODO
    raise NotImplementedError


def matmul_bytes(m: int, k: int, n: int, dtype) -> float:
    """Minimum bytes that must cross HBM. Assume each input is read exactly
    once and the output written once — a perfect kernel. Real kernels re-read
    tiles; that is what rung 5 is about."""
    # TODO
    raise NotImplementedError


def sweep_square_matmul(dtype=jnp.bfloat16):
    rows = []
    for n in [256, 512, 1024, 2048, 4096, 8192]:
        a = jnp.ones((n, n), dtype=dtype)
        b = jnp.ones((n, n), dtype=dtype)
        try:
            t = timeit(_matmul, a, b)
        except Exception as e:
            print(f"  {n:>6d}^3  skipped ({type(e).__name__})")
            break
        fl = matmul_flops(n, n, n) / t
        ai = matmul_flops(n, n, n) / matmul_bytes(n, n, n, dtype)
        rows.append({"n": n, "flops": fl, "ai": ai})
        print(f"  {n:>6d}^3   {fl/1e12:8.2f} TFLOP/s   AI {ai:8.1f}")
        del a, b
    return rows


def sweep_decode_shapes(d_model=2048, dtype=jnp.bfloat16):
    """The shapes a decode step actually issues: (batch, d) @ (d, d).

    Compare the TFLOP/s here to the square sweep above. The ratio is the real
    subject of this rung.
    """
    rows = []
    for bsz in [1, 2, 4, 8, 16, 32, 64, 128, 256]:
        a = jnp.ones((bsz, d_model), dtype=dtype)
        b = jnp.ones((d_model, d_model), dtype=dtype)
        t = timeit(_matmul, a, b)
        fl = matmul_flops(bsz, d_model, d_model) / t
        ai = matmul_flops(bsz, d_model, d_model) / matmul_bytes(
            bsz, d_model, d_model, dtype)
        rows.append({"batch": bsz, "flops": fl, "ai": ai})
        print(f"  batch {bsz:>4d}   {fl/1e12:8.3f} TFLOP/s   AI {ai:8.2f}")
        del a, b
    return rows


# ---------------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="hw.json")
    ap.add_argument("--d-model", type=int, default=2048)
    args = ap.parse_args()

    dev = jax.devices()[0]
    print(f"device: {dev.device_kind}\n")

    print("bandwidth sweep (fp32)")
    bw = sweep_bandwidth()

    print("\nsquare matmul sweep (bf16)")
    sq = sweep_square_matmul()

    print(f"\ndecode-shaped matmul sweep (bf16, d_model={args.d_model})")
    dec = sweep_decode_shapes(args.d_model)

    peak_bw = max(r["bw_rw"] for r in bw)
    peak_flops = max(r["flops"] for r in sq)
    ridge = peak_flops / peak_bw

    print(f"\nachieved peak bandwidth : {peak_bw/1e9:.1f} GB/s")
    print(f"achieved peak compute   : {peak_flops/1e12:.2f} TFLOP/s")
    print(f"ridge point             : {ridge:.1f} FLOP/byte")
    print(f"decode-shape efficiency : "
          f"{max(r['flops'] for r in dec)/peak_flops*100:.2f}% of peak")

    json.dump({"device": dev.device_kind, "peak_bw": peak_bw,
               "peak_flops": peak_flops, "ridge": ridge,
               "bandwidth": bw, "square": sq, "decode": dec},
              open(args.out, "w"), indent=2)
    print(f"\nwrote {args.out}")


if __name__ == "__main__":
    main()
