"""bench.py - three ways to time GPU work, and why only two of them are right.

  wall clock, no sync   -> measures the kernel LAUNCH (the CPU returns before the GPU finishes)
  wall clock + sync     -> correct, but includes launch latency and the sync itself
  CUDA events           -> correct GPU time; report the median and the spread over many repeats

Usage:  python bench.py
"""
from __future__ import annotations

import statistics
import time

import torch


def wall_nosync(fn):
    t = time.perf_counter()
    fn()
    return (time.perf_counter() - t) * 1e3


def wall_sync(fn):
    torch.cuda.synchronize()
    t = time.perf_counter()
    fn()
    torch.cuda.synchronize()
    return (time.perf_counter() - t) * 1e3


def events(fn, iters=30, warmup=5):
    """Median and inter-quartile range in ms, measured with CUDA events after warmup."""
    for _ in range(warmup):
        fn()
    starts = [torch.cuda.Event(enable_timing=True) for _ in range(iters)]
    ends = [torch.cuda.Event(enable_timing=True) for _ in range(iters)]
    for s, e in zip(starts, ends):
        s.record()
        fn()
        e.record()
    torch.cuda.synchronize()                     # one sync, after all repeats
    t = sorted(s.elapsed_time(e) for s, e in zip(starts, ends))
    q = statistics.quantiles(t, n=4)
    return statistics.median(t), q[2] - q[0]


def matmul_workload(n=4096, reps=8):
    a = torch.randn(n, n, device="cuda", dtype=torch.bfloat16)
    b = torch.randn(n, n, device="cuda", dtype=torch.bfloat16)

    def fn():
        for _ in range(reps):
            a @ b
    return fn, 2 * n ** 3 * reps


if __name__ == "__main__":
    fn, flops = matmul_workload()
    events(fn, iters=3)                           # warm up cuBLAS before the naive timings
    print(f"wall clock, no sync : {wall_nosync(fn):8.3f} ms   (launch only!)")
    print(f"wall clock + sync   : {wall_sync(fn):8.3f} ms")
    med, iqr = events(fn)
    print(f"CUDA events median  : {med:8.3f} ms  (IQR {iqr:.3f} ms) -> {flops / med / 1e9:.0f} TFLOP/s")
