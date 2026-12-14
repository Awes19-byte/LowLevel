"""Measure time, algbw and busbw (nccl-tests definitions) of our ring collectives vs the built-ins.

Run:  python bench_collectives.py --world 4            (gloo on CPU: expect a few GB/s at best)

algbw = S / t, with S = bytes of the full buffer (for all-gather: the gathered output).
busbw = algbw * factor, factor = 2(N-1)/N for all-reduce and (N-1)/N for all-gather / reduce-scatter.
"""
import argparse
import time

import torch
import torch.distributed as dist

from ring_allgather import ring_all_gather_
from ring_allreduce import ring_all_reduce_
from ring_common import launch


def busbw_factor(op: str, n: int) -> float:
    return {"all_reduce": 2 * (n - 1) / n, "all_gather": (n - 1) / n, "reduce_scatter": (n - 1) / n,
            "all_to_all": (n - 1) / n, "broadcast": 1.0, "reduce": 1.0}[op]


def time_it(fn, iters, warmup=2):
    for _ in range(warmup):
        fn()
    dist.barrier()
    t0 = time.perf_counter()
    for _ in range(iters):
        fn()
    dt = torch.tensor([(time.perf_counter() - t0) / iters], dtype=torch.float64)
    dist.all_reduce(dt, op=dist.ReduceOp.MAX)  # done = when the slowest rank is done
    return dt.item()


def _bench(rank, world, sizes, iters, out):
    for S in sizes:                                # S in bytes, fp32 elements, divisible by world
        x = torch.zeros(S // 4)
        shard = torch.zeros(S // 4 // world)
        outs = [torch.empty_like(shard) for _ in range(world)]
        cases = [("all_reduce", "ring (ours)", lambda: ring_all_reduce_(x)),
                 ("all_reduce", "dist.all_reduce", lambda: dist.all_reduce(x)),
                 ("all_gather", "ring (ours)", lambda: ring_all_gather_(x)),
                 ("all_gather", "dist.all_gather", lambda: dist.all_gather(outs, shard))]
        for op, impl, fn in cases:
            t = time_it(fn, iters)
            algbw = S / t
            row = (op, impl, S, t, algbw, algbw * busbw_factor(op, world))
            if rank == 0:
                out.append(row)
                print(f"{op:<11} {impl:<16} {S/2**20:9.3f} MiB {t*1e3:9.3f} ms "
                      f"algbw {algbw/1e9:6.2f} GB/s  busbw {row[5]/1e9:6.2f} GB/s", flush=True)


def run(world=4, sizes=None, iters=5):
    sizes = sizes or [2 ** k for k in range(12, 27, 2)]     # 4 KiB ... 64 MiB
    sizes = [s - s % (4 * world) for s in sizes]
    launch(_bench, world, sizes, iters, [])


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--world", type=int, default=4)
    ap.add_argument("--iters", type=int, default=5)
    a = ap.parse_args()
    run(a.world, iters=a.iters)
