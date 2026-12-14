"""Two small CPU/gloo measurements behind Lesson 19 (illustrative; a GPU cluster's numbers differ).

  1. Many small all-reduces vs one big one: the fixed cost per collective (alpha).
  2. find_unused_parameters: the per-iteration graph walk, torch DDP vs MiniDDP, and static_graph.
     The walk's node count is deterministic; the timings depend on how loaded the host is.

Run:  python Training/T19_ddp/bench_buckets.py      (about 1 min; spawns 2-4 processes)
"""
import os
import statistics
import sys
import time

import torch
import torch.distributed as dist
import torch.nn as nn
from torch.nn.parallel import DistributedDataParallel as DDP

sys.path.insert(0, os.path.dirname(__file__))
from ddp_harness import run          # noqa: E402
from mini_ddp import MiniDDP     # noqa: E402


def timeit(fn, iters=15, warmup=3):
    for _ in range(warmup):
        fn()
    ts = []
    for _ in range(iters):
        dist.barrier()
        t0 = time.perf_counter()
        fn()
        ts.append(time.perf_counter() - t0)
    return statistics.median(ts)


def _w_alpha(rank, world):
    total = 16 * 2**20 // 4                     # 16 MiB of fp32 gradients
    for k in (1, 4, 16, 64, 256, 1024):
        bufs = [torch.ones(total // k) for _ in range(k)]

        def go():
            hs = [dist.all_reduce(b, async_op=True) for b in bufs]
            for h in hs:
                h.wait()
        t = timeit(go, iters=7)
        if rank == 0:
            print(f"  {k:5d} buckets of {16 / k * 1024:8.0f} KiB: {t * 1e3:7.1f} ms")


def _w_unused(rank, world):
    torch.manual_seed(0)
    x = torch.randn(8, 16)
    deep = lambda: nn.Sequential(*[nn.Linear(16, 16) for _ in range(300)])
    cases = [("torch DDP", lambda: DDP(deep())),
             ("torch DDP find_unused", lambda: DDP(deep(), find_unused_parameters=True)),
             ("torch DDP static_graph", lambda: DDP(deep(), static_graph=True)),
             ("MiniDDP", lambda: MiniDDP(deep())),
             ("MiniDDP find_unused", lambda: MiniDDP(deep(), find_unused_parameters=True)),
             ("MiniDDP find_unused+static", lambda: MiniDDP(deep(), find_unused_parameters=True,
                                                             static_graph=True))]
    for name, make in cases:
        m = make()

        def step():
            m.zero_grad(set_to_none=True)
            m(x).sum().backward()
        t = timeit(step)
        walk = getattr(m, "nodes_visited", None)
        if rank == 0:
            extra = f", graph walk visited {walk} nodes in {m.traversals} walks" if walk else ""
            print(f"  {name:28s}: {t * 1e3:7.2f} ms per iteration{extra}")


if __name__ == "__main__":
    print(f"torch {torch.__version__}, gloo on CPU, 1 thread per rank")
    print("1) 16 MiB all-reduce, world 4, split into k buckets (all launched async):")
    run(_w_alpha, 4)
    print("2) find_unused_parameters, world 2 (timings are noisy on a shared host):")
    run(_w_unused, 2)
