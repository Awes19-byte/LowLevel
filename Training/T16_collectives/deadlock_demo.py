"""Why a hand-written ring can hang, and two ways to fix it.

Run:  python deadlock_demo.py      (3 CPU processes, gloo; the naive version times out after 3 s)

With gloo a blocking dist.send() returns only once the receiver has posted the matching recv. If every
rank first sends to its right neighbour, nobody ever reaches recv: a cycle of waits, i.e. a deadlock.
"""
import os
import time

import torch
import torch.distributed as dist

from ring_common import launch, neighbours, ring_exchange


def naive_shift(x, y):
    right, left = neighbours()
    dist.send(x, right)            # every rank blocks here...
    dist.recv(y, left)             # ...so nobody gets here


def even_odd_shift(x, y):
    right, left = neighbours()
    if dist.get_rank() % 2 == 0:   # even: send first; odd: receive first
        dist.send(x, right)
        dist.recv(y, left)
    else:
        dist.recv(y, left)
        dist.send(x, right)


def batched_shift(x, y):
    ring_exchange(x, y)            # isend + irecv posted together (batch_isend_irecv)


def _try(rank, world, which):
    fn = {"naive": naive_shift, "even_odd": even_odd_shift, "batched": batched_shift}[which]
    x, y = torch.full((1024,), float(rank)), torch.empty(1024)
    t0 = time.perf_counter()
    try:
        fn(x, y)
        ok = y[0].item() == (rank - 1) % world
        print(f"[{which:8s}] rank {rank}: received from rank {int(y[0])} in {time.perf_counter()-t0:.3f} s", flush=True)
    except RuntimeError:
        ok = which == "naive"
        print(f"[{which:8s}] rank {rank}: timed out after {time.perf_counter()-t0:.1f} s (deadlock)", flush=True)
    os._exit(0 if ok else 1)       # skip teardown: a timed-out gloo group cannot be destroyed cleanly


if __name__ == "__main__":
    for which in ["naive", "even_odd", "batched"]:
        launch(_try, 3, which, timeout_s=3)
