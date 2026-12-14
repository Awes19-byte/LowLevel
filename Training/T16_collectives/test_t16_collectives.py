"""Tests for the T16 hands-on: ring all-reduce / all-gather vs torch.distributed, deadlock, precision, bench.

Run from the project root:
    /home/o-mahfoudhi/anaconda3/envs/Experiment/bin/python -m pytest Training/T16_collectives -q
"""
import os
import sys

import pytest
import torch
import torch.distributed as dist

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from bench_collectives import busbw_factor, run as run_bench          # noqa: E402
from precision import sweep                                          # noqa: E402
from ring_allgather import ring_all_gather, ring_all_gather_         # noqa: E402
from ring_allreduce import ring_all_reduce_, ring_reduce_scatter_     # noqa: E402
from ring_common import launch                                       # noqa: E402

ODD_SIZES = [1, 7, 1001, 4099]          # not divisible by the world size: uneven chunks


def _check_allreduce(rank, world):
    for numel in ODD_SIZES + [world * 256]:
        x = torch.randn(numel, dtype=torch.float64)
        ref = x.clone()
        dist.all_reduce(ref)                                        # built-in reference
        sent = ring_all_reduce_(x)
        torch.testing.assert_close(x, ref)
        if numel % world == 0:              # equal chunks: exactly 2(N-1)/N * S
            assert sent == 2 * (world - 1) * numel * 8 // world
    for numel in ODD_SIZES:                                         # reduce-scatter half alone
        x = torch.randn(numel, dtype=torch.float64)
        ref = x.clone()
        dist.all_reduce(ref)
        own, chunk = ring_reduce_scatter_(x.clone())
        torch.testing.assert_close(chunk, torch.tensor_split(ref, world)[own])
    xi = torch.randint(-1000, 1000, (777,), dtype=torch.int64)      # integers: must match bit for bit
    ri = xi.clone()
    dist.all_reduce(ri)
    ring_all_reduce_(xi)
    assert torch.equal(xi, ri)


def _check_allgather(rank, world):
    for numel in ODD_SIZES:
        x = torch.randn(numel) + rank
        ref = [torch.empty_like(x) for _ in range(world)]
        dist.all_gather(ref, x)
        out = ring_all_gather(x)                                    # out-of-place
        for i in range(world):
            assert torch.equal(out[i], ref[i])
        buf = torch.zeros(world * numel)                            # in-place: my shard at offset rank*numel
        buf[rank * numel:(rank + 1) * numel] = x
        sent = ring_all_gather_(buf)
        assert torch.equal(buf, torch.cat(ref))
        assert sent == (world - 1) * numel * 4                      # (N-1)/N of the gathered buffer


@pytest.mark.parametrize("world", [2, 3, 4])
def test_t16_ring_allreduce_matches_dist(world):
    launch(_check_allreduce, world)     # mp.spawn + gloo + a free MASTER_PORT (bind to port 0)


@pytest.mark.parametrize("world", [2, 3, 4])
def test_t16_ring_allgather_matches_dist(world):
    launch(_check_allgather, world)


def test_t16_naive_ring_deadlocks_and_fixes_work():
    from deadlock_demo import _try
    launch(_try, 3, "naive", timeout_s=3)        # each rank must time out (exit code 0 means "deadlocked as expected")
    launch(_try, 3, "even_odd", timeout_s=20)
    launch(_try, 3, "batched", timeout_s=20)


def test_t16_bf16_ring_error_grows_with_ranks():
    rows = {r["ranks"]: r for r in sweep(ranks=(8, 64, 768), numel=1 << 12)}
    assert rows[768]["bf16_ring"] > 4 * rows[8]["bf16_ring"]        # grows roughly like sqrt(N)
    assert rows[8]["bf16_ring"] > 1e-3                              # already ~u = 2^-8 at 8 ranks
    for r in rows.values():
        assert r["fp32_ring"] < 1e-6                                # fp32 partial sums: negligible
        assert r["bf16_wire_fp32_acc"] < 1e-6                       # bf16 inputs, fp32 accumulation


def test_t16_busbw_factors():
    assert busbw_factor("all_reduce", 8) == pytest.approx(1.75)
    assert busbw_factor("all_gather", 8) == pytest.approx(0.875)
    assert busbw_factor("broadcast", 8) == 1.0


def test_t16_bench_runs(capsys):
    run_bench(world=2, sizes=[1 << 12, 1 << 16], iters=2)
