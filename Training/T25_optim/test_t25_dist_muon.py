"""Tests for dist_muon.py: owner-based distributed Newton-Schulz on FSDP-style dim-0 shards gives exactly the
same rows as running NS on the full matrix, the all-to-all variant uses 2 collectives instead of 2 per matrix
with the same bytes, and LPT ownership balances Kolibri's dense Muon matrices far better than index order.

Run from the project root:
    /home/o-mahfoudhi/anaconda3/envs/Experiment/bin/python -m pytest Training/T25_optim -q
"""
import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from dist_muon import assign_owners, demo_shapes, kolibri_dense_shapes, run_gloo_demo  # noqa: E402
from muon import ns_flops  # noqa: E402


@pytest.fixture(scope="module")
def demo():
    return run_gloo_demo(world=4)


def test_owner_ns_is_exact_on_every_rank(demo):
    assert len(demo) == 4
    for rank, res, owner, load, n_local in demo:
        for name in ("gather_scatter", "all_to_all"):
            assert res[name]["exact"], (rank, name, res[name]["max_abs_err"])


def test_all_to_all_same_bytes_fewer_collectives(demo):
    n_mats = len(demo_shapes(4))
    for rank, res, owner, load, n_local in demo:
        gs, a2a = res["gather_scatter"], res["all_to_all"]
        assert gs["collectives"] == 2 * n_mats
        assert a2a["collectives"] == 2
        assert gs["bytes_sent"] == a2a["bytes_sent"]


def test_total_bytes_are_two_shards_per_parameter(demo):
    # every rank ships each non-owned chunk to its owner and gets it back: in total 2*(W-1)/W of all elements
    world, esz = 4, 4                                   # fp32 in the test
    total_sent = sum(r[1]["all_to_all"]["bytes_sent"] for r in demo)
    total_elems = sum(r[4] for r in demo)               # sum of local shard sizes = all matrix elements
    assert total_sent == 2 * (world - 1) * total_elems * esz // world


def test_lpt_balances_kolibri_dense_matrices():
    shapes = kolibri_dense_shapes()
    assert len(shapes) == 350                           # 7 matrices x 50 layers
    _, naive = assign_owners(shapes, 128, policy="index")
    _, lpt = assign_owners(shapes, 128, policy="lpt")
    mean = sum(ns_flops(m, n) for m, n in shapes) / 128
    assert abs(sum(lpt) / 128 - mean) / mean < 1e-12
    assert max(naive) / mean > 2.0                       # index order piles the big Q/O matrices up
    assert max(lpt) / mean < 1.3                         # greedy LPT: within ~25% of perfect
