"""Tests for grad_norm.py: the global gradient norm over sharded meshes equals the unsharded norm,
every rank gets the bitwise-same value, and the naive world sum over-counts replicas.

Run from the project root:
    /home/o-mahfoudhi/anaconda3/envs/Experiment/bin/python -m pytest Training/T25_optim -q
"""
import math
import os
import sys

import pytest
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from grad_norm import make_full_grads, run_gloo_demo, simulate_kolibri_mesh  # noqa: E402


@pytest.fixture(scope="module")
def kolibri():
    return run_gloo_demo("kolibri", world=4)


@pytest.fixture(scope="module")
def megatron():
    return run_gloo_demo("megatron", world=4)


def test_kolibri_layout_correct_and_identical_on_all_ranks(kolibri):
    ref = kolibri["ref"]
    goods = [r[1] for r in kolibri["per_rank"]]
    assert all(abs(g - ref) / ref < 1e-6 for g in goods), (goods, ref)
    assert len({r[4] for r in kolibri["per_rank"]}) == 1          # bitwise-identical fp32 norms
    coef = kolibri["per_rank"][0][3]
    assert abs(coef - 1.0 / ref) / coef < 1e-4                     # clip to max_norm 1.0


def test_kolibri_layout_naive_sum_counts_replicas(kolibri):
    # (dp=2, shard=2): every element is held by 2 replicas -> sqrt(2) too large
    ref = kolibri["ref"]
    for r in kolibri["per_rank"]:
        assert abs(r[2] / ref - math.sqrt(2)) < 1e-5


def test_dense_replicated_over_ep_layout(megatron):
    ref = megatron["ref"]
    assert all(abs(r[1] - ref) / ref < 1e-6 for r in megatron["per_rank"])
    dense, _ = make_full_grads()
    dense_sq = float(sum(t.double().pow(2).sum() for t in dense))
    for r in megatron["per_rank"]:                                 # dense counted twice, experts once
        assert abs(r[2] ** 2 - (ref ** 2 + dense_sq)) / ref ** 2 < 1e-5


def test_simulated_kolibri_mesh_groups():
    sim = simulate_kolibri_mesh()                                  # DP6 x FSDP16 x EP8 = 768 ranks
    assert sim["world_size"] == 768 and sim["params_per_rank_experts"] == 3
    ref = sim["ref_sq"]
    assert all(abs(v - ref) / ref < 1e-12 for v in sim["replica"])  # reduce over the 128-rank replica
    assert all(abs(v / ref - 6.0) < 1e-12 for v in sim["world"])    # whole world: 6 copies -> sqrt(6)
    rails = sim["rail"]                                              # one rail (FSDP16) only: wrong AND
    assert max(rails) < 0.5 * ref and len({round(v, 9) for v in rails}) > 1   # different per rail
