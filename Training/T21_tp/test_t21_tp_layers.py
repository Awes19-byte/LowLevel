"""Hand-written column/row-parallel layers (R3) equal nn.Linear in outputs and gradients, with the
collective counts Megatron's f/g operators promise. Runs 2 and 4 CPU processes with gloo.

    /home/o-mahfoudhi/anaconda3/envs/Experiment/bin/python -m pytest Training/T21_tp -q
"""
import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import tp_demo  # noqa: E402

TOL = 2e-6


@pytest.fixture(scope="module", params=[2, 4], ids=["tp2", "tp4"])
def res(request):
    return tp_demo.run(request.param)


def test_every_rank_reported(res):
    assert len(res) in (2, 4)


@pytest.mark.parametrize("key", ["col_out", "col_dx", "col_dw", "row_out", "row_dy", "row_dw", "row_db"])
def test_single_layers_match_nn_linear(res, key):
    for r in res.values():
        assert r[key] < TOL, (key, r[key])


@pytest.mark.parametrize("mode", ["tp", "sp"])
def test_parallel_swiglu_matches_reference(res, mode):
    for r in res.values():
        for key in ("_out", "_dx", "_dw1", "_dw2"):
            assert r[mode + key] < TOL, (mode + key, r[mode + key])


def test_tp_uses_one_all_reduce_each_way(res):
    for r in res.values():                     # g in forward, f in backward: 1 + 1 per sub-layer
        assert r["tp_fwd_calls"] == {"all_reduce": 1, "all_gather": 0, "reduce_scatter": 0}
        assert r["tp_bwd_calls"] == {"all_reduce": 1, "all_gather": 0, "reduce_scatter": 0}


def test_sp_swaps_all_reduce_for_gather_and_scatter(res):
    for r in res.values():                     # same bytes: a ring all-reduce IS reduce-scatter + all-gather
        assert r["sp_fwd_calls"] == {"all_reduce": 0, "all_gather": 1, "reduce_scatter": 1}
        assert r["sp_bwd_calls"] == {"all_reduce": 0, "all_gather": 1, "reduce_scatter": 1}


def test_sp_replicated_param_grads_need_tp_all_reduce(res):
    for r in res.values():
        assert r["sp_bias_partial"] > 1e-3     # each rank only saw its own tokens
        assert r["sp_bias_synced"] < TOL       # summed over the TP group = reference gradient
