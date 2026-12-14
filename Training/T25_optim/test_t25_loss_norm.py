"""Tests for loss_norm.py: global-token normalisation reproduces the one-process gradient under DP x GA,
the per-micro-batch mean does not, and a 1/DP scale bug is invisible to AdamW but not to the grad norm.

Run from the project root:
    /home/o-mahfoudhi/anaconda3/envs/Experiment/bin/python -m pytest Training/T25_optim -q
"""
import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from loss_norm import run_gloo_demo, token_weights  # noqa: E402


@pytest.fixture(scope="module", params=["global_tokens", "mean_of_means", "global_tokens_avg"])
def recipe(request):
    return request.param, run_gloo_demo(request.param, world=2)


def test_recipes(recipe):
    name, r = recipe
    if name == "global_tokens":                      # correct: matches the 1-device reference
        assert r["rel_err"] < 1e-5, r
        assert abs(r["norm_ratio"] - 1) < 1e-5
    elif name == "mean_of_means":                    # the HF-Trainer-2024 bug: tokens re-weighted
        assert r["rel_err"] > 0.1, r
    else:                                            # loss / N_global AND averaged over DP -> grads / DP
        assert abs(r["norm_ratio"] - 0.5) < 1e-6, r
    assert r["adam_update_rel_diff"] < 1e-6          # AdamW cannot see a global gradient scale


def test_token_weights_kolibri_and_sft():
    _, bug = token_weights([[49152, 45000], [49152, 49152]])
    assert abs(bug[1] / bug[0] - 49152 / 45000) < 1e-12          # 9.2 % over-weighting
    _, bug = token_weights([[50, 2000], [800, 1200]])
    assert abs(bug[0] / bug[1] - 40.0) < 1e-12                   # SFT: 40x
    correct, _ = token_weights([[3, 5], [7, 9]])
    assert correct == [1.0] * 4
