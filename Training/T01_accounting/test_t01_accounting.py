"""Tests for Lesson 01: reproduce Kolibri-1's published numbers, the public reference runs, the '6' in 6ND,
and the MFU/HFU effect of recomputation.  Run:  python -m pytest Training/T01_accounting -q"""
import os
import sys

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import set_checkpoint_early_stop
from torch.utils.flop_counter import FlopCounterMode

sys.path.insert(0, os.path.dirname(__file__))
import flops as A                                    # noqa: E402
from recompute_hfu import Stack, n_matmul_params, step_flops   # noqa: E402


def test_kolibri_parameter_counts_are_exact():
    P = A.param_counts(A.KOLIBRI)
    assert P["total"] == 78_103_074_560              # model card
    assert P["active"] == 3_457_573_120              # model card (includes the one embedding row a token reads)
    assert P["matmul_active"] == 3_457_024_000       # the N of 6ND: no embedding, LM head included


def test_kolibri_throughput_step_and_microbatch():
    r = A.KOLIBRI_PRETRAIN
    assert r.tokens_per_step == 75_497_472
    assert r.micro_batch_seqs == 3                   # 4,608 / (768 GPUs x GA 2)
    assert abs(r.tokens - 19.988e12) / 19.988e12 < 1e-4
    assert abs(r.tok_s_gpu_wall - 14_164) < 1        # wall-clock average
    assert abs(r.step_s_wall - 6.95) < 0.01
    assert abs(r.tok_s_gpu_running - 16_549) < 2     # from the ~5.94 s running step


def test_kolibri_flops_per_token_and_mfu():
    k = A.kolibri_report()
    assert k["flops_tok_6n"] == pytest.approx(2.074e10, rel=1e-3)
    assert k["flops_tok_causal"] == pytest.approx(2.827e10, rel=1e-3)
    assert k["flops_tok_titan"] == pytest.approx(3.433e10, rel=1e-3)
    assert k["own_total_flops"] == pytest.approx(5.65e23, rel=2e-3)
    assert k["mfu_official_wall"] == pytest.approx(0.2016, abs=5e-4)
    assert k["mfu_causal_wall"] == pytest.approx(0.178, abs=5e-4)
    assert k["mfu_causal_running"] == pytest.approx(0.208, abs=5e-4)
    assert k["mfu_titan_wall"] == pytest.approx(0.216, abs=5e-4)
    assert k["mfu_titan_running"] == pytest.approx(0.2525, abs=1e-3)
    assert k["hfu_running"] == pytest.approx(0.2345, abs=1e-3)
    assert k["head_share_linear"] == pytest.approx(0.095, abs=1e-3)
    assert k["head_share_total"] == pytest.approx(0.0695, abs=1e-3)
    assert k["attn_share"] == pytest.approx(0.266, abs=1e-3)
    assert k["global_share_of_attn"] == pytest.approx(0.802, abs=1e-3)


def test_lesson_widget_approximation_matches_exact_count():
    """The lesson's JS helper uses s/2 for global layers and window 512 with a (1 - w/2s) factor for SWA.
    It must agree with the exact positional average to well under 0.1% of total FLOPs."""
    c, s = A.KOLIBRI, 16_384
    exact = A.train_flops_per_token(c, s)["total"]
    approx_attn = 12 * c.n_q * c.d_head * (10 * s / 2 + 40 * 512 * (1 - 512 / (2 * s)))
    approx = 6 * A.param_counts(c)["matmul_active"] + approx_attn
    assert abs(approx - exact) / exact < 1e-3


def test_llama_attention_term_matches_published_table():
    f8 = A.train_flops_per_token(A.LLAMA3_8B, 8192, causal=True)
    full = A.train_flops_per_token(A.LLAMA3_8B, 8192, causal=False)
    assert f8["linear"] / 1e9 == pytest.approx(45.0, abs=0.1)      # 6N with N = 7.505B matmul weights
    assert f8["attn"] / 1e9 == pytest.approx(6.4, abs=0.05)        # causal
    assert full["attn"] / 1e9 == pytest.approx(12.9, abs=0.05)     # PaLM-style non-causal


def test_reference_runs():
    r = A.reference_checks()
    assert r["llama31_405b_6nd"] == pytest.approx(3.8e25, rel=0.01)
    assert r["llama31_405b_effective_mfu"] == pytest.approx(0.346, abs=1e-3)
    assert r["deepseek_v3_mfu"] == pytest.approx(0.390, abs=1e-3)
    assert r["palm_mfu_no_attn"] == pytest.approx(0.457, abs=1e-3)
    assert r["palm_effective"] == pytest.approx(0.308, abs=1e-3)


def test_flop_counter_proves_the_six():
    torch.manual_seed(0)
    d, f, T = 256, 1024, 512
    mlp = nn.Sequential(nn.Linear(d, f, bias=False), nn.GELU(), nn.Linear(f, d, bias=False))
    N = sum(p.numel() for p in mlp.parameters())
    ratios = []
    for rg in (True, False):                          # False: the first layer's dgrad is never computed
        x = torch.randn(T, d, requires_grad=rg)
        with FlopCounterMode(display=False) as fc:
            mlp(x).sum().backward()
        ratios.append(fc.get_total_flops() / (N * T))
    assert ratios == [6.0, 5.0]


@pytest.mark.parametrize("early_stop,expected", [(False, 8.0), (True, 7.0)])
def test_recompute_raises_executed_flops(early_stop, expected):
    torch.manual_seed(0)
    x = torch.randn(256, 128, requires_grad=True)
    base = Stack(4, 128, 512, recompute=False)
    assert step_flops(base, x) / (n_matmul_params(base) * 256) == 6.0
    ck = Stack(4, 128, 512, recompute=True)
    with set_checkpoint_early_stop(early_stop):
        # early stop (PyTorch default) skips each block's trailing `down` matmul: its output is not needed
        assert step_flops(ck, x) / (n_matmul_params(ck) * 256) == expected


@pytest.mark.skipif(not torch.cuda.is_available(), reason="SDPA flash kernel counted on CUDA only")
def test_flop_counter_counts_attention_non_causally_with_recompute():
    b, H, KV, T, Q = 2, 8, 2, 1024, 64
    counts = []
    for causal in (True, False):
        q = torch.randn(b, H, T, Q, device="cuda", dtype=torch.bfloat16, requires_grad=True)
        k = torch.randn(b, KV, T, Q, device="cuda", dtype=torch.bfloat16, requires_grad=True)
        v = torch.randn(b, KV, T, Q, device="cuda", dtype=torch.bfloat16, requires_grad=True)
        with FlopCounterMode(display=False) as fc:
            F.scaled_dot_product_attention(q, k, v, is_causal=causal, enable_gqa=True).sum().backward()
        g = {str(op): n for op, n in fc.get_flop_counts()["Global"].items()}
        fwd = sum(n for op, n in g.items() if "backward" not in op)
        bwd = sum(n for op, n in g.items() if "backward" in op)
        counts.append((fwd, bwd))
    assert counts[0] == counts[1]                     # is_causal does not change the count
    fwd, bwd = counts[0]
    assert fwd == 4 * b * H * T * T * Q               # full square, every query head (GQA does not shrink it)
    assert bwd / fwd in (2.0, 2.5)                    # 2.5 = FlashAttention's backward recompute of QK^T
