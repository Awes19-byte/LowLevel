"""Runs the exact code blocks that Lesson 08 displays (lesson_snippets.py)."""
import os
import sys
import warnings

import pytest
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(__file__))
from blockwise_attention import make_mask_mod, naive_attention  # noqa: E402
from gqa_attention import attention_mask  # noqa: E402
from lesson_snippets import (blockwise_attention_backward, blockwise_attention_forward,  # noqa: E402
                             masks_demo, sdpa_demo)

CUDA = torch.cuda.is_available()


@pytest.mark.parametrize("mask", [None, "causal", "window"])
def test_snippet_forward(mask):
    torch.manual_seed(0)
    q, k, v = (torch.randn(1, 2, 300, 32) for _ in range(3))          # ragged last tile
    mm = {None: None, "causal": make_mask_mod(True), "window": make_mask_mod(True, window=40)}[mask]
    for tau in (None, 8.0):
        o, lse = blockwise_attention_forward(q, k, v, mm, 64, 32, tau)
        ref, ref_lse = naive_attention(q, k, v, mm, return_lse=True)
        torch.testing.assert_close(o, ref, atol=2e-6, rtol=1e-5)
        torch.testing.assert_close(lse, ref_lse, atol=2e-5, rtol=1e-5)


def test_snippet_backward():
    torch.manual_seed(1)
    q, k, v = (torch.randn(1, 2, 200, 32, requires_grad=True) for _ in range(3))
    do = torch.randn(1, 2, 200, 32)
    with torch.no_grad():
        o, lse = blockwise_attention_forward(q, k, v)
        dq, dk, dv = blockwise_attention_backward(q, k, v, o, lse, do)
    naive_attention(q, k, v).backward(do)
    for a, b in ((dq, q.grad), (dk, k.grad), (dv, v.grad)):
        torch.testing.assert_close(a, b, atol=1e-5, rtol=1e-4)


@pytest.mark.skipif(not CUDA or os.environ.get("T08_SKIP_FLEX") == "1", reason="needs CUDA; FlexAttention compiles")
def test_snippet_masks():
    out, o, (q, k, v, doc) = masks_demo()
    T, H = q.shape[0], q.shape[1]
    mask = attention_mask(T, True, 512, doc[None], "cuda")             # [1, 1, T, T]
    qf = q.float().transpose(0, 1)[None]
    kf = k.float().repeat_interleave(H, 1).transpose(0, 1)[None]
    vf = v.float().repeat_interleave(H, 1).transpose(0, 1)[None]
    ref = F.scaled_dot_product_attention(qf, kf, vf, attn_mask=mask)[0]   # [H, T, D]
    assert (out.float().transpose(0, 1) - ref).abs().max() < 2e-2
    assert (o[0].float() - ref).abs().max() < 2e-2


@pytest.mark.skipif(not CUDA, reason="needs a CUDA GPU")
def test_snippet_sdpa(capsys):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        with pytest.raises(RuntimeError, match="No available kernel"):
            sdpa_demo()
    lines = capsys.readouterr().out.strip().splitlines()
    printed = [ln for ln in lines if ln.startswith("[")]
    assert printed[0].startswith("[1, 2, 0, 3, 4]") or not torch.__version__.startswith("2.13")
    ops_causal, ops_band = printed[1], printed[2]
    assert "flash_attention" in ops_causal or "cudnn_attention" in ops_causal
    if torch.__version__.startswith("2.13") and torch.cuda.get_device_capability()[0] < 9:
        assert "attention_math" in ops_band


def _sdpa_ops(fn):
    from torch.profiler import profile, ProfilerActivity
    with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
        fn()
    return {e.key for e in prof.key_averages() if e.key.startswith("aten::_scaled_dot_product")}


@pytest.mark.skipif(not CUDA, reason="needs a CUDA GPU")
def test_band_mask_gqa_cudnn_first_then_deterministic_math():
    """The Section 8 trap. With cuDNN first in the order (the H100/B200 default) a dense band mask + GQA runs
    cuDNN; deterministic mode refuses cuDNN and the same call silently runs the math backend."""
    from torch.backends.cuda import SDPAParams, can_use_cudnn_attention
    from torch.nn.attention import SDPBackend, sdpa_kernel
    torch.manual_seed(0)
    q = torch.randn(1, 24, 1024, 128, device="cuda", dtype=torch.bfloat16)
    k, v = (torch.randn(1, 2, 1024, 128, device="cuda", dtype=torch.bfloat16) for _ in range(2))
    i = torch.arange(1024, device="cuda")
    band = (i[None, :] <= i[:, None]) & (i[:, None] - i[None, :] <= 512)
    if not can_use_cudnn_attention(SDPAParams(q, k, v, band, 0.0, False, True), False):
        pytest.skip("cuDNN SDPA cannot take this call on this GPU/build")
    order = [SDPBackend.CUDNN_ATTENTION, SDPBackend.FLASH_ATTENTION, SDPBackend.EFFICIENT_ATTENTION, SDPBackend.MATH]
    call = lambda: F.scaled_dot_product_attention(q, k, v, attn_mask=band, enable_gqa=True)  # noqa: E731
    ref = F.scaled_dot_product_attention(q.float(), k.float().repeat_interleave(12, 1),
                                         v.float().repeat_interleave(12, 1), attn_mask=band)
    with sdpa_kernel(order, set_priority=True):
        assert any("cudnn_attention" in n for n in _sdpa_ops(call))
        assert (call().float() - ref).abs().max() < 2e-2
    prev, prev_warn = torch.are_deterministic_algorithms_enabled(), torch.is_deterministic_algorithms_warn_only_enabled()
    try:
        torch.use_deterministic_algorithms(True)
        with sdpa_kernel(order, set_priority=True), warnings.catch_warnings():
            warnings.simplefilter("ignore")
            assert any("attention_math" in n for n in _sdpa_ops(call))
    finally:
        torch.use_deterministic_algorithms(prev, warn_only=prev_warn)
