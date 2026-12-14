"""MXFP8 quantiser: bit-exact against the reference, exact RCEIL, documented NaN/inf rules, scale layout."""
import math
import os
import sys

import pytest
import torch

sys.path.insert(0, os.path.dirname(__file__))
from t10_mxfp8 import mxfp8_dequantize, mxfp8_quantize, mxfp8_quantize_ref, scales_to_blocked  # noqa: E402

CUDA = torch.cuda.is_available()
gpu = pytest.mark.skipif(not CUDA, reason="needs a CUDA GPU (Triton kernels)")


def data(m, k, kind, seed=0):
    g = torch.Generator(device="cpu").manual_seed(seed)
    x = torch.randn(m, k, generator=g)
    if kind == "heavy":                                    # outliers spanning many binades
        x = x * torch.exp(2 * torch.randn(m, k, generator=g))
    return x.to(torch.bfloat16)


def same_bytes(a, b):
    return torch.equal(a.view(torch.uint8).cpu(), b.view(torch.uint8).cpu())


@gpu
@pytest.mark.parametrize("m,k", [(100, 96), (64, 2560), (3, 32), (129, 512)])  # odd M, K not a tile multiple
@pytest.mark.parametrize("kind", ["normal", "heavy"])
def test_bit_exact_vs_reference(m, k, kind):
    x = data(m, k, kind)
    q, s = mxfp8_quantize(x.cuda())
    qr, sr = mxfp8_quantize_ref(x)
    assert torch.equal(s.cpu(), sr) and same_bytes(q, qr)


def test_rceil_worked_example_cpu():
    x = torch.zeros(1, 32, dtype=torch.bfloat16)
    x[0, :31] = torch.linspace(-1, 1, 31)
    x[0, 31] = 500.0                                       # amax = 500 > 448
    q, s = mxfp8_quantize_ref(x)
    assert s.item() - 127 == 1                             # scale 2^1 (rounded UP)
    assert q[0, 31].float().item() == 256.0               # 500 / 2 = 250 -> nearest E4M3 is 256
    assert mxfp8_dequantize(q, s)[0, 31].item() == 512.0   # +2.4 % error
    floor_scale = 2.0 ** math.floor(math.log2(500 / 448))  # the OCP-style floor would pick 2^0 ...
    assert min(500 / floor_scale, 448) == 448              # ... and clip 500 to 448: -10.4 % error


def test_scale_is_exact_ceil_log2_cpu():
    g = torch.Generator().manual_seed(3)
    amax = torch.exp(torch.empty(4000).uniform_(-30, 30, generator=g))
    amax = torch.cat([amax, torch.tensor([448.0, 449.0, 896.0, 1.0, 1.75 * 2**-10])])  # exact boundaries
    x = torch.zeros(amax.numel(), 32)
    x[:, 0] = amax
    _, s = mxfp8_quantize_ref(x)
    want = torch.tensor([math.ceil(math.log2(a / 448.0)) for a in amax.double().tolist()])
    assert torch.equal(s[:, 0].long() - 127, want.long())


def test_dequant_relative_error_bound_cpu():
    x = data(256, 512, "heavy").float()
    q, s = mxfp8_quantize_ref(x)
    d = mxfp8_dequantize(q, s)
    blk_amax = x.abs().reshape(256, 16, 32).amax(-1, keepdim=True).expand(-1, -1, 32).reshape(256, 512)
    normal = x.abs() >= blk_amax * 2.0**-6 / 448 * 2       # stays in E4M3's normal range after scaling
    rel = ((d - x).abs() / x.abs())[normal & (x != 0)]
    assert rel.max().item() <= 2.0**-4 + 1e-7              # 3 mantissa bits: half an ulp = 1/16


@gpu
def test_nan_and_inf_poison_only_their_block():
    x = data(2, 96, "normal").cuda()
    x[0, 3] = float("nan")
    x[1, 40] = float("inf")
    q, s = mxfp8_quantize(x)
    assert s.tolist()[0][0] == 255 and s.tolist()[1][1] == 255          # E8M0 NaN code
    qf = q.float()
    assert torch.isnan(qf[0, :32]).all() and torch.isnan(qf[1, 32:64]).all()
    assert torch.isfinite(qf[0, 32:]).all() and torch.isfinite(qf[1, :32]).all()
    assert same_bytes(q, mxfp8_quantize_ref(x.cpu())[0])


@gpu
def test_zero_block_and_empty_input():
    x = torch.zeros(4, 64, device="cuda", dtype=torch.bfloat16)
    q, s = mxfp8_quantize(x)
    assert torch.count_nonzero(s) == 0 and torch.count_nonzero(q.view(torch.uint8)) == 0
    q0, s0 = mxfp8_quantize(torch.empty(0, 64, device="cuda", dtype=torch.bfloat16))
    assert q0.shape == (0, 64) and s0.shape == (0, 2)


def test_blocked_scale_layout_order_cpu():
    rows = torch.arange(128, dtype=torch.uint8).view(128, 1).repeat(1, 4)
    b = scales_to_blocked(rows)
    assert b.numel() == 512
    assert b[::4][:8].tolist() == [0, 32, 64, 96, 1, 33, 65, 97]      # (row % 32) * 16 + (row // 32) * 4 + k
