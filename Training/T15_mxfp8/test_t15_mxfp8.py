"""Tests for Lesson 15 (FP8, MXFP8 & NVFP4 recipes). Run from the project root:
    python -m pytest Training/T15_mxfp8 -q
"""
import math
import os
import sys

import pytest
import torch

sys.path.insert(0, os.path.dirname(__file__))
from mxfp8 import (DelayedScaler, e2m1_round, fake_quant_fp8_blockwise,  # noqa: E402
                   distinct_scales_per_column_group, fp8_per_tensor_roundtrip, heavy_tailed,
                   mx_matmul, mx_quantize, mx_roundtrip, mx_scale_exponent, mxfp4_roundtrip,
                   nvfp4_roundtrip, quant_health, random_hadamard, rel_err, requantize_row_to_col,
                   rht_blocks)

torch.manual_seed(0)


def gen(seed):
    return torch.Generator().manual_seed(seed)


# ---------------------------------------------------------------- J3: scale rounding, E8M0
def test_rceil_fits_the_block_max_floor_clips_it():
    x = torch.linspace(-3, 3, 32)
    x[0] = 500.0
    assert float(mx_roundtrip(x, rounding="floor")[0]) == 448.0       # clipped: -10.4 %
    assert float(mx_roundtrip(x, rounding="rceil")[0]) == 512.0       # 250 -> 256 in E4M3: +2.4 %


def test_floor_clips_about_one_block_in_five():
    xb = torch.randn(50_000, 32, generator=gen(1)) * torch.exp2(torch.rand(50_000, 1, generator=gen(2)) * 20 - 10)
    amax = xb.abs().amax(-1, keepdim=True)
    clipped = (amax / torch.exp2(mx_scale_exponent(amax, 448.0, "floor")) > 448).float().mean()
    assert abs(float(clipped) - math.log2(2 / 1.75)) < 0.01             # ~19.3 % of blocks
    ok = amax / torch.exp2(mx_scale_exponent(amax, 448.0, "rceil"))
    assert float(ok.max()) <= 448.0 and float(ok.min()) > 224.0          # RCEIL wastes < 1 binade


def test_scales_are_exact_e8m0_powers_of_two():
    x = torch.randn(64, 256, generator=gen(3)) * 1e-3
    q, e8, scale = mx_quantize(x)
    assert q.dtype == torch.float8_e4m3fn and e8.dtype == torch.uint8
    assert torch.equal(torch.exp2(torch.log2(scale)), scale)            # powers of two
    as_e8m0 = e8.view(torch.float8_e8m0fnu).float()                       # PyTorch's own E8M0 decode
    assert torch.equal(as_e8m0, scale)


# ---------------------------------------------------------------- J3: E4M3 also for gradients
def test_inside_blocks_e4m3_beats_e5m2_and_per_tensor_e4m3_flushes():
    gr = torch.randn(2048, 1024, generator=gen(4)) * torch.exp(torch.randn(2048, 1, generator=gen(5)) * 2) * 1e-6
    e4 = rel_err(mx_roundtrip(gr, elem=torch.float8_e4m3fn), gr)
    e5 = rel_err(mx_roundtrip(gr, elem=torch.float8_e5m2), gr)
    assert e4 < 0.6 * e5                                                  # one more mantissa bit: ~2x smaller
    pt = fp8_per_tensor_roundtrip(gr, elem=torch.float8_e4m3fn)
    assert float(((pt == 0) & (gr != 0)).float().mean()) > 0.01           # per-tensor E4M3 underflows
    mx = mx_roundtrip(gr, elem=torch.float8_e4m3fn)
    assert float(((mx == 0) & (gr != 0)).float().mean()) < 1e-3


# ---------------------------------------------------------------- J2: per-tensor vs blocks
def test_per_tensor_scaling_destroys_small_tokens_blocks_do_not():
    X = heavy_tailed((1024, 1024), seed=11)
    W = torch.randn(512, 1024, generator=gen(6)) * 0.02
    ref = X.double() @ W.double().T

    def worst_row(Y):
        return float(((Y.double() - ref).norm(dim=1) / ref.norm(dim=1)).max())
    assert worst_row(fp8_per_tensor_roundtrip(X) @ fp8_per_tensor_roundtrip(W).T) > 0.3
    assert worst_row(mx_matmul(X, W)) < 0.1


def test_delayed_scaling_clips_the_spike_then_wastes_range():
    ds = DelayedScaler(history=16)
    log = {}
    for t in range(200):
        x = torch.randn(4096, generator=gen(1000 + t))
        if t == 150:
            x[17] = 40.0
        _, clipped, used = ds.cast(x)
        log[t] = (clipped, used)
    assert log[150][0] >= 1                                               # the outlier is clipped
    assert log[151][1] == pytest.approx(40.0) and log[166][1] == pytest.approx(40.0)   # 16 stale steps
    assert log[167][1] < 10.0                                             # history forgot the spike
    # current scaling never clips by construction
    x = torch.randn(4096, generator=gen(7))
    x[3] = 40.0
    assert float(fp8_per_tensor_roundtrip(x).abs().max()) == pytest.approx(40.0, rel=1e-6)


def test_mxfp8_matmul_error_band():
    a = torch.randn(512, 1024, generator=gen(8))
    w = torch.randn(256, 1024, generator=gen(9))
    ref = a.double() @ w.double().T
    assert rel_err((a.bfloat16() @ w.bfloat16().T).double(), ref) < 5e-3
    assert 1e-2 < rel_err(mx_matmul(a, w).double(), ref) < 6e-2


# ---------------------------------------------------------------- J4 / C17: transposes
def test_row_wise_copy_cannot_serve_wgrad():
    X = heavy_tailed((256, 256), seed=12)
    assert distinct_scales_per_column_group(X) > 1        # one 32-row column group mixes scales


def test_requantize_from_rowwise_is_nearly_lossless_for_e4m3_but_not_fp4():
    T = torch.randn(512, 512, generator=gen(13))
    direct, via = mx_roundtrip(T, axis=0), requantize_row_to_col(T)
    assert float((direct != via).float().mean()) < 1e-3                  # only E4M3-subnormal elements
    d = mxfp4_roundtrip(T.T.contiguous()).T
    v = mxfp4_roundtrip(mxfp4_roundtrip(T).T.contiguous()).T
    assert float((d != v).float().mean()) > 0.01                         # FP4: the error compounds
    assert rel_err(v, T) > rel_err(d, T)


# ---------------------------------------------------------------- J6: NVFP4 ingredients
def test_nvfp4_2d_weight_blocks_give_identical_forward_and_backward_copies():
    W = torch.randn(256, 512, generator=gen(14))
    row = nvfp4_roundtrip(W, two_d=True)
    col = nvfp4_roundtrip(W.T.contiguous(), two_d=True).T
    assert torch.equal(row, col)
    assert not torch.equal(nvfp4_roundtrip(W), nvfp4_roundtrip(W.T.contiguous()).T)


def test_nvfp4_e4m3_scales_beat_mxfp4_power_of_two_scales():
    B = torch.randn(2048, 16, generator=gen(15))
    B[:, 3] = 9.0
    B = B.reshape(1, -1)
    assert rel_err(nvfp4_roundtrip(B), B) < 0.7 * rel_err(mxfp4_roundtrip(B, block=16), B)


def test_random_hadamard_is_orthonormal_and_spreads_outliers():
    R = random_hadamard(16, seed=0)
    assert torch.allclose(R @ R.T, torch.eye(16), atol=1e-6)
    x = torch.randn(8, 64, generator=gen(16))
    w = torch.randn(4, 64, generator=gen(17))
    assert torch.allclose(rht_blocks(x, R) @ rht_blocks(w, R).T, x @ w.T, atol=1e-4)   # GEMM unchanged
    B = torch.randn(1024, 16, generator=gen(18))
    B[:, 5] = 9.0
    B = B.reshape(1, -1)
    Br = rht_blocks(B, R)
    zeros_plain = float(((nvfp4_roundtrip(B) == 0) & (B != 0)).float().mean())
    zeros_rht = float(((nvfp4_roundtrip(Br) == 0) & (Br != 0)).float().mean())
    assert zeros_plain > 0.15 and zeros_rht < 0.05


def test_stochastic_rounding_is_unbiased_nearest_is_not():
    x = torch.full((200_000,), 0.2)
    assert float(e2m1_round(x).abs().max()) == 0.0                        # always rounds 0.2 to 0
    sr = e2m1_round(x, stochastic=True, generator=gen(19))
    assert abs(float(sr.mean()) - 0.2) < 0.005


# ---------------------------------------------------------------- J3: naive truncation of the scale
def test_truncating_the_fp32_scale_clips_almost_every_block_max():
    xb = torch.randn(20_000, 32, generator=gen(21)) * torch.exp2(torch.rand(20_000, 1, generator=gen(22)) * 16 - 8)
    amax = xb.abs().amax(-1, keepdim=True)
    ratio = amax / torch.exp2(mx_scale_exponent(amax, 448.0, "truncate"))
    assert float((ratio > 448).float().mean()) > 0.99                    # max lands in [448, 896)
    assert float(ratio.max()) < 896


# ---------------------------------------------------------------- J8: health counters you would log
def test_quant_health_counters():
    h = quant_health(torch.randn(512, 512, generator=gen(23)))
    assert h["clip_frac"] == 0.0 and h["zero_frac"] < 1e-3 and 0.02 < h["rel_err"] < 0.035
    x = torch.randn(64, 64, generator=gen(24)) * 1e-3
    x[:, 0] = 1e4                                     # 1e7 dynamic range inside the first block of each row
    h = quant_health(x)
    assert h["clip_frac"] == 0.0                                          # RCEIL never clips ...
    assert abs(h["zero_frac"] - 31 / 64) < 0.01                           # ... but the outlier's 31 block-mates vanish


# ---------------------------------------------------------------- J14: QAT fake quantization
def test_fake_quant_ste_forward_on_grid_backward_identity():
    w = (torch.randn(256, 256, generator=gen(20)) * 0.05).requires_grad_()
    y = fake_quant_fp8_blockwise(w)
    assert len(torch.unique(y.detach()[:128, :128])) <= 256              # at most 2^8 FP8 codes per block
    assert rel_err(y.detach(), w.detach()) < 0.05
    y.sum().backward()
    assert torch.equal(w.grad, torch.ones_like(w))                        # straight-through


# ---------------------------------------------------------------- real FP8 tensor cores (Ada+)
@pytest.mark.skipif(not torch.cuda.is_available() or torch.cuda.get_device_capability() < (8, 9),
                    reason="needs an FP8-capable GPU (sm_89 or newer)")
def test_real_fp8_gemm_matches_the_emulation():
    import torch.nn.functional as F
    a = torch.randn(1024, 1024, device="cuda")
    b = torch.randn(1024, 1024, device="cuda")
    sa, sb = a.abs().amax() / 448, b.abs().amax() / 448
    a8 = (a / sa).to(torch.float8_e4m3fn)
    b8 = (b / sb).to(torch.float8_e4m3fn).t().contiguous().t()
    y = F.scaled_mm(a8, b8, sa, F.ScalingType.TensorWise, sb, F.ScalingType.TensorWise,
                    output_dtype=torch.float32)
    emu = (a8.float() * sa) @ (b8.float() * sb)
    assert rel_err(y, emu) < 1e-3
