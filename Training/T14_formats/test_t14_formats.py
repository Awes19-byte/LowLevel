"""Tests for Lesson 14 (number formats). Run from the project root:
    python -m pytest Training/T14_formats -q
"""
import math
import os
import sys

import numpy as np
import pytest
import torch

sys.path.insert(0, os.path.dirname(__file__))

from accumulation import fp8_gemm_error, toy_accumulate          # noqa: E402
from block_scaling import (E2M1, E4M3, STORAGE_BITS, compare, demo_values, mulberry32,  # noqa: E402
                           mx, nvfp4)
from formats import FORMATS, quantize, to_bits, ulp               # noqa: E402
from loss_scaling import GRADS, DynamicLossScaler, gradscaler_trajectory, roundtrip  # noqa: E402
from updates import drift, muon_relative_update, muon_step_in_bf16, race, stochastic_round_to_bf16  # noqa: E402

TORCH = {'bf16': torch.bfloat16, 'fp16': torch.float16, 'e4m3': torch.float8_e4m3fn, 'e5m2': torch.float8_e5m2}


def test_format_constants():
    f = FORMATS
    assert (f['e4m3'].max, f['e4m3'].min_normal, f['e4m3'].min_subnormal) == (448.0, 2 ** -6, 2 ** -9)
    assert (f['e5m2'].max, f['fp16'].max) == (57344.0, 65504.0)
    assert (f['e2m1'].max, f['e3m2'].max, f['e2m3'].max) == (6.0, 28.0, 7.5)
    assert f['tf32'].bits == 19 and f['bf16'].eps == 2 ** -7 and f['fp16'].min_subnormal == 2 ** -24
    for name, dt in TORCH.items():                     # agree with torch.finfo
        fi = torch.finfo(dt)
        assert f[name].max == fi.max and f[name].min_normal == fi.tiny and f[name].eps == fi.eps


@pytest.mark.parametrize('name', list(TORCH))
def test_quantize_matches_torch_casts(name):
    rng = np.random.default_rng(1)
    mag = np.exp2(rng.uniform(-30, 20, 20000))
    x = (mag * rng.choice([-1, 1], mag.size)).astype(np.float32)
    x = np.concatenate([x, np.float32([0.0, 460.0, 470.0, 500.0, 6e4, 7e4, np.inf, -np.inf])])
    ref = torch.from_numpy(x).to(TORCH[name]).double().numpy()
    got = quantize(x.astype(np.float64), FORMATS[name])
    assert np.array_equal(got, ref)                    # bit-exact, including saturation (E4M3) and overflow to inf


def test_e4m3_saturates_even_inf_in_torch():
    assert torch.tensor([500.0, float('inf')]).to(torch.float8_e4m3fn).float().tolist() == [448.0, 448.0]


@pytest.mark.parametrize('name,view', [('e4m3', torch.uint8), ('e5m2', torch.uint8), ('bf16', torch.int16),
                                       ('fp16', torch.int16)])
def test_bit_patterns_match_torch(name, view):
    f = FORMATS[name]
    vals = quantize(np.array([0.1, -3.14159, 1e-3, 300.0, 2.0 ** -9, -0.75]), f)
    t = torch.tensor(vals, dtype=torch.float64).to(TORCH[name]).view(view)
    for v, raw in zip(vals, t.tolist()):
        assert to_bits(v, f).replace('|', '') == format(raw & ((1 << f.bits) - 1), f'0{f.bits}b')


def test_e2m1_grid_and_ties():
    grid = sorted(set(quantize(np.linspace(-7, 7, 2801), E2M1).tolist()))
    assert grid == [-6, -4, -3, -2, -1.5, -1, -0.5, 0, 0.5, 1, 1.5, 2, 3, 4, 6]
    assert quantize(np.array([5.0, 2.5, 1.25, 0.25]), E2M1).tolist() == [4.0, 2.0, 1.0, 0.0]   # ties to even
    assert ulp(1.0, FORMATS['bf16']) == 2 ** -7 and ulp(2.0 ** -130, FORMATS['bf16']) == 2.0 ** -133


def test_bf16_update_race():
    _, f = race(delta=1e-3, steps=1000, n=256)
    assert f['bf16 RNE'] == 1.0                        # every 1e-3 update is below half an ULP (2^-8)
    assert abs(f['fp32 master'] - 2.0) < 1e-3
    assert abs(f['bf16 Kahan'] - 2.0) <= 2 ** -6       # within one bf16 ULP at 2.0
    assert abs(f['bf16 SR mean'] - 2.0) < 0.02         # unbiased on average


def test_stochastic_rounding_is_unbiased():
    x = torch.full((200_000,), 1.0 + 0.3 * 2 ** -7)
    y = stochastic_round_to_bf16(x, torch.Generator().manual_seed(0)).float()
    assert set(y.unique().tolist()) == {1.0, 1.0 + 2 ** -7}
    assert abs(y.mean().item() - x[0].item()) < 4 * 2 ** -7 * math.sqrt(0.21 / x.numel())


def test_kolibri_muon_update_vs_bf16():
    assert muon_relative_update(512, 2560) == pytest.approx(4.47e-4, rel=1e-2)
    assert muon_relative_update(2560, 512) == pytest.approx(1e-3, rel=1e-6)
    assert max(muon_relative_update(512, 2560), muon_relative_update(2560, 512), 2 ** -12) < 2 ** -9
    s = muon_step_in_bf16(512, 2560)
    assert s['decay_changed'] == 0.0                   # W*(1-2^-12) never moves a bf16 value
    assert s['changed'] < 0.3 and s['cosine'] < 0.8    # only the smallest weights move; the update is distorted


def test_muon_drift_rne_stalls_sr_and_kahan_track():
    r = drift(steps=100, d_out=128, d_in=640)          # same aspect ratio as a Kolibri expert gate/up matrix
    assert r['bf16 RNE'] > 0.8                          # bf16 storage alone barely follows the fp32 master
    assert r['bf16 + Kahan'] < 0.1 < r['bf16 + SR'] < 0.5   # Kahan error ~1/steps, SR noise ~1/sqrt(steps)


def test_fp16_needs_loss_scaling_bf16_does_not():
    plain, scaled, bf = (roundtrip(GRADS, torch.float16), roundtrip(GRADS, torch.float16, 2.0 ** 16),
                         roundtrip(GRADS, torch.bfloat16))
    assert plain[-1] == 0.0 and plain[-2] == 2.0 ** -24          # flushed / snapped to the smallest subnormal
    assert all(abs(s - g) / g < 1e-2 for s, g in zip(scaled, GRADS))
    assert all(abs(b - g) / g < 2 ** -8 for b, g in zip(bf, GRADS))
    assert roundtrip([7e4], torch.float16)[0] == math.inf          # scaling cannot fix forward overflow


def test_dynamic_scaler_matches_torch_gradscaler():
    inf_steps, n = {2, 3, 9}, 14
    ref = gradscaler_trajectory(inf_steps, n, init_scale=8.0, growth_interval=3)
    s = DynamicLossScaler(init_scale=8.0, growth_interval=3)
    mine = []
    for t in range(n):
        s.update(t in inf_steps)
        mine.append(s.scale)
    assert mine == ref


def test_block_scaling():
    blk = np.ones(32)
    blk[0] = 500.0
    assert mx(blk, E4M3, 32, 'floor')[0] == 448.0 and mx(blk, E4M3, 32, 'ceil')[0] == 512.0
    assert STORAGE_BITS == {'mxfp8': 8.25, 'mxfp6': 6.25, 'mxfp4': 4.25, 'nvfp4': 4.5}
    r10, r100 = compare(10.0), compare(100.0)
    nv, m4 = 'NVFP4 (E2M1, 16, E4M3 + FP32)', 'MXFP4 (E2M1, 32, E8M0)'
    assert r10[nv]['outlier_err'] == 0.0 and r10[m4]['outlier_err'] == pytest.approx(0.2)
    assert r100[nv]['zeros'] < r100[m4]['zeros'] and r100[nv]['rms_ordinary'] < r100[m4]['rms_ordinary']
    assert compare(1.0)[nv]['rms_ordinary'] < compare(1.0)[m4]['rms_ordinary']   # E4M3 scales fit better
    x = demo_values(outlier=50.0)                       # MXFP8 emulation == torch's E4M3 cast per block
    xb = x.reshape(-1, 32)
    X = np.exp2(np.ceil(np.log2(np.abs(xb).max(1, keepdims=True) / 448)))
    ref = (torch.from_numpy(xb / X).to(torch.float8_e4m3fn).double().numpy() * X).reshape(-1)
    assert np.array_equal(mx(x, E4M3), ref)
    assert np.all(np.isfinite(nvfp4(x)))


def test_prng_matches_javascript():
    r = mulberry32(7)                                   # values printed by the JS widget's generator (node 20)
    assert [r() for _ in range(3)] == [0.011704753153026104, 0.06195825757458806, 0.97690763277933]
    assert demo_values(outlier=0.0)[:2].tolist()[0] == -0.4337066494003938


def test_toy_accumulator_promotion():
    for mode in ['rne', 'rz']:
        assert toy_accumulate(1024, mode=mode, trials=6) > 10 * toy_accumulate(1024, mode=mode, promote_every=128,
                                                                               trials=6)


@pytest.mark.skipif(not torch.cuda.is_available() or torch.cuda.get_device_capability() < (8, 9),
                    reason='needs an FP8-capable GPU (Ada sm_89 or newer)')
def test_fp8_fast_accumulation_on_gpu():
    d256, d4k = fp8_gemm_error(256, False), fp8_gemm_error(4096, False)
    f256, f4k = fp8_gemm_error(256, True), fp8_gemm_error(4096, True)
    assert abs(d4k) < 2e-3 and abs(d4k - d256) < 3e-4     # default (promoting) path: flat in K
    assert f4k < 10 * f256 < 0                              # fast accumulation: loses more and more as K grows
    assert abs(f4k) > 20 * abs(d4k)
