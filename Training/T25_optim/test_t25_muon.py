"""Tests for muon.py: Newton-Schulz behaviour, batched NS, the optimizer vs torch.optim.Muon,
independent vs coupled weight decay, the spectral update size, and the FLOP formula.

Run from the project root:
    /home/o-mahfoudhi/anaconda3/envs/Experiment/bin/python -m pytest Training/T25_optim -q
"""
import os
import sys

import pytest
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from muon import KolibriMuon, ns5, ns_flops, shape_scale, sigma_map, singular_values  # noqa: E402


def test_sigma_map_matches_published_table():
    # 5 quintic iterations: 0.001 -> 0.47, 0.01 -> 0.70, 0.1 -> 0.71, 0.5 -> 0.77, 1.0 -> 0.70
    got = sigma_map([1e-3, 1e-2, 0.1, 0.5, 1.0], steps=5)
    torch.testing.assert_close(got, torch.tensor([0.471, 0.699, 0.712, 0.765, 0.696], dtype=torch.float64),
                               atol=2e-3, rtol=0)
    # the slow cubic-like baseline is precise near 1 but slow for small sigma
    assert float(sigma_map(0.01, 5, (2.0, -1.5, 0.5))) < 0.35


def test_ns_only_moves_singular_values():
    """In float64, NS5(U S V^T) == U phi^5(S / ||S||_F) V^T: the singular vectors are untouched."""
    torch.manual_seed(0)
    m, n = 24, 40
    U, _ = torch.linalg.qr(torch.randn(m, m, dtype=torch.float64))
    V, _ = torch.linalg.qr(torch.randn(n, m, dtype=torch.float64))
    s = torch.logspace(0, -2, m, dtype=torch.float64)
    G = (U * s) @ V.T
    want = (U * sigma_map(s / s.norm(), 5)) @ V.T
    torch.testing.assert_close(ns5(G, dtype=torch.float64, eps=0.0), want, rtol=0, atol=1e-10)


@pytest.mark.parametrize("shape", [(256, 1024), (1024, 256)])
def test_ns5_bf16_lands_in_band(shape):
    torch.manual_seed(1)
    sv = singular_values(ns5(torch.randn(*shape)))
    assert 0.6 < float(sv.min()) and float(sv.max()) < 1.25, (float(sv.min()), float(sv.max()))


def test_batched_ns_equals_loop():
    torch.manual_seed(2)
    X = torch.randn(6, 32, 80)
    batched = ns5(X, dtype=torch.float32)
    looped = torch.stack([ns5(X[i], dtype=torch.float32) for i in range(6)])
    torch.testing.assert_close(batched, looped, rtol=1e-5, atol=1e-6)


def test_matches_torch_optim_muon():
    """Coupled WD + Keller's 'original' scaling == torch.optim.Muon (both run NS in bf16)."""
    torch.manual_seed(3)
    shapes = [(64, 32), (32, 64)]
    ours = [torch.nn.Parameter(torch.randn(*s)) for s in shapes]
    ref = [torch.nn.Parameter(p.detach().clone()) for p in ours]
    o1 = KolibriMuon(ours, lr=0.02, weight_decay=0.1, scale="original", wd_mode="coupled")
    o2 = torch.optim.Muon(ref, lr=0.02, weight_decay=0.1)
    start = [p.detach().clone() for p in ours]
    for step in range(3):
        g = [torch.randn(*s) for s in shapes]
        for p, q, gi in zip(ours, ref, g):
            p.grad, q.grad = gi.clone(), gi.clone()
        o1.step()
        o2.step()
    for p, q, s0 in zip(ours, ref, start):
        d1, d2 = p.detach() - s0, q.detach() - s0
        cos = torch.nn.functional.cosine_similarity(d1.flatten(), d2.flatten(), dim=0)
        assert cos > 0.999, float(cos)
        assert abs(float(d1.norm() / d2.norm()) - 1) < 1e-2


def test_independent_vs_coupled_weight_decay():
    """With zero gradients only decay acts: independent decay ignores the LR, coupled decay scales with it."""
    for lr in (1e-3, 1e-1):
        W = torch.nn.Parameter(torch.ones(8, 4))
        opt = KolibriMuon([W], lr=lr, weight_decay=2 ** -12, wd_mode="independent")
        for _ in range(100):
            W.grad = torch.zeros_like(W)
            opt.step()
        torch.testing.assert_close(W.detach(), torch.full((8, 4), (1 - 2 ** -12) ** 100))
        V = torch.nn.Parameter(torch.ones(8, 4))
        opt = KolibriMuon([V], lr=lr, weight_decay=0.1, wd_mode="coupled")
        for _ in range(100):
            V.grad = torch.zeros_like(V)
            opt.step()
        torch.testing.assert_close(V.detach(), torch.full((8, 4), (1 - lr * 0.1) ** 100))


def test_spectral_update_size_for_kolibri_expert():
    """Expert up/gate matrix [512, 2560] at LR 1e-3: update RMS ~ 1e-3 * sqrt(512/2560) * ~0.9/sqrt(2560)."""
    torch.manual_seed(4)
    W = torch.nn.Parameter(torch.randn(512, 2560) / 2560 ** 0.5)
    W.grad = torch.randn_like(W)
    before = W.detach().clone()
    KolibriMuon([W], lr=1e-3).step()
    rms = float((W.detach() - before * (1 - 2 ** -12)).pow(2).mean().sqrt())
    assert 5e-6 < rms < 1.2e-5, rms
    assert abs(shape_scale((2560, 512)) - 5 ** 0.5) < 1e-12 and abs(shape_scale((512, 2560)) - 0.2 ** 0.5) < 1e-12


def test_stacked_experts_use_batched_ns():
    """A 3-D [E, out, in] parameter is E independent matrices: same direction as slice-by-slice."""
    torch.manual_seed(5)
    E = torch.nn.Parameter(torch.randn(4, 16, 40))
    S = [torch.nn.Parameter(E.detach()[i].clone()) for i in range(4)]
    g = torch.randn(4, 16, 40)
    E.grad = g.clone()
    for i, p in enumerate(S):
        p.grad = g[i].clone()
    e0 = E.detach().clone()
    KolibriMuon([E], lr=1e-2).step()
    KolibriMuon(S, lr=1e-2).step()
    for i in range(4):
        d1, d2 = (E.detach()[i] - e0[i]).flatten(), (S[i].detach() - e0[i]).flatten()
        assert torch.nn.functional.cosine_similarity(d1, d2, dim=0) > 0.999


def test_ns_flops_for_kolibri():
    assert ns_flops(512, 2560) == ns_flops(2560, 512) == 14_763_950_080
    per_gpu = 3 * 3 * 50 * ns_flops(512, 2560)              # 3 whole experts x 3 matrices x 50 layers
    assert abs(per_gpu - 6.64e12) / 6.64e12 < 1e-3
