"""Validation of the fused residual + RMSNorm kernel: the C14 checklist, made executable.
Run:  python -m pytest Training/T10_kernels -q
"""
import os
import sys

import pytest
import torch

sys.path.insert(0, os.path.dirname(__file__))
from t10_rmsnorm import AddRMSNormFn, add_rmsnorm, add_rmsnorm_ref  # noqa: E402

CUDA = torch.cuda.is_available()
gpu = pytest.mark.skipif(not CUDA, reason="needs a CUDA GPU (Triton kernels)")
EPS = 1e-6


def make(m, n, dtype, device="cuda", seed=0):
    g = torch.Generator(device="cpu").manual_seed(seed)
    x = torch.randn(m, n, generator=g).to(device=device, dtype=dtype)
    r = torch.randn(m, n, generator=g).to(device=device, dtype=dtype)
    w = (torch.rand(n, generator=g) + 0.5).to(device=device, dtype=dtype)
    dy = torch.randn(m, n, generator=g).to(device=device, dtype=dtype)
    dho = torch.randn(m, n, generator=g).to(device=device, dtype=dtype)
    return x, r, w, dy, dho


def fp64_truth(x, r, w, dy, dho):
    """Exact-ish answer: same rounding point for h as the kernel, everything else in float64."""
    h = (x + r).double().requires_grad_()
    w64 = w.double().requires_grad_()
    y = h * torch.rsqrt(h.pow(2).mean(-1, keepdim=True) + EPS) * w64
    torch.autograd.backward((y, h), (dy.double(), dho.double()))
    return y.detach(), h.detach(), h.grad, w64.grad


def close(actual, expected, dtype):
    """dtype-appropriate tolerances; atol scales with the tensor's magnitude (outputs of reductions)."""
    rtol = {torch.bfloat16: 1.6e-2, torch.float32: 1e-5}[dtype]
    scale = expected.abs().max().item() if expected.numel() else 1.0
    torch.testing.assert_close(actual.double(), expected, rtol=rtol, atol=rtol * scale)


@gpu
@pytest.mark.parametrize("m,n", [(1, 7), (5, 1000), (33, 2560), (17, 4097)])   # odd widths: masks
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
def test_forward_backward_match_fp64(m, n, dtype):
    x, r, w, dy, dho = make(m, n, dtype)
    for t in (x, r, w):
        t.requires_grad_()
    y, h, rstd = add_rmsnorm(x, r, w, EPS)
    torch.autograd.backward((y, h), (dy, dho))
    y64, h64, dh64, dw64 = fp64_truth(x.detach(), r.detach(), w.detach(), dy, dho)
    close(y, y64, dtype)
    assert torch.equal(h.double(), h64)                     # h is rounded exactly like aten add
    close(x.grad, dh64, dtype)
    assert torch.equal(x.grad, r.grad)                      # both residual inputs get the same grad
    close(w.grad, dw64, dtype)
    assert rstd.dtype == torch.float32 and rstd.shape == (m,)


@gpu
@pytest.mark.parametrize("m,n", [(3, 40), (2, 33)])
def test_gradcheck_runs_on_the_real_kernel_in_float64(m, n):
    x, r, w, _, _ = make(m, n, torch.float64)
    args = tuple(t.requires_grad_() for t in (x, r, w))
    assert torch.autograd.gradcheck(lambda a, b, c: add_rmsnorm(a, b, c, EPS)[:2], args)
    assert torch.autograd.gradcheck(lambda a, b, c: AddRMSNormFn.apply(a, b, c, EPS)[:2], args)


def test_reference_formula_gradcheck_cpu():
    x, r, w, _, _ = make(3, 16, torch.float64, device="cpu")
    args = tuple(t.requires_grad_() for t in (x, r, w))
    assert torch.autograd.gradcheck(lambda a, b, c: add_rmsnorm_ref(a, b, c, EPS), args)


@gpu
def test_opcheck_registration():
    x, r, w, _, _ = make(8, 64, torch.float32)
    torch.library.opcheck(add_rmsnorm, (x.requires_grad_(), r.requires_grad_(), w.requires_grad_(), EPS))


@gpu
def test_compiles_fullgraph_and_matches_eager():
    torch._dynamo.reset()
    x, r, w, dy, dho = make(16, 256, torch.bfloat16)

    def block(a, b, c):
        y, h, _ = add_rmsnorm(a, b, c, EPS)
        return y * 2.0, h                                   # neighbouring pointwise work around the op

    outs = []
    for f in (block, torch.compile(block, fullgraph=True)):  # fullgraph: a graph break would raise
        a, b, c = (t.clone().requires_grad_() for t in (x, r, w))
        y, h = f(a, b, c)
        torch.autograd.backward((y, h), (dy, dho))
        outs.append([y, h, a.grad, c.grad])
    for e, k in zip(*outs):
        torch.testing.assert_close(k, e)


@gpu
def test_saves_only_h_weight_and_rstd():
    """E10: what autograd keeps alive. Fused: h (bf16) + w + rstd (4 B/row). Eager keeps fp32 copies."""
    m, n = 64, 512
    x, r, w, _, _ = make(m, n, torch.bfloat16)
    sizes = []

    def pack(t):
        sizes.append(t.numel() * t.element_size())
        return t

    for t in (x, r, w):
        t.requires_grad_()
    with torch.autograd.graph.saved_tensors_hooks(pack, lambda t: t):
        add_rmsnorm(x, r, w, EPS)
    fused = sum(sizes)
    assert fused == m * n * 2 + n * 2 + m * 4
    sizes.clear()
    with torch.autograd.graph.saved_tensors_hooks(pack, lambda t: t):
        h = x + r
        xf = h.float()
        (w * (xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + EPS)).to(h.dtype))
    assert sum(sizes) > 3 * fused                           # eager saves fp32 intermediates


@gpu
def test_empty_expert_zero_rows():
    x, r, w, _, _ = make(0, 64, torch.bfloat16)
    for t in (x, r, w):
        t.requires_grad_()
    y, h, rstd = add_rmsnorm(x, r, w, EPS)
    (y.sum() + h.sum()).backward()
    assert y.shape == (0, 64) and rstd.shape == (0,)
    assert torch.count_nonzero(w.grad) == 0 and w.grad.shape == (64,)


@gpu
def test_bitwise_deterministic():
    x, r, w, dy, dho = make(300, 2560, torch.bfloat16)
    runs = []
    for _ in range(2):
        a, b, c = (t.clone().requires_grad_() for t in (x, r, w))
        y, h, _ = add_rmsnorm(a, b, c, EPS)
        torch.autograd.backward((y, h), (dy, dho))
        runs.append([y, h, a.grad, c.grad])
    assert all(torch.equal(p, q) for p, q in zip(*runs))   # no atomics: dW partials are summed in order


@gpu
def test_nan_stays_in_its_row():
    x, r, w, dy, _ = make(6, 128, torch.float32)
    x[2, 5] = float("nan")
    for t in (x, r, w):
        t.requires_grad_()
    y, _, _ = add_rmsnorm(x, r, w, EPS)
    y.backward(dy)
    bad = torch.isnan(y).any(dim=1)
    assert bad.tolist() == [False, False, True, False, False, False]
    assert torch.isnan(y[2]).all()
    assert torch.isfinite(x.grad[[0, 1, 3, 4, 5]]).all()


@gpu
def test_unused_residual_output_gives_none_grad_path():
    x, r, w, dy, _ = make(7, 300, torch.float32)
    for t in (x, r, w):
        t.requires_grad_()
    y, _, _ = add_rmsnorm(x, r, w, EPS)
    y.backward(dy)                                          # h unused: dh_out arrives as None
    y64, _, dh64, dw64 = fp64_truth(x.detach(), r.detach(), w.detach(), dy, torch.zeros_like(dy))
    close(x.grad, dh64, torch.float32)
    close(w.grad, dw64, torch.float32)
