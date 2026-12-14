"""Tests for the chunked linear + cross-entropy (Lesson 09, R9): loss + grads vs naive, and GPU peak memory."""
import pytest
import torch

from fused_linear_ce import (IGNORE_INDEX, LinearCrossEntropy, liger_chunk_size, linear_cross_entropy,
                             naive_linear_ce)

GPU = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA GPU")


def make(T=300, H=48, V=1000, dtype=torch.float32, device="cpu", seed=0, ignore_every=7):
    g = torch.Generator(device=device).manual_seed(seed)
    h = torch.randn(T, H, generator=g, device=device, dtype=dtype).requires_grad_()
    W = (torch.randn(V, H, generator=g, device=device, dtype=dtype) * H ** -0.5).requires_grad_()
    y = torch.randint(0, V, (T,), generator=g, device=device)
    if ignore_every:
        y[::ignore_every] = IGNORE_INDEX            # padding / masked tokens
    return h, W, y


def grads(loss, h, W):
    return torch.autograd.grad(loss, (h, W))


@pytest.mark.parametrize("kw", [dict(chunk_t=64), dict(chunk_t=64, chunk_v=128), dict(chunk_t=1000, chunk_v=333),
                                dict(chunk_t=7, chunk_v=1000), dict(chunk_t=64, grad_in_forward=True),
                                dict(chunk_t=7, grad_in_forward=True)])
def test_t09_loss_and_grads_match_naive_fp32(kw):
    h, W, y = make()
    ref = naive_linear_ce(h, W, y)
    out = linear_cross_entropy(h, W, y, **kw)
    torch.testing.assert_close(out, ref, rtol=1e-6, atol=1e-6)
    for a, b in zip(grads(out, h, W), grads(ref, h, W)):
        torch.testing.assert_close(a, b, rtol=1e-5, atol=1e-7)


@pytest.mark.parametrize("gif", [False, True])
def test_t09_z_loss_matches_naive(gif):
    h, W, y = make(T=200, V=700)
    ref = naive_linear_ce(h, W, y, z_loss=1e-3)
    out = linear_cross_entropy(h, W, y, chunk_t=50, chunk_v=None if gif else 128, z_loss=1e-3, grad_in_forward=gif)
    torch.testing.assert_close(out, ref, rtol=1e-6, atol=1e-6)
    for a, b in zip(grads(out, h, W), grads(ref, h, W)):
        torch.testing.assert_close(a, b, rtol=1e-5, atol=1e-7)


def test_t09_gradcheck_float64():
    h, W, y = make(T=9, H=5, V=13, dtype=torch.float64, ignore_every=4)
    f = lambda a, b: LinearCrossEntropy.apply(a, b, y, 4, 5, IGNORE_INDEX, 1e-2)
    assert torch.autograd.gradcheck(f, (h, W))


@pytest.mark.parametrize("gif", [False, True])
def test_t09_grad_output_is_respected(gif):
    """The custom backward must multiply by grad_output (e.g. loss scaling or a loss weight)."""
    h, W, y = make(T=100, V=300)
    g1 = grads(linear_cross_entropy(h, W, y, chunk_t=32, grad_in_forward=gif), h, W)
    g3 = grads(3.0 * linear_cross_entropy(h, W, y, chunk_t=32, grad_in_forward=gif), h, W)
    for a, b in zip(g3, g1):
        torch.testing.assert_close(a, 3 * b)


def test_t09_all_tokens_ignored_gives_zero_not_nan():
    h, W, y = make(T=40, V=100)
    y[:] = IGNORE_INDEX
    out = linear_cross_entropy(h, W, y, chunk_t=16, chunk_v=32)
    dh, dW = grads(out, h, W)
    assert out.item() == 0.0 and dh.abs().max() == 0 and dW.abs().max() == 0


def test_t09_saves_no_logits():
    """Only h, W, labels, the per-token LSE and the token count are kept for backward: nothing of size T x V."""
    h, W, y = make(T=256, H=32, V=2000)
    saved = []
    with torch.autograd.graph.saved_tensors_hooks(lambda t: saved.append(t.numel()) or t, lambda t: t):
        loss = linear_cross_entropy(h, W, y, chunk_t=64, chunk_v=500)
    assert max(saved) <= W.numel() < 256 * 2000
    assert sum(saved) == h.numel() + W.numel() + y.numel() + 256 + 1
    loss.backward()


def test_t09_large_logits_are_stable():
    """Online LSE with a running max: logits around 1e4 must not overflow."""
    h, W, y = make(T=64, H=16, V=500, ignore_every=0)
    with torch.no_grad():
        W.mul_(3000.0)
    ref = naive_linear_ce(h, W, y)
    out = linear_cross_entropy(h, W, y, chunk_t=16, chunk_v=64)
    assert torch.isfinite(out) and torch.isfinite(ref)
    torch.testing.assert_close(out, ref, rtol=1e-5, atol=1e-3)


def test_t09_liger_chunk_rule_for_kolibri():
    c = liger_chunk_size(49152, 128000, 2560)
    assert c == 1024
    assert c * 128000 * 4 / 1e6 == pytest.approx(524.3, abs=0.1)   # one fp32 chunk of logits, MB


@GPU
def test_t09_bf16_gpu_close_to_naive():
    h, W, y = make(T=1024, H=256, V=8192, dtype=torch.bfloat16, device="cuda")
    ref = naive_linear_ce(h, W, y)
    rh, rW = grads(ref, h, W)
    for kw in (dict(chunk_t=256), dict(chunk_t=256, chunk_v=2048), dict(chunk_t=256, grad_in_forward=True)):
        out = linear_cross_entropy(h, W, y, **kw)
        dh, dW = grads(out, h, W)
        torch.testing.assert_close(out, ref, rtol=2e-3, atol=2e-3)
        assert ((dh.float() - rh.float()).norm() / rh.float().norm()) < 1e-2
        assert ((dW.float() - rW.float()).norm() / rW.float().norm()) < 1e-2


@GPU
def test_t09_no_host_sync_gpu():
    h, W, y = make(T=512, H=64, V=4096, device="cuda")
    torch.cuda.set_sync_debug_mode("error")
    try:
        linear_cross_entropy(h, W, y, chunk_t=128, chunk_v=1024).backward()
    finally:
        torch.cuda.set_sync_debug_mode("default")


def _peak(fn, h, W, y):
    h.grad = W.grad = None
    torch.cuda.synchronize(); torch.cuda.empty_cache()
    base = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    fn(h, W, y).backward()
    torch.cuda.synchronize()
    return torch.cuda.max_memory_allocated() - base


@GPU
def test_t09_peak_memory_gpu():
    """T=4096, H=1024, V=32768, bf16: naive holds ~12 B per logit (bf16 + fp32 copies + grads), chunked does not."""
    T, H, V = 4096, 1024, 32768
    h, W, y = make(T=T, H=H, V=V, dtype=torch.bfloat16, device="cuda", ignore_every=0)
    naive = _peak(naive_linear_ce, h, W, y)
    rows = _peak(lambda a, b, c: linear_cross_entropy(a, b, c, chunk_t=1024), h, W, y)
    blocks = _peak(lambda a, b, c: linear_cross_entropy(a, b, c, chunk_t=1024, chunk_v=8192), h, W, y)
    logits_bf16 = T * V * 2
    assert naive >= 5 * logits_bf16                 # >= 10 B per logit live at the peak (measured: ~12)
    assert rows < naive / 2.5
    assert blocks < naive / 5
    assert blocks < V * H * 6 + 4 * 1024 * 8192 * 4  # ~ fp32 + bf16 dW, plus a few [chunk_t, chunk_v] fp32 blocks
