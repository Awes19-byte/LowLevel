"""Row softmax (two designs) and the compiler-visible SwiGLU triton_op."""
import os
import sys

import pytest
import torch

sys.path.insert(0, os.path.dirname(__file__))
from t10_softmax import MAX_ROWBLOCK, softmax, softmax_online, softmax_rowblock  # noqa: E402
from t10_swiglu import _swiglu_fwd, swiglu, swiglu_ref  # noqa: E402

CUDA = torch.cuda.is_available()
gpu = pytest.mark.skipif(not CUDA, reason="needs a CUDA GPU (Triton kernels)")


def rnd(*shape, dtype=torch.bfloat16, scale=1.0, seed=0):
    g = torch.Generator(device="cpu").manual_seed(seed)
    return (torch.randn(*shape, generator=g) * scale).to("cuda", dtype)


@gpu
@pytest.mark.parametrize("m,n", [(7, 1), (5, 1000), (9, 4097), (3, 40000)])
def test_softmax_matches_fp64(m, n):
    x = rnd(m, n, scale=4.0)
    ref = torch.softmax(x.double(), -1)
    fns = [softmax_online, softmax] + ([softmax_rowblock] if n <= MAX_ROWBLOCK else [])
    for f in fns:
        y = f(x)
        torch.testing.assert_close(y.double(), ref, rtol=1.6e-2, atol=1e-5)
        torch.testing.assert_close(y.double().sum(-1), torch.ones(m, dtype=torch.float64, device=y.device), rtol=0, atol=2e-2)


@gpu
@pytest.mark.parametrize("variant", ["rowblock", "online_multi_chunk"])
def test_softmax_special_values_follow_torch(variant):
    f = softmax_rowblock if variant == "rowblock" else (lambda t: softmax_online(t, block=128))
    x = rnd(4, 300, dtype=torch.float32)
    x[0, :] = -float("inf")            # fully masked row: torch gives NaN (0/0)
    x[1, 7] = float("nan")             # one NaN: the whole row becomes NaN
    x[2, :150] = -float("inf")         # partially masked row: finite, masked entries are exactly 0
    y, ref = f(x), torch.softmax(x, -1)
    assert torch.equal(torch.isnan(y), torch.isnan(ref))
    torch.testing.assert_close(y[2:], ref[2:])
    assert torch.count_nonzero(y[2, :150]) == 0


@gpu
def test_softmax_dispatch_uses_online_for_vocab_rows():
    x = rnd(2, MAX_ROWBLOCK + 1)
    torch.testing.assert_close(softmax(x), softmax_online(x))


@gpu
@pytest.mark.parametrize("shape", [(1000, 77), (3, 5), (2, 4096)])   # 77000 elements: ragged last block
def test_swiglu_forward_backward_match_fp64(shape):
    g, u, dh = rnd(*shape, seed=1), rnd(*shape, seed=2), rnd(*shape, seed=3)
    g.requires_grad_(); u.requires_grad_()
    h = swiglu(g, u)
    h.backward(dh)
    g64, u64 = (t.detach().double().requires_grad_() for t in (g, u))
    h64 = swiglu_ref(g64, u64)
    h64.backward(dh.double())
    for a, e in [(h, h64), (g.grad, g64.grad), (u.grad, u64.grad)]:
        torch.testing.assert_close(a.double(), e.detach(), rtol=1.6e-2, atol=1.6e-2 * e.abs().max().item())
    assert _swiglu_fwd.best_config in _swiglu_fwd.configs   # the autotuner picked one of our configs


@gpu
def test_swiglu_opcheck_and_empty():
    g, u = rnd(64, 33), rnd(64, 33, seed=1)
    torch.library.opcheck(torch.ops.t10.swiglu.default, (g.requires_grad_(), u.requires_grad_()))
    e = torch.empty(0, 8, device="cuda", dtype=torch.bfloat16)
    assert swiglu(e, e).shape == (0, 8)


@gpu
def test_swiglu_visible_to_compile_fullgraph():
    torch._dynamo.reset()
    g, u, dh = rnd(128, 512), rnd(128, 512, seed=1), rnd(128, 512, seed=2)

    def mlp_act(a, b):
        return swiglu(a, b) * 0.5

    res = []
    for f in (mlp_act, torch.compile(mlp_act, fullgraph=True)):
        a, b = g.clone().requires_grad_(), u.clone().requires_grad_()
        out = f(a, b)
        out.backward(dh)
        res.append([out, a.grad, b.grad])
    for e, k in zip(*res):
        torch.testing.assert_close(k, e)
