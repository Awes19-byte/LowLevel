"""AOTAutograd partitioners: what is saved for backward and what is recomputed (CPU)."""
import os
import sys

import torch
from functorch.compile import default_partition, min_cut_rematerialization_partition

sys.path.insert(0, os.path.dirname(__file__))
import t13_partition as tp  # noqa: E402


def test_min_cut_recomputes_pointwise_and_saves_less():
    d = tp.saved_for_backward(default_partition)
    m = tp.saved_for_backward(min_cut_rematerialization_partition)
    d_names = {n for n, _, v in d["saved"] if not v}
    m_names = {n for n, _, v in m["saved"] if not v}
    assert {"mm", "mm_1", "silu", "mul"} <= d_names              # eager-like: every intermediate
    assert "silu" not in m_names and {"mm", "mm_1"} <= m_names    # matmul outputs kept, silu dropped
    assert "aten.silu.default" in m["bw_ops"]                     # ... and recomputed in the backward graph
    assert "aten.silu.default" not in d["bw_ops"]
    assert tp.activation_elements(m) < tp.activation_elements(d)
    assert tp.activation_elements(d) == 4 * 64 * 128              # g, u, silu(g), h for T=64, f=128


def test_partitioners_give_identical_gradients():
    from functorch.compile import aot_function, make_boxed_func
    nop = lambda gm, _: make_boxed_func(gm.forward)  # noqa: E731
    g = torch.Generator().manual_seed(0)
    base = [torch.randn(32, 64, generator=g), torch.randn(64, 48, generator=g),
            torch.randn(64, 48, generator=g), torch.randn(48, 64, generator=g)]
    grads = []
    for part in (None, default_partition, min_cut_rematerialization_partition):
        args = [a.clone().requires_grad_() for a in base]
        f = tp.swiglu_mlp if part is None else aot_function(tp.swiglu_mlp, nop, nop, partition_fn=part)
        f(*args).pow(2).sum().backward()
        grads.append([a.grad for a in args])
    for other in grads[1:]:
        for a, b in zip(grads[0], other):
            torch.testing.assert_close(a, b)
