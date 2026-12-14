"""Regional vs whole-model compile: graph structure (CPU, counting backend) and numerics/timing (GPU, Inductor)."""
import os
import sys

import pytest
import torch

sys.path.insert(0, os.path.dirname(__file__))
import t13_regional as rg  # noqa: E402

gpu = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA GPU for Inductor/Triton")


def test_regional_traces_one_block_whole_model_traces_all():
    g_full, ops_full = rg.count_graphs(regional=False, layers=8)
    g_reg, ops_reg = rg.count_graphs(regional=True, layers=8)
    assert g_full == 1 and g_reg == 1                # 8 blocks, one compiled graph reused 8 times
    assert ops_full >= 8 * ops_reg                   # the whole-model graph holds every block (+ embedding, head)


def test_requires_grad_mismatch_costs_one_recompile():
    # block 0 sees an input without grad, blocks 1..7 see one with grad -> a guard fails once
    assert rg.count_graphs(regional=True, layers=8, block_input_requires_grad=False)[0] == 2


@gpu
def test_compiled_matches_eager_forward_and_backward():
    tok = torch.randint(0, 512, (2, 64), device="cuda")
    results = []
    for mode in ("eager", "whole", "regional"):
        torch._dynamo.reset()
        m = rg.build(layers=2, device="cuda")
        if mode == "whole":
            m = torch.compile(m, fullgraph=True)
        elif mode == "regional":
            rg.compile_regional(m)
        loss = m(tok).float().pow(2).mean()
        loss.backward()
        results.append((loss.detach(), [p.grad.clone() for p in m.parameters()]))
    for loss, grads in results[1:]:
        torch.testing.assert_close(loss, results[0][0], rtol=1e-4, atol=1e-5)
        for a, b in zip(grads, results[0][1]):
            torch.testing.assert_close(a, b, rtol=1e-3, atol=1e-4)


@gpu
def test_regional_cold_compile_is_faster():
    # invariant only (the shared host is loaded): 8 blocks compiled once must beat 8 blocks compiled as one graph
    rg.cold_compile_seconds(True, layers=1)          # warm up imports and the Triton driver
    t_full = rg.cold_compile_seconds(False, layers=8)
    t_reg = rg.cold_compile_seconds(True, layers=8)
    assert t_reg < t_full, (t_reg, t_full)
