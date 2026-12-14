"""Lesson 06: launch overhead. 80 tiny eager kernels vs one CUDA graph vs one fused Triton kernel.
Only invariants are asserted (the host is shared, so CPU-bound times swing); set T06_SKIP_PERF=1 to skip timing."""
import os
import sys

import pytest
import torch

sys.path.insert(0, os.path.dirname(__file__))

needs_gpu = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA GPU")
perf = pytest.mark.skipif(os.environ.get("T06_SKIP_PERF") == "1", reason="T06_SKIP_PERF=1")


@needs_gpu
def test_fused_kernel_matches_eager_chain():
    import launch_overhead as L
    torch.manual_seed(0)
    x = torch.randn(5000, device="cuda")                 # not a multiple of BLOCK
    ref = L.eager(x.clone())
    torch.testing.assert_close(L.fused(x.clone()), ref, rtol=1e-5, atol=1e-6)


@needs_gpu
@perf
def test_graph_and_fusion_remove_launch_cost():
    import launch_overhead as L
    r = L.measure()
    assert r["graph_80_kernels"] < 0.8 * r["eager_80_kernels"]          # CPU launch cost paid once, not 80 times
    assert 10 * r["fused_1_kernel_in_graph"] < r["graph_80_kernels"]   # 79 kernel boundaries removed
