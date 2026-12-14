"""GPU smoke tests for bench_optim.py (tiny sizes), plus a numerical check that the three AdamW
implementations compute the same update. Skipped without CUDA.

Run from the project root:
    /home/o-mahfoudhi/anaconda3/envs/Experiment/bin/python -m pytest Training/T25_optim -q
"""
import os
import sys

import pytest
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA GPU")


def test_bench_functions_run():
    from bench_optim import bench_adamw, bench_ns
    for impl in ("forloop", "foreach", "fused"):
        assert bench_adamw(8, 4096, impl, iters=3) > 0
    assert bench_ns(4, 64, 128, batched=True, iters=2) > 0
    assert bench_ns(4, 64, 128, batched=False, iters=2) > 0


def test_adamw_impls_agree():
    torch.manual_seed(0)
    base = [torch.randn(1000, device="cuda") for _ in range(5)]
    grads = [torch.randn(1000, device="cuda") for _ in range(5)]
    out = {}
    for impl, kw in {"forloop": dict(foreach=False, fused=False), "foreach": dict(foreach=True),
                     "fused": dict(fused=True)}.items():
        ps = [torch.nn.Parameter(b.clone()) for b in base]
        opt = torch.optim.AdamW(ps, lr=1e-2, weight_decay=0.1, **kw)
        for _ in range(3):
            for p, g in zip(ps, grads):
                p.grad = g.clone()
            opt.step()
        out[impl] = torch.cat([p.detach() for p in ps])
    torch.testing.assert_close(out["foreach"], out["forloop"], rtol=1e-6, atol=1e-6)
    torch.testing.assert_close(out["fused"], out["forloop"], rtol=1e-5, atol=1e-6)
