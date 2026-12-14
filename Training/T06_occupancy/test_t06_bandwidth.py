"""Lesson 06: correctness of the CUDA and Triton kernels, plus robust *relative* performance facts.
Perf assertions compare kernels measured back to back, so they survive a shared GPU; set T06_SKIP_PERF=1 to skip."""
import os
import sys

import pytest
import torch

sys.path.insert(0, os.path.dirname(__file__))

CUDA = torch.cuda.is_available()
NVCC = os.path.exists(os.environ.get("NVCC", "/usr/local/cuda-12.4/bin/nvcc"))
needs_gpu = pytest.mark.skipif(not CUDA, reason="needs a CUDA GPU")
needs_nvcc = pytest.mark.skipif(not (CUDA and NVCC), reason="needs a CUDA GPU and nvcc")
perf = pytest.mark.skipif(os.environ.get("T06_SKIP_PERF") == "1", reason="T06_SKIP_PERF=1")


@needs_gpu
def test_triton_copy_and_swiglu_are_correct():
    import bw_triton as B
    torch.manual_seed(0)
    x = torch.randn(1_000_003, device="cuda")                        # not a multiple of BLOCK: masks matter
    for kw in ({"block": 128}, {"block": 1024}, {"block": 1024, "persistent_progs": 13}):
        y = torch.zeros_like(x)
        assert torch.equal(B.copy(x, y, **kw), x), kw
    g = torch.randn(70_001, device="cuda", dtype=torch.bfloat16); u = torch.randn_like(g)
    ref = (torch.nn.functional.silu(g.float()) * u.float())
    torch.testing.assert_close(B.swiglu(g, u).float(), ref, rtol=1.6e-2, atol=1e-2)


@needs_nvcc
def test_cuda_kernels_pass_their_checks():
    import run_cuda
    rows = run_cuda.run("check")
    checks = {r[1]: r[2] for r in rows if r[0] == "CHECK"}
    assert len(checks) >= 11 and all(v == "OK" for v in checks.values()), checks


@needs_nvcc
@perf
def test_bytes_in_flight_spills_and_passes():
    import run_cuda
    rows = [r for r in run_cuda.run("bench") if r[0] == "BENCH"]
    one = {(r[2], round(float(r[4]), 3)): float(r[5]) for r in rows if r[1] == "oneshot"}
    # Little's law: at 8.3 % occupancy, 16 B in flight per thread beats 4 B by a wide margin (measured ~3x)
    assert one[("float4 x1", 0.083)] > 1.8 * one[("float x1", 0.083)]
    # ... and 4 B/thread needs much more occupancy to catch up
    assert one[("float x1", 0.5)] > 2.0 * one[("float x1", 0.083)]
    regs = {r[2]: float(r[5]) for r in rows if r[1] == "regs"}
    assert regs["launch_bounds_256_6"] > 3 * regs["free"]            # higher occupancy, but spills: much slower
    sm = {(r[2], r[3]): float(r[5]) for r in rows if r[1] == "softmax"}
    assert sm[("1pass_block_regs", "16384")] > 1.4 * sm[("3pass_warp", "16384")]   # count the DRAM passes


@needs_gpu
@perf
def test_triton_little_law_small_grid():
    import bw_triton as B
    x = torch.randn(1 << 24, device="cuda"); y = torch.empty_like(x)
    sms = torch.cuda.get_device_properties(0).multi_processor_count
    nbytes = 2 * x.numel() * 4
    few_thin = B.gbps(lambda: B.copy(x, y, 128, 4, persistent_progs=sms // 2), nbytes)    # 4 B per thread
    few_wide = B.gbps(lambda: B.copy(x, y, 1024, 4, persistent_progs=sms // 2), nbytes)   # 32 B per thread
    assert few_wide > 1.8 * few_thin
