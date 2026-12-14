"""GPU tests: what cuBLAS picks, what changes the pick, and pinning a cuBLASLt algorithm."""
import os
import shutil
import subprocess
from pathlib import Path

import pytest
import torch

from cublas_pick import bf16, kernel_name, lt_log, parse_algo

cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA GPU")
NVCC = "/usr/local/cuda-12.4/bin/nvcc"
HERE = Path(__file__).resolve().parent


@cuda
def test_shape_changes_kernel():
    big = kernel_name(bf16(1024, 1024), bf16(1024, 1024))
    vec = kernel_name(bf16(1, 1024), bf16(1024, 1024))
    assert big and vec and big != vec                       # GEMM kernel vs GEMV kernel


@cuda
def test_misaligned_pointer_changes_kernel():
    aligned = kernel_name(bf16(512, 256), bf16(256, 512))
    offset = kernel_name(bf16(512, 256, offset=1), bf16(256, 512))   # A starts 2 bytes past alignment
    assert aligned != offset


@cuda
def test_cublaslt_log_reports_the_algorithm():
    lines = lt_log(512, 512, 512)
    assert lines, "CUBLASLT_LOG_LEVEL=2 produced no cublasLtMatmul trace"
    algo = parse_algo(lines[-1])
    assert "algoId" in algo and "tile" in algo


@cuda
@pytest.mark.skipif(not os.path.exists(NVCC), reason="nvcc 12.4 not installed")
def test_lt_heuristics_pins_an_algorithm(tmp_path):
    exe = tmp_path / "lt_heuristics"
    subprocess.run([NVCC, "-O2", "-arch=sm_89", str(HERE / "lt_heuristics.cu"), "-lcublasLt", "-o", str(exe)],
                   check=True, capture_output=True, timeout=180)
    out = subprocess.run([str(exe), "256", "256", "512", "4", "4"], cwd=tmp_path, check=True,
                         capture_output=True, text=True, timeout=60).stdout
    assert "rank 0:" in out and "re-loaded and validated" in out
    assert (tmp_path / "pinned_algo.bin").stat().st_size == 64       # cublasLtMatmulAlgo_t = uint64_t data[8]
