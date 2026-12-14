"""Benchmark the autotuned Triton GEMM against torch.matmul (cuBLAS) on training-shaped GEMMs.

Shapes are Kolibri-1 GEMMs (d_model 2,560, experts 512 wide, ~6,144 tokens per expert with EP8) plus a square
reference. Timing: triton.testing.do_bench (median, L2 flushed before each run), random bf16 inputs.
Run: python bench.py      (first call per shape autotunes 5 configs; ~1 minute in total on an RTX 4080 Laptop)
"""
import torch
import triton

from cublas_pick import kernel_name
from triton_matmul import best_config, matmul

SHAPES = [  # (label, M, N, K)
    ("square 4096^3", 4096, 4096, 4096),
    ("Q projection, one 16k sequence", 16384, 6144, 2560),
    ("expert gate+up (6,144 tokens)", 6144, 1024, 2560),
    ("expert down-proj, K = 512", 6144, 2560, 512),
    ("thin expert (768 tokens), K = 512", 768, 2560, 512),
    ("expert weight-grad, K = tokens", 512, 2560, 6144),
]


def tflops(ms, M, N, K):
    return 2 * M * N * K / (ms * 1e-3) / 1e12


def main():
    torch.manual_seed(0)
    print(f"{torch.cuda.get_device_name(0)} | torch {torch.__version__} | triton {triton.__version__}")
    print(f"{'shape':36s} {'M x N x K':>20s} {'cuBLAS':>14s} {'Triton':>14s} {'Triton/cuBLAS':>13s}  Triton config")
    for label, M, N, K in SHAPES:
        a = torch.randn(M, K, device="cuda", dtype=torch.bfloat16)
        b = torch.randn(K, N, device="cuda", dtype=torch.bfloat16)
        ref = a.float() @ b.float()
        out = matmul(a, b)                                   # autotunes on first call for this (M, N, K)
        torch.testing.assert_close(out.float(), ref, rtol=1e-2, atol=1e-2)
        cfg = best_config()
        t_cublas = triton.testing.do_bench(lambda: a @ b, warmup=50, rep=200, return_mode="median")
        t_triton = triton.testing.do_bench(lambda: matmul(a, b), warmup=50, rep=200, return_mode="median")
        kw = cfg.kwargs
        cfg_s = f"{kw['BLOCK_M']}x{kw['BLOCK_N']}x{kw['BLOCK_K']} s{cfg.num_stages} w{cfg.num_warps}"
        print(f"{label:36s} {f'{M}x{N}x{K}':>20s} {tflops(t_cublas, M, N, K):8.1f} TF/s {tflops(t_triton, M, N, K):8.1f} TF/s"
              f" {t_cublas / t_triton:12.2f}x  {cfg_s}")
        print(f"{'':36s} cuBLAS: {kernel_name(a, b)[:150]}")
        del a, b, ref, out
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
