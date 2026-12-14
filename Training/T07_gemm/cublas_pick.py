"""Which kernel does cuBLAS pick, and what changes the pick? (Lesson 07, C21)

1. kernel_name(): run one torch.matmul under the profiler and return the CUDA kernel name. The name encodes the
   heuristic's choice (tile shape, MMA instruction, stages, layout, alignment).
2. lt_log(): run a GEMM in a subprocess with CUBLASLT_LOG_LEVEL=2 and torch's cuBLASLt backend, and return the
   cublasLtMatmul trace lines; parse_algo() extracts algoId / tile / stages / numSplitsK / reductionScheme.
Run `python cublas_pick.py` for a tour of the effects measured in the lesson.
"""
import os
import re
import subprocess
import sys

import torch
from torch.profiler import ProfilerActivity, profile


def kernel_name(a, b):
    for _ in range(3):
        a @ b
    torch.cuda.synchronize()
    with profile(activities=[ProfilerActivity.CUDA]) as p:
        a @ b
        torch.cuda.synchronize()
    names = [e.name for e in p.events() if e.device_type.name == "CUDA"]
    return " + ".join(n if len(n) < 90 else n[:87] + "..." for n in names)   # split-K adds a Memset first


def bf16(*shape, offset=0):
    """Random bf16 matrix; offset > 0 returns a view whose data pointer is `offset` elements past an allocation."""
    n = 1
    for s in shape:
        n *= s
    base = torch.randn(n + offset, device="cuda", dtype=torch.bfloat16)
    return base[offset:].view(*shape)


_SNIPPET = """
import torch
torch.backends.cuda.preferred_blas_library("cublaslt")
torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = {reduced}
base = torch.randn({M}*{K} + {offset}, device="cuda", dtype=torch.bfloat16)
a = base[{offset}:].view({M}, {K})
b = torch.randn({K}, {N}, device="cuda", dtype=torch.bfloat16)
c = a @ b
torch.cuda.synchronize()
"""


def lt_log(M, N, K, offset=0, reduced=True):
    env = dict(os.environ, CUBLASLT_LOG_LEVEL="2")
    code = _SNIPPET.format(M=M, N=N, K=K, offset=offset, reduced=reduced)
    out = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True, timeout=120)
    return [l for l in (out.stdout + out.stderr).splitlines() if "[cublasLtMatmul]" in l]


def parse_algo(line):
    m = re.search(r"algo=\[([^\]]*)\]", line)
    fields = dict(kv.split("=", 1) for kv in m.group(1).split()) if m else {}
    ws = re.search(r"workSpaceSizeInBytes=(\d+)", line)
    if ws:
        fields["workspace"] = int(ws.group(1))
    return fields


if __name__ == "__main__":
    torch.manual_seed(0)
    print("== one library, one GPU, different shapes -> different kernels")
    for M, N, K in [(4096, 4096, 4096), (6144, 2560, 512), (64, 2560, 512), (1, 4096, 4096)]:
        print(f"  {M:>5} x {N:>5} x {K:>5}: {kernel_name(bf16(M, K), bf16(K, N))[:90]}")
    print("== same GEMM, A starts 2 bytes past a 256-byte boundary")
    print("  aligned :", kernel_name(bf16(6144, 512), bf16(512, 2560))[:90])
    print("  offset 1:", kernel_name(bf16(6144, 512, offset=1), bf16(512, 2560))[:90])
    print("== cuBLASLt heuristic picks (CUBLASLT_LOG_LEVEL=2)")
    for label, kw in [("6144x2560x512 aligned", dict(M=6144, N=2560, K=512)),
                      ("6144x2560x512 offset 1", dict(M=6144, N=2560, K=512, offset=1)),
                      ("256x256x65536 split-K, bf16 reduction allowed", dict(M=256, N=256, K=65536)),
                      ("256x256x65536 split-K, fp32 reduction forced", dict(M=256, N=256, K=65536, reduced=False))]:
        lines = lt_log(**kw)
        print(f"  {label:48s}", parse_algo(lines[-1]) if lines else "(no cuBLASLt call logged)")
