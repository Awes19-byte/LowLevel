"""Read the machine code (SASS) to answer questions the source can't: did the compiler spill, vectorize, use the
tensor cores, or insert conversions?  Uses nvcc for CUDA (sm_89 / sm_90) and Triton's bundled ptxas + cuobjdump to
compile Triton kernels for GPUs we don't have (sm_90 Hopper, sm_100 Blackwell).
Run:  python sass_probe.py
"""
import os
import re
import shutil
import subprocess
import tempfile
from collections import Counter

import triton
import triton.language as tl
from triton.backends.compiler import GPUTarget

HERE = os.path.dirname(os.path.abspath(__file__))
NVCC = os.environ.get("NVCC", "/usr/local/cuda-12.4/bin/nvcc")
TRITON_BIN = os.path.join(os.path.dirname(triton.__file__), "backends", "nvidia", "bin")
CUOBJDUMP = os.path.join(TRITON_BIN, "cuobjdump")
OP_RE = re.compile(r"^\s+/\*[0-9a-f]{4}\*/\s+(?:@!?U?P[T\d]\s+)?([A-Z][A-Z0-9_.]*)", re.M)


def sass_by_function(cubin_path: str) -> dict:
    """{function name: [opcodes]} from cuobjdump -sass."""
    out = subprocess.run([CUOBJDUMP, "-sass", cubin_path], capture_output=True, text=True, check=True).stdout
    funcs, name = {}, None
    for line in out.splitlines():
        m = re.match(r"\s+Function : (\S+)", line)
        if m:
            name = m.group(1); funcs[name] = []
            continue
        if name:
            m = OP_RE.match(line)
            if m:
                funcs[name].append(m.group(1))
    return funcs


def cuda_snippets(arch: str = "sm_89", src: str = "snippets.cu", extra=()) -> tuple:
    """Compile a .cu file to a cubin; return ({function: [opcodes]}, ptxas -v text)."""
    with tempfile.TemporaryDirectory() as d:
        cubin = os.path.join(d, "k.cubin")
        r = subprocess.run([NVCC, "-cubin", f"-arch={arch}", "-O3", "-Xptxas", "-v", *extra,
                            os.path.join(HERE, src), "-o", cubin], capture_output=True, text=True, check=True)
        return sass_by_function(cubin), r.stderr


def ptxas_usage(ptxas_text: str) -> dict:
    """{function: (registers, spill store bytes, spill load bytes)} parsed from ptxas -v output."""
    usage, name = {}, None
    for line in ptxas_text.splitlines():
        m = re.search(r"Compiling entry function '(\S+)'", line)
        if m:
            name = m.group(1)
        m = re.search(r"(\d+) bytes stack frame, (\d+) bytes spill stores, (\d+) bytes spill loads", line)
        if m and name:
            usage[name] = [0, int(m.group(2)), int(m.group(3)), int(m.group(1))]
        m = re.search(r"Used (\d+) registers", line)
        if m and name in usage:
            usage[name][0] = int(m.group(1))
    return {k: tuple(v) for k, v in usage.items()}   # (registers, spill store B, spill load B, stack frame B)


# ---------------------------------------------------------------- Triton: tensor-core instructions and load width
@triton.jit
def _mm(a_ptr, b_ptr, c_ptr, K: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    rm, rn, rk = tl.arange(0, BM), tl.arange(0, BN), tl.arange(0, BK)
    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for k in range(0, K, BK):
        a = tl.load(a_ptr + rm[:, None] * K + (k + rk)[None, :])
        b = tl.load(b_ptr + (k + rk)[:, None] * BN + rn[None, :])
        acc = tl.dot(a, b, acc)
    tl.store(c_ptr + rm[:, None] * BN + rn[None, :], acc.to(tl.bfloat16))


def triton_mma(cap: int, dtype: str = "bf16", aligned: bool = True) -> dict:
    """Compile a 128x128 tile GEMM for compute capability `cap` (no GPU needed); report SASS facts."""
    sig = {"a_ptr": f"*{dtype}", "b_ptr": f"*{dtype}", "c_ptr": "*bf16",
           "K": "constexpr", "BM": "constexpr", "BN": "constexpr", "BK": "constexpr"}
    attrs = {(i,): [["tt.divisibility", 16]] for i in range(3)} if aligned else None   # "pointers are 16-B aligned"
    src = triton.compiler.ASTSource(fn=_mm, signature=sig, attrs=attrs,
                                    constexprs={"K": 512, "BM": 128, "BN": 128, "BK": 64 if dtype == "bf16" else 128})
    k = triton.compile(src, target=GPUTarget("cuda", cap, 32), options={"num_warps": 4, "num_stages": 3})
    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, "k.cubin")
        with open(path, "wb") as f:
            f.write(k.asm["cubin"])
        ops = next(iter(sass_by_function(path).values()))
        res = subprocess.run([CUOBJDUMP, "-res-usage", path], capture_output=True, text=True).stdout
    regs = int(re.search(r"REG:(\d+)", res).group(1))
    return {"mma": sorted({o for o in ops if "MMA" in o}), "regs": regs,
            "global_mem": Counter(o for o in ops if o.startswith(("LDG", "STG", "LDGSTS", "UTMALDG")))}


def nvcc_available() -> bool:
    return os.path.exists(NVCC) or shutil.which("nvcc") is not None


if __name__ == "__main__":
    f89, _ = cuda_snippets("sm_89")
    for name in ["k_expf", "k_exp2f_folded", "k_fast_expf", "k_div", "k_fdividef", "k_rcp_reuse", "k_bf16x2",
                 "k_bf16_scalar", "k_load32", "k_load128", "k_double_literal", "k_float_literal", "k_warp_sum",
                 "k_dynamic_index"]:
        ops = [o for o in f89[name] if o not in ("NOP", "BRA")]      # drop alignment padding and the final self-loop
        key = sorted({o for o in ops if o.split(".")[0] in ("MUFU", "HFMA2", "LDG", "STG", "LDL", "STL", "DMUL",
                                                             "F2F", "SHFL", "FFMA", "FMUL", "CALL", "LDS", "STS")})
        print(f"{name:18s} {len(ops):3d} SASS instr  {' '.join(key)}")
    _, ptxas = cuda_snippets("sm_89", "kernels.cu", extra=("-lineinfo",))
    _, ptxas_snip = cuda_snippets("sm_89")
    for fn, (regs, st, ld, stack) in {**ptxas_usage(ptxas), **ptxas_usage(ptxas_snip)}.items():
        if "heavy" in fn or "dynamic" in fn:
            print(f"{fn:28s} {regs:3d} registers, {st} B spill stores, {ld} B spill loads, {stack} B stack frame")
    for cap in (89, 90, 100):
        for dt in ("bf16", "fp8e4nv"):
            r = triton_mma(cap, dt)
            print(f"sm_{cap} {dt:8s} MMA={r['mma']} regs={r['regs']}")
    for aligned in (False, True):
        print("16-B aligned" if aligned else "alignment unknown", dict(triton_mma(89, "bf16", aligned)["global_mem"]))
