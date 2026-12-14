"""Lesson 11 - a small PyTorch target for Nsight Compute, plus a speed-of-light estimate from timing alone.

Four workloads, each wrapped in its own NVTX range so ncu can pick exactly one kernel:
  t11_gemm       4096^3 bf16 matmul                 -> should be compute-bound
  t11_add        x + y on 3 x 64 MiB bf16 tensors   -> should be bandwidth-bound
  t11_transpose  x.t().contiguous(), 8192^2 bf16    -> bandwidth-bound, but how close to the copy ceiling?
  t11_tiny       x + 1 on 4,096 elements            -> latency/launch-bound (grid far smaller than one wave)

Without counters (the default on this laptop) the script still does step 1 of the method:
predict each kernel's floor time  t_floor = max(FLOPs / P, bytes / BW)  from measured ceilings,
time it with CUDA events, and print  SOL = t_floor / t_measured  (1.0 = at the speed of light).

Run:      python target.py                  # time all four, print the table
          python target.py --profile gemm   # run one workload a few times inside NVTX ranges (for ncu)
          python target.py --check          # can this user read GPU performance counters?
"""
from __future__ import annotations

import argparse
import os
import statistics
import sys

# --- pure-Python part (no GPU needed; used by the lesson's worked examples and by the tests) -----------------

B200 = {"bf16": 2.25e15, "bw": 8e12}  # spec: dense BF16 FLOP/s, HBM3e bytes/s (STYLE 7.2)


def floor_time(flops: float, nbytes: float, peak: float, bw: float) -> tuple[float, str]:
    """Speed-of-light time of a kernel: the slower of 'all FLOPs at peak' and 'all bytes at full bandwidth'."""
    t_c, t_m = flops / peak, nbytes / bw
    return (t_c, "compute") if t_c >= t_m else (t_m, "memory")


def sol_fraction(t_measured: float, t_floor: float) -> float:
    """Fraction of the speed of light reached: 1.0 means the kernel runs at its floor time."""
    return t_floor / t_measured


def gemm_cost(m: int, n: int, k: int, elt: int = 2) -> tuple[float, float]:
    """FLOPs and minimum HBM bytes of C[m,n] = A[m,k] @ B[k,n] (each operand touched once)."""
    return 2.0 * m * n * k, float(elt) * (m * k + k * n + m * n)


def counters_allowed(params_text: str | None = None, euid: int | None = None) -> bool | None:
    """True/False if we can tell whether non-root users may read GPU performance counters, None if unknown.

    The NVIDIA driver exposes the module option NVreg_RestrictProfilingToAdminUsers as the line
    'RmProfilingAdminOnly: <0|1>' in /proc/driver/nvidia/params. With 1, ncu fails with ERR_NVGPUCTRPERM
    unless it runs as root (or the option is set to 0 by an administrator and the module reloaded)."""
    if params_text is None:
        try:
            with open("/proc/driver/nvidia/params") as f:
                params_text = f.read()
        except OSError:
            return None
    euid = os.geteuid() if euid is None else euid
    for line in params_text.splitlines():
        if line.strip().startswith("RmProfilingAdminOnly:"):
            restricted = line.split(":", 1)[1].strip() == "1"
            return (not restricted) or euid == 0
    return None


# --- GPU part ---------------------------------------------------------------------------------------------------

def _bench(fn, reps: int) -> float:
    """Median GPU time of fn() in seconds, CUDA events around each call."""
    import torch
    for _ in range(3):
        fn()
    starts = [torch.cuda.Event(enable_timing=True) for _ in range(reps)]
    ends = [torch.cuda.Event(enable_timing=True) for _ in range(reps)]
    for s, e in zip(starts, ends):
        s.record(); fn(); e.record()
    torch.cuda.synchronize()
    return statistics.median(s.elapsed_time(e) for s, e in zip(starts, ends)) * 1e-3


def workloads(quick: bool = False) -> dict:
    """name -> (callable, FLOPs, bytes). Shapes shrink with quick=True (tests)."""
    import torch
    dev, bf = "cuda", torch.bfloat16
    g = torch.Generator(device=dev).manual_seed(0)
    n_mm = 2048 if quick else 4096
    n_el = (1 << 24) if quick else (1 << 25)          # 32 or 64 MiB per bf16 tensor: 3 tensors > the 48 MB L2
    n_tr = 4096 if quick else 8192
    a = torch.randn(n_mm, n_mm, device=dev, dtype=bf, generator=g)
    b = torch.randn(n_mm, n_mm, device=dev, dtype=bf, generator=g)
    x = torch.randn(n_el, device=dev, dtype=bf, generator=g)
    y = torch.randn(n_el, device=dev, dtype=bf, generator=g)
    t = torch.randn(n_tr, n_tr, device=dev, dtype=bf, generator=g)
    s = torch.randn(4096, device=dev, dtype=bf, generator=g)
    f_mm, b_mm = gemm_cost(n_mm, n_mm, n_mm)
    return {
        "gemm": (lambda: a @ b, f_mm, b_mm),
        "add": (lambda: x + y, float(n_el), 3.0 * 2 * n_el),
        "transpose": (lambda: t.t().contiguous(), 0.0, 2.0 * 2 * n_tr * n_tr),
        "tiny": (lambda: s + 1, 4096.0, 2.0 * 2 * 4096),
    }


def ceilings(quick: bool = False) -> tuple[float, float]:
    """Measured ceilings on this GPU (the honest 'speed of light'): the best bf16 matmul FLOP/s over a small
    shape sweep (MAMF-style) and the bytes/s of a big device-to-device copy (read + write)."""
    import torch
    peak = 0.0
    for n in ((2048, 4096) if quick else (4096, 6144, 8192)):
        a = torch.randn(n, n, device="cuda", dtype=torch.bfloat16)
        b = torch.randn(n, n, device="cuda", dtype=torch.bfloat16)
        peak = max(peak, 2.0 * n ** 3 / _bench(lambda: a @ b, 5 if quick else 10))
        del a, b
    src = torch.empty(1 << (25 if quick else 27), device="cuda", dtype=torch.bfloat16)   # 64 or 256 MiB
    dst = torch.empty_like(src)
    bw = 2.0 * src.numel() * 2 / _bench(lambda: dst.copy_(src), 10 if quick else 30)
    return peak, bw


def table(quick: bool = False) -> list[dict]:
    peak, bw = ceilings(quick)
    rows = []
    for name, (fn, flops, nbytes) in workloads(quick).items():
        t = _bench(fn, 10 if name == "gemm" else 50)
        t_floor, bound = floor_time(flops, nbytes, peak, bw)
        rows.append(dict(name=name, t=t, flops=flops, bytes=nbytes, t_floor=t_floor, bound=bound,
                         sol=sol_fraction(t, t_floor), tflops=flops / t / 1e12, gbs=nbytes / t / 1e9,
                         peak=peak, bw=bw))
    return rows


def profile(name: str, quick: bool = False, reps: int = 3) -> None:
    """Run one workload a few times, each call inside the NVTX range 't11_<name>' (match it with --nvtx-include)."""
    import torch
    fn = workloads(quick)[name][0]
    fn(); torch.cuda.synchronize()                       # warm-up outside the range (cuBLAS heuristics, allocator)
    for _ in range(reps):
        with torch.cuda.nvtx.range(f"t11_{name}"):
            fn()
    torch.cuda.synchronize()


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--profile", choices=["gemm", "add", "transpose", "tiny"])
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--quick", action="store_true", help="smaller shapes (tests)")
    args = ap.parse_args(argv)
    if args.check:
        ok = counters_allowed()
        msg = {True: "yes: ncu can read performance counters",
               False: "NO: RmProfilingAdminOnly=1, ncu will stop with ERR_NVGPUCTRPERM (run as root, or ask an admin "
                      "to set NVreg_RestrictProfilingToAdminUsers=0 and reload the driver)",
               None: "unknown (no /proc/driver/nvidia/params)"}[ok]
        print("counters readable:", msg)
        return 0
    import torch
    if not torch.cuda.is_available():
        print("no CUDA device"); return 1
    if args.profile:
        profile(args.profile, args.quick)
        print("profiled range t11_" + args.profile); return 0
    rows = table(args.quick)
    print(f"{torch.cuda.get_device_name()} | measured ceilings: {rows[0]['peak']/1e12:.1f} TFLOP/s bf16, "
          f"{rows[0]['bw']/1e9:.0f} GB/s copy")
    print(f"{'kernel':10s} {'measured':>10s} {'floor':>10s} {'bound by':>9s} {'SOL':>6s} {'TFLOP/s':>8s} {'GB/s':>7s}")
    for r in rows:
        print(f"{r['name']:10s} {r['t']*1e6:8.1f}us {r['t_floor']*1e6:8.2f}us {r['bound']:>9s} "
              f"{r['sol']*100:5.1f}% {r['tflops']:8.2f} {r['gbs']:7.0f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
