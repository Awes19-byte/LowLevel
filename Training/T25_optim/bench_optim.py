"""Optimizer-step micro-benchmarks on the local GPU (CUDA events, median of N).

1. AdamW: for-loop vs foreach (multi_tensor_apply, horizontal fusion) vs fused (one kernel that reads
   p, g, m, v once and writes p, m, v once = 28 bytes/param in fp32), for many small tensors and for a
   few big ones. Prints the effective bytes/param implied by the measured time and the HBM bandwidth.
2. Newton-Schulz for many expert-shaped matrices: a Python loop (one set of GEMM launches per matrix)
   vs one batched call on a [B, m, n] tensor, for Kolibri's [512, 2560] and for a 4x smaller [128, 640]
   where per-launch overhead dominates.

Numbers are for whatever GPU you run on (the lesson quotes an RTX 4080 Laptop, Ada sm_89, 432 GB/s).
GPU memory stays below ~1.5 GB.   Run:  python bench_optim.py
"""
import torch

from muon import ns5, ns_flops


def _median_ms(fn, iters=50, warmup=10):
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    ts = []
    for _ in range(iters):
        a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        a.record()
        fn()
        b.record()
        torch.cuda.synchronize()
        ts.append(a.elapsed_time(b))
    return sorted(ts)[len(ts) // 2]


def bench_adamw(n_tensors, numel, impl, iters=50):
    """Median ms of one AdamW step over n_tensors fp32 tensors of numel elements each."""
    params = [torch.nn.Parameter(torch.randn(numel, device="cuda")) for _ in range(n_tensors)]
    for p in params:
        p.grad = torch.randn_like(p)
    kw = {"forloop": dict(foreach=False, fused=False), "foreach": dict(foreach=True),
          "fused": dict(fused=True)}[impl]
    opt = torch.optim.AdamW(params, lr=1e-4, weight_decay=0.1, **kw)
    ms = _median_ms(opt.step, iters=iters)
    del opt, params
    torch.cuda.empty_cache()
    return ms


def bench_ns(n_mats=96, m=512, n=2560, batched=True, iters=10):
    """Median ms of NS5 (bf16) on n_mats matrices of shape [m, n]."""
    X = torch.randn(n_mats, m, n, device="cuda", dtype=torch.bfloat16)
    if batched:
        fn = lambda: ns5(X)                                   # noqa: E731
    else:
        fn = lambda: [ns5(X[i]) for i in range(n_mats)]       # noqa: E731
    ms = _median_ms(fn, iters=iters, warmup=3)
    del X
    torch.cuda.empty_cache()
    return ms


if __name__ == "__main__":
    assert torch.cuda.is_available(), "needs a CUDA GPU"
    print(torch.cuda.get_device_name())
    bw = 432e9 if "4080" in torch.cuda.get_device_name() else None
    for label, n_t, numel in (("300 small tensors x 16k", 300, 16384), ("4 big tensors x 16.8M", 4, 1 << 24)):
        P = n_t * numel
        for impl in ("forloop", "foreach", "fused"):
            ms = bench_adamw(n_t, numel, impl)
            eff = f"  ~{ms * 1e-3 * bw / P:.0f} B/param at 432 GB/s" if bw else ""
            print(f"AdamW {label:24s} {impl:8s} {ms:7.3f} ms{eff}")
    for n_mats, m, n in ((96, 512, 2560), (450, 128, 640)):
        for batched in (False, True):
            ms = bench_ns(n_mats, m, n, batched=batched)
            tf = n_mats * ns_flops(m, n) / (ms * 1e-3) / 1e12
            print(f"NS5 bf16, {n_mats} x [{m}, {n}], {'batched' if batched else 'looped '}: "
                  f"{ms:7.2f} ms  ({tf:.1f} TFLOP/s)")
