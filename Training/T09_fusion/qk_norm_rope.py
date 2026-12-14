"""QK-norm + RoPE on Kolibri-shaped q and k: eager (HF-style ops) vs torch.compile (one fused kernel). Lesson 09, M6.

Kolibri-1: 48 query heads, 4 KV heads, head dim 128, per-head RMSNorm on q and k *before* RoPE (theta 1e4,
sliding-window layers only). The attention width (6,144 + 512 for k) is 2.6x d_model, so this "small" op touches
more bytes than the residual stream does.

Run:  python Training/T09_fusion/qk_norm_rope.py      (CUDA GPU; ~0.6 GB)
"""
from __future__ import annotations

import torch

EPS = 1e-6


def rms_norm_hf(x, w):
    """Exactly how HF modeling code writes RMSNorm: fp32 upcast, pow, mean, rsqrt, cast back, scale."""
    dt = x.dtype
    x = x.to(torch.float32)
    x = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + EPS)
    return w * x.to(dt)


def rotate_half(x):
    x1, x2 = x[..., : x.shape[-1] // 2], x[..., x.shape[-1] // 2:]
    return torch.cat((-x2, x1), dim=-1)


def qk_norm_rope(q, k, wq, wk, cos, sin):
    """q: [T, 48, 128], k: [T, 4, 128] bf16; cos/sin: [T, 1, 128]."""
    q, k = rms_norm_hf(q, wq), rms_norm_hf(k, wk)
    return q * cos + rotate_half(q) * sin, k * cos + rotate_half(k) * sin


def rope_tables(T, dh=128, theta=1e4, device="cuda", dtype=torch.bfloat16):
    inv = 1.0 / theta ** (torch.arange(0, dh, 2, device=device, dtype=torch.float32) / dh)
    ang = torch.outer(torch.arange(T, device=device, dtype=torch.float32), inv)
    emb = torch.cat((ang, ang), dim=-1)[:, None, :]
    return emb.cos().to(dtype), emb.sin().to(dtype)


def bench(fn, *args, iters=20):
    for _ in range(3):
        fn(*args)
    torch.cuda.synchronize()
    ts = []
    for _ in range(iters):
        a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        a.record(); fn(*args); b.record()
        torch.cuda.synchronize()
        ts.append(a.elapsed_time(b))
    return sorted(ts)[iters // 2]


def main(T=8192):
    torch.manual_seed(0)
    dev, dt = "cuda", torch.bfloat16
    q = torch.randn(T, 48, 128, device=dev, dtype=dt)
    k = torch.randn(T, 4, 128, device=dev, dtype=dt)
    wq, wk = torch.rand(128, device=dev, dtype=dt) + 0.5, torch.rand(128, device=dev, dtype=dt) + 0.5
    cos, sin = rope_tables(T)
    fused = torch.compile(qk_norm_rope, fullgraph=True)
    ref, out = qk_norm_rope(q, k, wq, wk, cos, sin), fused(q, k, wq, wk, cos, sin)
    err = max((a.float() - b.float()).abs().max().item() for a, b in zip(ref, out))
    min_bytes = 2 * 2 * (q.numel() + k.numel())          # read q, k once, write them once (bf16)
    te, tc = bench(qk_norm_rope, q, k, wq, wk, cos, sin), bench(fused, q, k, wq, wk, cos, sin)
    print(f"T={T}: q+k = {(q.numel() + k.numel()) / 1e6:.1f} M elements, minimum traffic {min_bytes / 1e6:.0f} MB")
    print(f"eager    {te:6.3f} ms  ({min_bytes / te / 1e6:5.0f} GB/s of useful traffic)")
    print(f"compiled {tc:6.3f} ms  ({min_bytes / tc / 1e6:5.0f} GB/s)   speed-up {te / tc:4.1f}x   max|diff| {err:.3g}")


if __name__ == "__main__":
    main()
