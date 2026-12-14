"""Peak memory and time: naive LM head + cross-entropy vs the chunked versions (Lesson 09).

Run:  python Training/T09_fusion/bench_flce.py            (needs a CUDA GPU; ~1.7 GB peak at the default shape)
"""
from __future__ import annotations

import argparse

import torch

from fused_linear_ce import linear_cross_entropy, naive_linear_ce


def make(T, H, V, dtype=torch.bfloat16, device="cuda", seed=0):
    g = torch.Generator(device=device).manual_seed(seed)
    h = torch.randn(T, H, device=device, dtype=dtype, generator=g).requires_grad_()
    W = (torch.randn(V, H, device=device, dtype=dtype, generator=g) * H ** -0.5).requires_grad_()
    y = torch.randint(0, V, (T,), device=device, generator=g)
    return h, W, y


def peak_extra_bytes(loss_fn, h, W, y):
    """Peak allocated bytes above what was live before the loss (inputs), over forward + backward."""
    h.grad = W.grad = None
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    base = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    loss = loss_fn(h, W, y)
    loss.backward()
    torch.cuda.synchronize()
    peak = torch.cuda.max_memory_allocated() - base
    h.grad = W.grad = None
    return peak, loss.detach()


def time_ms(loss_fn, h, W, y, iters=5):
    def step():
        h.grad = W.grad = None
        loss_fn(h, W, y).backward()
    step()
    torch.cuda.synchronize()
    ts = []
    for _ in range(iters):
        a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        a.record(); step(); b.record()
        torch.cuda.synchronize()
        ts.append(a.elapsed_time(b))
    return sorted(ts)[len(ts) // 2]


VARIANTS = {
    "naive (full logits)": naive_linear_ce,
    "chunked, recompute (1024 tok, full rows)": lambda h, W, y: linear_cross_entropy(h, W, y, chunk_t=1024),
    "chunked, recompute (1024 tok x 8192 vocab)": lambda h, W, y: linear_cross_entropy(h, W, y, 1024, 8192),
    "chunked, grads in forward (Liger style)": lambda h, W, y: linear_cross_entropy(h, W, y, 1024,
                                                                                    grad_in_forward=True),
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--T", type=int, default=4096)
    ap.add_argument("--H", type=int, default=1024)
    ap.add_argument("--V", type=int, default=32768)
    a = ap.parse_args()
    h, W, y = make(a.T, a.H, a.V)
    print(f"T={a.T} tokens, H={a.H}, V={a.V}, bf16 inputs; "
          f"bf16 logits would be {a.T * a.V * 2 / 2**20:.0f} MiB, fp32 {a.T * a.V * 4 / 2**20:.0f} MiB; "
          f"fp32 dW alone {a.V * a.H * 4 / 2**20:.0f} MiB")
    ref = None
    for name, fn in VARIANTS.items():
        peak, loss = peak_extra_bytes(fn, h, W, y)
        ms = time_ms(fn, h, W, y)
        ref = loss if ref is None else ref
        print(f"{name:44s} peak +{peak / 2**20:7.0f} MiB  {ms:7.2f} ms  loss {loss.item():.5f}")


if __name__ == "__main__":
    main()
