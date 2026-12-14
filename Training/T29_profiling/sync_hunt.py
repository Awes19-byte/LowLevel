"""sync_hunt.py - find hidden host-device syncs with torch.cuda.set_sync_debug_mode.

In "error" mode PyTorch raises on operations that make the CPU wait for the GPU. The table below
was measured with PyTorch 2.13 on an RTX 4080 Laptop GPU (run this file to re-check yours).
The mode is experimental: torch.distributed ops and third-party CUDA calls are not covered.

Usage:  python sync_hunt.py
"""
from __future__ import annotations

import warnings

import torch


def candidates(n_experts=64, tokens=4096, top_k=6):
    """Pairs (name, fn). The MoE-flavoured ones show a syncing pattern and its sync-free fix."""
    g = torch.Generator(device="cuda").manual_seed(0)
    x = torch.randn(1024, device="cuda", generator=g)
    mask = x > 0
    expert_idx = torch.randint(0, n_experts, (tokens * top_k,), device="cuda", generator=g)
    counts = torch.randint(0, 100, (8,), device="cuda", generator=g)
    total = int(counts.sum())                                   # computed before hunting starts
    pinned = torch.ones(16).pin_memory()
    idx_cuda = torch.tensor([0, 2, 3], device="cuda")
    ones = torch.ones_like(expert_idx)
    return [
        ("loss.item()", lambda: x.sum().item()),
        ("if gpu_tensor > 0:", lambda: bool(x.sum() > 0)),
        ("x[bool_mask]", lambda: x[mask]),
        ("torch.nonzero(mask)", lambda: torch.nonzero(mask)),
        ("torch.where(mask)  (1 argument)", lambda: torch.where(mask)),
        ("torch.where(mask, x, 0.)  (3 arguments)", lambda: torch.where(mask, x, 0.0)),
        ("x[[0, 2, 3]]  (Python list index)", lambda: x[[0, 2, 3]]),
        ("x[cuda_index_tensor]", lambda: x[idx_cuda]),
        ("torch.tensor(list, device='cuda')", lambda: torch.tensor([1, 2, 3], device="cuda")),
        ("cpu_tensor.to('cuda')  (pageable)", lambda: torch.ones(16).to("cuda")),
        ("pinned.to('cuda', non_blocking=True)", lambda: pinned.to("cuda", non_blocking=True)),
        ("MoE counts: torch.bincount(idx, minlength=E)", lambda: torch.bincount(expert_idx, minlength=n_experts)),
        ("MoE counts: zeros(E).scatter_add_(0, idx, 1)",
         lambda: torch.zeros(n_experts, dtype=torch.long, device="cuda").scatter_add_(0, expert_idx, ones)),
        ("MoE splits: counts.tolist()", lambda: counts.tolist()),
        ("repeat_interleave(r, counts)", lambda: torch.repeat_interleave(torch.arange(8, device="cuda"), counts)),
        ("repeat_interleave(r, counts, output_size=n)",
         lambda: torch.repeat_interleave(torch.arange(8, device="cuda"), counts, output_size=total)),
    ]


def hunt(cases=None):
    """Returns {name: True if the op synchronises}."""
    cases = cases or candidates()
    torch.cuda.synchronize()
    found = {}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        torch.cuda.set_sync_debug_mode("error")
        try:
            for name, fn in cases:
                try:
                    fn()
                    found[name] = False
                except RuntimeError:
                    found[name] = True
        finally:
            torch.cuda.set_sync_debug_mode("default")
    return found


if __name__ == "__main__":
    for name, syncs in hunt().items():
        print(f"{'SYNC   ' if syncs else 'no sync'}  {name}")
