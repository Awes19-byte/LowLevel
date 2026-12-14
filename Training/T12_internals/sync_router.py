"""sync_router.py - catch hidden host-device syncs in an MoE router with torch.cuda.set_sync_debug_mode.

Two versions of the same "count tokens per expert, then sort tokens by expert" step:
  naive      - torch.bincount for the counts (syncs: it reads the max index on the host to size its output),
               .tolist() for the split sizes (syncs), and a .item() for a load-balance log line (syncs).
  sync_free  - zeros(E).scatter_add_ for the counts, cumsum for offsets, argsort for the permutation,
               metrics left on the GPU.  Zero syncs.
count_syncs() runs a function under set_sync_debug_mode("warn") and counts the warnings, so you can
see exactly how many times each version made the CPU wait for the GPU.

The mode is a prototype: it does not cover torch.distributed, torch.sparse or third-party CUDA calls.

Usage:  python sync_router.py
"""
from __future__ import annotations

import warnings

import torch

SYNC_MSG = "called a synchronizing CUDA operation"


def count_syncs(fn, *args, **kw):
    """Returns (result, number of syncs PyTorch detected while running fn)."""
    torch.cuda.synchronize()
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        torch.cuda.set_sync_debug_mode("warn")
        try:
            out = fn(*args, **kw)
        finally:
            torch.cuda.set_sync_debug_mode("default")
    return out, sum(SYNC_MSG in str(x.message) for x in w)


def route(logits, k):
    """Top-k routing: returns flat expert ids (T*k,) and gate weights."""
    gates, idx = torch.topk(torch.sigmoid(logits), k, dim=-1)
    return idx.flatten(), gates.flatten()


def naive(logits, k):
    E = logits.shape[1]
    idx, _ = route(logits, k)
    counts = torch.bincount(idx, minlength=E)                 # sync: output size depends on idx.max()
    splits = counts.tolist()                                  # sync: host needs the numbers
    order = torch.argsort(idx, stable=True)
    max_load = counts.max().item() / (idx.numel() / E)        # sync: a "harmless" log line
    return counts, splits, order, max_load


def sync_free(logits, k):
    E = logits.shape[1]
    idx, _ = route(logits, k)
    counts = torch.zeros(E, dtype=torch.long, device=idx.device).scatter_add_(0, idx, torch.ones_like(idx))
    offsets = torch.cumsum(counts, 0) - counts                # where each expert's rows start, on the GPU
    order = torch.argsort(idx, stable=True)
    max_load = counts.max() / (idx.numel() / E)               # stays a GPU tensor; log it later, async
    return counts, offsets, order, max_load


def common_cases():
    """(name, fn) pairs for the 'find the sync' table in Lesson 12."""
    g = torch.Generator(device="cuda").manual_seed(0)
    x = torch.randn(4096, device="cuda", generator=g)
    idx = torch.randint(0, 64, (4096,), device="cuda", generator=g)
    return [
        ("loss.item()", lambda: x.sum().item()),
        ("counts.tolist()", lambda: idx[:8].tolist()),
        ("if (x > 0).any():", lambda: bool((x > 0).any())),
        ("x[x > 0]  (boolean mask)", lambda: x[x > 0]),
        ("torch.nonzero(x > 0)", lambda: torch.nonzero(x > 0)),
        ("torch.bincount(idx, minlength=64)", lambda: torch.bincount(idx, minlength=64)),
        ("zeros(64).scatter_add_(0, idx, ones)",
         lambda: torch.zeros(64, dtype=torch.long, device="cuda").scatter_add_(0, idx, torch.ones_like(idx))),
        ("torch.histc(idx.float(), 64, 0, 63)", lambda: torch.histc(idx.float(), bins=64, min=0, max=63)),
        ("torch.where(x > 0, x, 0.0)", lambda: torch.where(x > 0, x, 0.0)),
        ("torch.argsort(idx, stable=True)", lambda: torch.argsort(idx, stable=True)),
        ("torch.tensor([1, 2], device='cuda')", lambda: torch.tensor([1, 2], device="cuda")),
        ("x.max() / 2   (stays on GPU)", lambda: x.max() / 2),
    ]


def main():
    torch.manual_seed(0)
    logits = torch.randn(4096, 64, device="cuda")
    naive(logits, 6), sync_free(logits, 6)                    # warm up (first calls may allocate/init)
    for name, fn in [("naive", naive), ("sync_free", sync_free)]:
        _, n = count_syncs(fn, logits, 6)
        print(f"{name:10s} {n} host-device syncs per router call")
    print()
    for name, fn in common_cases():
        _, n = count_syncs(fn)
        print(f"{'SYNC x' + str(n) if n else 'no sync':8s}  {name}")


if __name__ == "__main__":
    main()
