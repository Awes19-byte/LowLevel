"""Grouped GEMM for MoE experts: tile scheduling, padding cost, and the hidden host sync (Lesson 07, C3).

* group_tiles / map_tile / static_schedule: a pure-Python model of a CUTLASS-style persistent *group* tile
  scheduler. All experts' output tiles form one linear list; CTA c takes tiles c, c+G, c+2G, ...; a tile index is
  turned into (expert, m_tile, n_tile) with the prefix sum of tiles per expert (CUTLASS's SM90 group scheduler does
  this search warp-parallel, 32 groups at a time, with __shfl_up_sync + __ballot_sync).
* makespan_static / makespan_dynamic: why a dynamic scheduler (Blackwell CLC, or an atomic counter) helps when
  tiles have unequal cost, e.g. the weight-gradient GEMM whose K = tokens per expert.
* experts_host_loop vs experts_grouped: the anti-pattern (.tolist() offsets + a Python loop) vs device offsets.
* count_syncs: counts synchronizing CUDA calls with torch.cuda.set_sync_debug_mode("warn").
"""
import heapq
import warnings
from bisect import bisect_right
from math import ceil

import torch
import torch.nn.functional as F


# ---------------------------------------------------------------- scheduling model (pure Python)
def group_tiles(m_sizes, N, BM, BN):
    """Output tiles per group (expert): ceil(M_e / BM) * ceil(N / BN). Empty experts have 0 tiles."""
    return [ceil(m / BM) * ceil(N / BN) for m in m_sizes]


def prefix_starts(tiles):
    starts, s = [], 0
    for t in tiles:
        starts.append(s)
        s += t
    return starts, s


def map_tile(linear, starts, tiles, N, BN):
    """Linear tile index -> (group, m_tile, n_tile). Rasterise along N inside a group."""
    g = bisect_right(starts, linear) - 1
    while tiles[g] == 0:          # skip empty groups that share the same start
        g += 1
    local = linear - starts[g]
    n_tiles = ceil(N / BN)
    return g, local // n_tiles, local % n_tiles


def static_schedule(m_sizes, N, BM, BN, n_ctas):
    """Persistent static schedule: CTA c processes linear tiles c, c + n_ctas, ... Returns per-CTA tile lists."""
    tiles = group_tiles(m_sizes, N, BM, BN)
    starts, total = prefix_starts(tiles)
    return [[map_tile(t, starts, tiles, N, BN) for t in range(c, total, n_ctas)] for c in range(n_ctas)]


def makespan_static(costs, n_ctas):
    """Round-robin assignment fixed in advance (CTA c gets tiles c, c+G, ...): finish time of the slowest CTA."""
    load = [0.0] * n_ctas
    for i, c in enumerate(costs):
        load[i % n_ctas] += c
    return max(load)


def makespan_dynamic(costs, n_ctas):
    """Whoever is free takes the next tile (CLC work stealing or an atomic tile counter)."""
    heap = [0.0] * n_ctas
    heapq.heapify(heap)
    for c in costs:
        heapq.heappush(heap, heapq.heappop(heap) + c)
    return max(heap)


def padding_waste(m_sizes, align):
    """Extra rows computed when every expert segment is padded up to a multiple of `align` rows."""
    real = sum(m_sizes)
    padded = sum(ceil(m / align) * align for m in m_sizes)
    return (padded - real) / real


# ---------------------------------------------------------------- PyTorch MoE expert GEMMs
def expert_counts(idx, E):
    """Tokens per expert without a host sync: the output size E is fixed, so nothing depends on the data.
    (torch.bincount(idx, minlength=E) is NOT sync-free on CUDA: it reads idx.min()/max() on the host to size
    its output; torch 2.13 reports 2 synchronizing calls. histc(bins=E, min=0, max=E) or
    one_hot(idx, E).sum(0) are also sync-free.)"""
    return torch.zeros(E, dtype=torch.int64, device=idx.device).scatter_add_(0, idx, torch.ones_like(idx))


def route(T, E, k=1, seed=0, device="cuda"):
    """Random top-k routing: returns expert id per routed copy (T*k), sorted order, counts and int32 offsets."""
    g = torch.Generator(device=device).manual_seed(seed)
    idx = torch.randint(0, E, (T * k,), device=device, generator=g)
    order = torch.argsort(idx, stable=True)
    counts = expert_counts(idx, E)
    offs = torch.cumsum(counts, 0).to(torch.int32)      # stays on the GPU: no host sync
    return idx, order, counts, offs


def experts_host_loop(xs, w, counts):
    """Anti-pattern: per-expert offsets on the host, one GEMM launch per expert."""
    ends = torch.cumsum(counts, 0).tolist()             # device -> host copy: the CPU waits for the GPU here
    outs, start = [], 0
    for e, end in enumerate(ends):
        outs.append(xs[start:end] @ w[e])
        start = end
    return torch.cat(outs)


def experts_grouped(xs, w, offs):
    """One grouped GEMM; offs (int32 cumulative end rows) is read on the device."""
    return F.grouped_mm(xs, w, offs=offs)


def count_syncs(fn):
    """Number of synchronizing CUDA operations PyTorch reports while running fn()."""
    torch.cuda.synchronize()
    prev = torch.cuda.get_sync_debug_mode()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")                 # the 'prototype feature' notice
        torch.cuda.set_sync_debug_mode("warn")
    try:
        with warnings.catch_warnings(record=True) as wl:
            warnings.simplefilter("always")
            fn()
    finally:
        torch.cuda.set_sync_debug_mode(prev)
    return sum("synchronizing" in str(w.message) for w in wl)


if __name__ == "__main__":
    E, d, f, T = 48, 256, 128, 8192                     # 48 local experts per GPU, as in Kolibri-1 (384 / EP8)
    idx, order, counts, offs = route(T, E)
    x = torch.randn(T, d, device="cuda", dtype=torch.bfloat16)
    w = torch.randn(E, d, f, device="cuda", dtype=torch.bfloat16) / d ** 0.5
    xs = x[order]
    print("syncs  offsets on device      :", count_syncs(lambda: route(T, E)))
    print("syncs  torch.bincount(minlength):", count_syncs(lambda: torch.bincount(idx, minlength=E)))
    print("syncs  host loop (.tolist())  :", count_syncs(lambda: experts_host_loop(xs, w, counts)))
    print("syncs  F.grouped_mm(offs=...) :", count_syncs(lambda: experts_grouped(xs, w, offs)),
          "(sm_%d%d; a fallback path may sync on GPUs without a native grouped kernel)" % torch.cuda.get_device_capability())
    err = (experts_grouped(xs, w, offs).float() - experts_host_loop(xs, w, counts).float()).abs().max().item()
    print("grouped vs loop max |diff|    :", err)
    for M in (6144, 768):
        sizes = torch.poisson(torch.full((E,), float(M)), generator=torch.Generator().manual_seed(1)).int().tolist()
        print(f"padding waste at ~{M} rows/expert: BM=128 {padding_waste(sizes, 128):.1%}, BM=256 {padding_waste(sizes, 256):.1%}")
