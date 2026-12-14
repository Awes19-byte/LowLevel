"""T23 hands-on: expert parallelism with plain collectives (the reference all-to-all dispatcher).

Each of `ep` ranks owns E/ep experts (rank-major: rank r owns experts r*E/ep ... (r+1)*E/ep - 1).
Per MoE layer, forward:
  1. route + permute locally (copies sorted by global expert id = grouped by destination rank)
  2. exchange COUNTS with a tiny all-to-all, so every rank knows how many rows it will receive
  3. .tolist() the split sizes  <-- device-to-host sync: the CPU waits for the GPU (no CUDA graphs)
  4. DISPATCH all-to-all of the token rows (variable split sizes)
  5. received rows are grouped by source rank -> re-sort by local expert -> grouped expert GEMMs
  6. COMBINE all-to-all with the split sizes swapped, then un-permute + weighted sum at the source
Runs on CPU with the gloo backend (world size 4) and checks the result against a single-process MoE.

Run:  python Training/T23_moe/ep_dispatch.py
"""
import os
import socket
from math import comb

import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from moe_layer import experts_padded, permute, unpermute


def expected_destinations(E, P, k):
    """Uniform routing, E experts split evenly over P GPUs, k distinct experts per token.
    Returns (distinct GPUs per token, remote GPUs per token) = per-destination dedup copies."""
    p_miss = comb(E - E // P, k) / comb(E, k)             # a given GPU holds none of the token's k experts
    return P * (1 - p_miss), (P - 1) * (1 - p_miss)


def ep_moe_forward(x, idx, gates, w13_local, w2_local, E, group=None):
    """Forward of one MoE layer under EP. w*_local: this rank's experts only."""
    ep, T, k = dist.get_world_size(group), x.shape[0], idx.shape[1]
    E_loc = E // ep
    order, counts, _ = permute(idx, E)                     # 1. sorted by global expert = by destination
    xs = x[order // k]
    send = counts.view(ep, E_loc)                          # rows I send to (rank, local expert)
    recv = torch.empty_like(send)
    dist.all_to_all_single(recv, send, group=group)        # 2. counts all-to-all (tiny)
    in_splits = send.sum(1).tolist()                       # 3. host sync (split sizes must be Python ints)
    out_splits = recv.sum(1).tolist()
    xr = xs.new_empty(sum(out_splits), x.shape[1])
    dist.all_to_all_single(xr, xs, out_splits, in_splits, group=group)   # 4. DISPATCH
    loc = torch.repeat_interleave(torch.arange(E_loc).repeat(ep), recv.flatten())   # local expert per row
    o2 = torch.argsort(loc, stable=True)                   # 5. source-major -> expert-major
    c_loc = recv.sum(0)
    yr = torch.empty_like(xr)
    yr[o2] = experts_padded(xr[o2], c_loc, torch.cumsum(c_loc, 0), w13_local, w2_local)
    ys = xs.new_empty(xs.shape)
    dist.all_to_all_single(ys, yr, in_splits, out_splits, group=group)   # 6. COMBINE (splits swapped)
    return unpermute(ys, order, T, k, gates)


def _free_port():
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    port = s.getsockname()[1]
    s.close()
    return port


def _worker(rank, world, port, E, k, T, d, f, out_q):
    os.environ.update(MASTER_ADDR="127.0.0.1", MASTER_PORT=str(port))
    dist.init_process_group("gloo", rank=rank, world_size=world)
    g = torch.Generator().manual_seed(1234)                # identical weights and router on every rank
    w13 = torch.randn(E, d, 2 * f, generator=g) * 0.05
    w2 = torch.randn(E, f, d, generator=g) * 0.05
    w_router = torch.randn(d, E, generator=g)
    x = torch.randn(T, d, generator=torch.Generator().manual_seed(rank))   # each rank: its own tokens
    logits = x @ w_router
    idx = logits.topk(k, dim=-1).indices
    gates = torch.sigmoid(logits).gather(-1, idx)
    E_loc = E // world
    sl = slice(rank * E_loc, (rank + 1) * E_loc)
    y_ep = ep_moe_forward(x, idx, gates, w13[sl], w2[sl], E)
    order, counts, offs = permute(idx, E)                  # single-process reference: all experts local
    y_ref = unpermute(experts_padded(x[order // k], counts, offs, w13, w2), order, T, k, gates)
    dest = (idx // E_loc)                                  # destination rank of each copy
    distinct = torch.tensor([float(len(set(r.tolist()))) for r in dest])   # dedup: one copy per GPU
    out_q.put((rank, float((y_ep - y_ref).abs().max()), float(distinct.mean())))
    dist.destroy_process_group()


def run(world=4, E=32, k=4, T=256, d=32, f=16):
    q = mp.get_context("spawn").SimpleQueue()
    mp.spawn(_worker, args=(world, _free_port(), E, k, T, d, f, q), nprocs=world, join=True)
    return sorted(q.get() for _ in range(world))


if __name__ == "__main__":
    for rank, err, dist_mean in run():
        print(f"rank {rank}: max |EP - single-process| = {err:.2e}; distinct destination GPUs per token = {dist_mean:.2f}")
    print("formula (uniform routing): E=32, P=4, k=4 -> distinct %.2f" % expected_destinations(32, 4, 4)[0])
    d_, r_ = expected_destinations(384, 8, 6)
    print(f"Kolibri E=384, EP8, top-6: {d_:.2f} distinct GPUs, {r_:.2f} remote copies per token (naive: {6 * 7 / 8:.2f})")
