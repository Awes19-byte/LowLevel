"""Distributed Muon on FSDP-style dim-0 shards: owners, gather -> Newton-Schulz -> scatter.

The problem: Newton-Schulz (NS) needs the WHOLE matrix, but FSDP2 gives every rank only a dim-0
row chunk of every parameter (and of its gradient and momentum). Two ways to fix that here:

1. owner_directions_gather_scatter()   (NorMuon-style, "round-robin owners")
   For each matrix: gather the row chunks to one owner rank, the owner runs NS on the full matrix,
   then scatters the rows of the result back. Two collectives PER MATRIX: latency-heavy.
2. owner_directions_all_to_all()       (Dion-style "megabatch")
   One all-to-all delivers every rank's chunks of all matrices it does not own to their owners,
   each owner runs NS on all its matrices (batched by shape), one all-to-all sends the rows back.
   Same bytes, but 2 collectives in total instead of 2 per matrix.

Both send each parameter's row chunk to the owner and get it back: 2 x (W-1)/W x (P/W) elements per
rank and step. In BF16 that is the "+2 B + 2 B per parameter" NorMuon reports (vs 12 B/param of fp32
FSDP traffic: +33 %).

assign_owners() balances the NS work: LPT (largest NS cost first, onto the least-loaded rank). The
naive "matrix i -> rank i mod W" can double the makespan; see the Kolibri example in __main__.

Equal-size chunks are assumed (rows divisible by W); FSDP2 pads the last chunk in real code.
Run:  python dist_muon.py      (4 CPU processes, gloo)
"""
import os
import socket

import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from muon import ns5, ns_flops


def assign_owners(shapes, world, steps=5, policy="lpt"):
    """Pick an owner rank per matrix. Returns (owner list, NS FLOPs per rank)."""
    cost = [ns_flops(m, n, steps) for m, n in shapes]
    owner, load = [0] * len(shapes), [0] * world
    if policy == "index":                                    # naive round-robin by position
        for i in range(len(shapes)):
            owner[i] = i % world
            load[i % world] += cost[i]
        return owner, load
    for i in sorted(range(len(shapes)), key=lambda j: (-cost[j], j)):   # LPT greedy
        r = min(range(world), key=lambda k: (load[k], k))
        owner[i] = r
        load[r] += cost[i]
    return owner, load


def owner_directions_gather_scatter(shards, owner, steps=5, dtype=torch.bfloat16):
    """shards[i]: this rank's dim-0 chunk of matrix i (Nesterov momentum). Returns the matching chunk
    of NS(full matrix i) for every i, plus (#collectives, bytes this rank sent)."""
    rank, world = dist.get_rank(), dist.get_world_size()
    out, n_coll, sent = [], 0, 0
    for i, x in enumerate(shards):
        x = x.contiguous()
        o, nbytes = owner[i], x.numel() * x.element_size()
        bucket = [torch.empty_like(x) for _ in range(world)] if rank == o else None
        dist.gather(x, bucket, dst=o)                        # 1) rows -> owner
        pieces = list(ns5(torch.cat(bucket, 0), steps, dtype=dtype).chunk(world, 0)) if rank == o else None
        mine = torch.empty_like(x)                           # 2) owner ran NS on the full matrix
        dist.scatter(mine, [p.contiguous() for p in pieces] if pieces else None, src=o)   # 3) rows back
        out.append(mine)
        n_coll += 2
        sent += (world - 1) * nbytes if rank == o else nbytes
    return out, n_coll, sent


def owner_directions_all_to_all(shards, owner, steps=5, dtype=torch.bfloat16):
    """Same result with ONE all-to-all each way. Owners batch same-shape matrices into one NS call."""
    rank, world = dist.get_rank(), dist.get_world_size()
    mine_ids = [i for i in range(len(shards)) if owner[i] == rank]
    by_owner = [[i for i in range(len(shards)) if owner[i] == o] for o in range(world)]
    flat = lambda ids: torch.cat([shards[i].reshape(-1) for i in ids]) if ids else shards[0].new_empty(0)  # noqa: E731
    send = torch.cat([flat(by_owner[o]) for o in range(world)])
    in_sizes = [sum(shards[i].numel() for i in by_owner[o]) for o in range(world)]
    out_sizes = [sum(shards[i].numel() for i in mine_ids)] * world      # equal chunks from every rank
    recv = send.new_empty(sum(out_sizes))
    dist.all_to_all_single(recv, send, out_sizes, in_sizes)             # 1) all chunks -> owners
    full, pos = {}, 0
    for src in range(world):                                            # rebuild each owned matrix
        for i in mine_ids:
            n = shards[i].numel()
            full.setdefault(i, []).append(recv[pos:pos + n].view_as(shards[i]))
            pos += n
    upd = {}
    for shape in sorted({tuple(shards[i].shape) for i in mine_ids}):    # 2) batched NS per shape
        ids = [i for i in mine_ids if tuple(shards[i].shape) == shape]
        res = ns5(torch.stack([torch.cat(full[i], 0) for i in ids]), steps, dtype=dtype)
        upd.update({i: res[j] for j, i in enumerate(ids)})
    back = torch.cat([upd[i].chunk(world, 0)[dst].reshape(-1) for dst in range(world) for i in mine_ids]) \
        if mine_ids else send.new_empty(0)
    recv2 = send.new_empty(sum(in_sizes))
    dist.all_to_all_single(recv2, back, in_sizes, out_sizes)            # 3) rows back to their homes
    out, pos = [None] * len(shards), 0
    for o in range(world):
        for i in by_owner[o]:
            n = shards[i].numel()
            out[i] = recv2[pos:pos + n].view_as(shards[i])
            pos += n
    esz = shards[0].element_size()
    sent = sum(in_sizes[o] for o in range(world) if o != rank) * esz + (world - 1) * out_sizes[0] * esz
    return out, 2, sent


# ----------------------------------------------------------------------------- gloo demo
def _free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def demo_shapes(world):
    """A few matrices of different sizes, rows divisible by world (Q/O-like, K/V-like, expert-like)."""
    return [(48 * world // 4 * 4, 32), (32, 48), (8 * world, 32), (8 * world, 32), (16 * world, 64),
            (64, 16), (12 * world, 40), (24 * world, 24)]


def _worker(rank, world, port, q, steps):
    os.environ["MASTER_ADDR"], os.environ["MASTER_PORT"] = "127.0.0.1", str(port)
    torch.set_num_threads(1)
    dist.init_process_group("gloo", rank=rank, world_size=world)
    try:
        g = torch.Generator().manual_seed(0)
        shapes = [s if s[0] % world == 0 else (s[0] * world, s[1]) for s in demo_shapes(world)]
        mats = [torch.randn(*s, generator=g) for s in shapes]              # same on every rank
        shards = [m.chunk(world, 0)[rank].contiguous() for m in mats]      # FSDP dim-0 chunk
        owner, load = assign_owners(shapes, world, steps)
        res = {}
        for name, fn in (("gather_scatter", owner_directions_gather_scatter),
                         ("all_to_all", owner_directions_all_to_all)):
            got, n_coll, sent = fn(shards, owner, steps, dtype=torch.float32)
            ref = [ns5(m, steps, dtype=torch.float32).chunk(world, 0)[rank] for m in mats]
            exact = all(torch.equal(a, b) for a, b in zip(got, ref))
            err = max(float((a - b).abs().max()) for a, b in zip(got, ref))
            res[name] = dict(exact=exact, max_abs_err=err, collectives=n_coll, bytes_sent=sent)
        q.put((rank, res, owner, load, sum(s.numel() for s in shards)))
    finally:
        dist.destroy_process_group()


def run_gloo_demo(world=4, steps=5):
    ctx = mp.get_context("spawn")
    q, port = ctx.Queue(), _free_port()
    procs = [ctx.Process(target=_worker, args=(r, world, port, q, steps)) for r in range(world)]
    for p in procs:
        p.start()
    out = sorted(q.get(timeout=120) for _ in range(world))
    for p in procs:
        p.join(timeout=120)
        if p.exitcode != 0:
            raise RuntimeError(f"worker exited with {p.exitcode}")
    return out


def kolibri_dense_shapes(L=50, d=2560, q=6144, kv=512, shared=512):
    """Kolibri-1's dense Muon matrices (d_out, d_in): Q, K, V, O, shared-expert gate, up, down."""
    per_layer = [(q, d), (kv, d), (kv, d), (d, q), (shared, d), (shared, d), (d, shared)]
    return per_layer * L


if __name__ == "__main__":
    for rank, res, owner, load, n_local in run_gloo_demo():
        line = "  ".join(f"{k}: exact={v['exact']} collectives={v['collectives']} sent={v['bytes_sent']} B"
                         for k, v in res.items())
        print(f"rank {rank}: {line}")
    print("owners:", owner, " NS FLOPs per rank:", load)
    shapes = kolibri_dense_shapes()
    for policy in ("index", "lpt"):
        _, load = assign_owners(shapes, 128, policy=policy)
        print(f"Kolibri dense Muon matrices ({len(shapes)}) on 128 owners, {policy:5s}: makespan "
              f"{max(load):.3e} FLOP, mean {sum(load) / 128:.3e}, max/mean {max(load) / (sum(load) / 128):.2f}")
