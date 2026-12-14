"""Global gradient norm (for clipping) when gradients are sharded over an FSDP x EP x DP mesh.

The rule: ||g||^2 = sum over every UNIQUE gradient element of g^2. So each rank squares its local
shards, and the partial sums are SUM-all-reduced over the ranks that PARTITION a parameter group
(its shard dimensions) -- never over a dimension where that group is REPLICATED (DP replicas,
dense weights replicated across EP in some layouts). Every rank must end with the bitwise-same norm,
or the clip coefficients differ and the replicas drift apart.

What is here
- local_sq_sum(), global_grad_norm(), clip_with_norm_(): the production pattern (real collectives).
- naive_world_norm(): the classic bug (sum everyone's squares over the whole world).
- run_gloo_demo(): 4 CPU processes (gloo) in two layouts, compared with an unsharded reference.
- simulate_kolibri_mesh(): Kolibri-1's real 768-rank layout (DP6 x FSDP16 x EP8, TorchTitan rank
  order) with tiny tensors, simulated in one process, to show which groups give which answer.

Run:  python grad_norm.py
"""
import os
import socket

import torch
import torch.distributed as dist
import torch.multiprocessing as mp


# ----------------------------------------------------------------------------- the pattern
def local_sq_sum(grads):
    """Sum of squares of this rank's local shards, accumulated in fp32 (one foreach-norm pass)."""
    if not grads:
        return torch.zeros((), dtype=torch.float32)
    return torch.nn.utils.get_total_norm([g.float() for g in grads]).pow(2)


def global_grad_norm(groups):
    """groups: list of (local_grads, shard_group). shard_group = the process group over which that
    parameter group is PARTITIONED. Groups sharing a process group are reduced in ONE collective.
    The list must be in the same order on every rank (same collectives, same addition order)."""
    by_pg = {}
    for grads, pg in groups:
        by_pg.setdefault(pg, []).append(local_sq_sum(grads))
    total = torch.zeros((), dtype=torch.float32)
    for pg, parts in by_pg.items():
        sq = torch.stack(parts).sum()
        dist.all_reduce(sq, op=dist.ReduceOp.SUM, group=pg)    # one fp32 scalar per distinct group
        total = total + sq
    return total.sqrt()


def clip_with_norm_(grads, max_norm, total_norm):
    """Scale all local grads by min(1, max_norm / norm). Stays on device: no host sync."""
    coef = (max_norm / (total_norm + 1e-6)).clamp(max=1.0)
    torch._foreach_mul_(grads, coef)
    return coef


def naive_world_norm(all_local_grads):
    """THE BUG: square everything you hold and SUM over the whole world (replicas counted again)."""
    sq = local_sq_sum(all_local_grads)
    dist.all_reduce(sq, op=dist.ReduceOp.SUM)
    return sq.sqrt()


# ----------------------------------------------------------------------------- toy parameters
def make_full_grads(seed=0, d=8, n_dense=3, n_experts=8, h=4):
    """Unsharded reference gradients: dense matrices [4d, d] and stacked experts [E, h, d]."""
    g = torch.Generator().manual_seed(seed)
    dense = [torch.randn(4 * d, d, generator=g) for _ in range(n_dense)]
    experts = torch.randn(n_experts, h, d, generator=g)
    return dense, experts


def reference_norm(dense, experts):
    return torch.cat([t.flatten() for t in dense] + [experts.flatten()]).double().norm().float()


# ----------------------------------------------------------------------------- gloo demo
def _free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _worker(rank, world, port, layout, q):
    os.environ["MASTER_ADDR"], os.environ["MASTER_PORT"] = "127.0.0.1", str(port)
    torch.set_num_threads(1)
    dist.init_process_group("gloo", rank=rank, world_size=world)
    try:
        from torch.distributed.device_mesh import init_device_mesh
        dense, experts = make_full_grads()
        if layout == "kolibri":
            # (dp=2, shard=2): dense rows sharded over 'shard'; experts split by expert over the SAME
            # ranks (EP borrows the shard dim, like TorchTitan); everything replicated over 'dp'.
            mesh = init_device_mesh("cpu", (2, 2), mesh_dim_names=("dp", "shard"))
            s = mesh.get_local_rank("shard")
            my_dense = [t.chunk(2, dim=0)[s] for t in dense]
            my_exp = [experts.chunk(2, dim=0)[s]]
            groups = [(my_dense, mesh.get_group("shard")), (my_exp, mesh.get_group("shard"))]
        else:
            # (ep=2, fsdp=2), Megatron-style: dense sharded over 'fsdp' only and REPLICATED across 'ep';
            # experts split over 'ep' and sharded over 'fsdp' -> partitioned over all 4 ranks.
            mesh = init_device_mesh("cpu", (2, 2), mesh_dim_names=("ep", "fsdp"))
            e, f = mesh.get_local_rank("ep"), mesh.get_local_rank("fsdp")
            my_dense = [t.chunk(2, dim=0)[f] for t in dense]
            my_exp = [experts.chunk(2, dim=0)[e].chunk(2, dim=0)[f]]
            groups = [(my_dense, mesh.get_group("fsdp")), (my_exp, None)]   # None = whole world
        good = global_grad_norm(groups)
        bad = naive_world_norm(my_dense + my_exp)
        grads = [t.clone() for t in my_dense + my_exp]
        coef = clip_with_norm_(grads, 1.0, good)
        q.put((rank, float(good), float(bad), float(coef), good.numpy().tobytes()))
    finally:
        dist.destroy_process_group()


def run_gloo_demo(layout="kolibri", world=4):
    ctx = mp.get_context("spawn")
    q = ctx.Queue()
    port = _free_port()
    procs = [ctx.Process(target=_worker, args=(r, world, port, layout, q)) for r in range(world)]
    for p in procs:
        p.start()
    out = [q.get(timeout=120) for _ in range(world)]
    for p in procs:
        p.join(timeout=120)
        if p.exitcode != 0:
            raise RuntimeError(f"worker exited with {p.exitcode}")
    dense, experts = make_full_grads()
    return {"ref": float(reference_norm(dense, experts)), "per_rank": sorted(out)}


# ----------------------------------------------------------------------------- Kolibri mesh, simulated
def kolibri_coords(rank, ep=8, efsdp=16):
    """TorchTitan rank order: last mesh axis fastest -> (dp_replicate, edp_shard, ep)."""
    dp, r = divmod(rank, ep * efsdp)
    f, e = divmod(r, ep)
    return dp, f, e


def simulate_kolibri_mesh(dp=6, efsdp=16, ep=8, n_experts=384, seed=0):
    """Each rank's local squared sum, then what each candidate all-reduce group would return.
    Dense params: Shard(0) over the 128 dp_shard ranks (index f*ep + e), replicated over dp.
    Experts: first split over EP (48 per EP rank), then Shard(0) over efsdp (3 per GPU)."""
    g = torch.Generator().manual_seed(seed)
    shard = efsdp * ep
    dense = [torch.randn(shard * 2, 4, generator=g, dtype=torch.float64) for _ in range(3)]
    experts = torch.randn(n_experts, 2, 3, generator=g, dtype=torch.float64)
    per_ep = n_experts // ep
    per_gpu = per_ep // efsdp
    world = dp * shard
    local = []
    for r in range(world):
        d, f, e = kolibri_coords(r, ep, efsdp)
        i = f * ep + e                                         # index inside the replica
        sq = sum(t[2 * i:2 * i + 2].pow(2).sum() for t in dense)
        lo = e * per_ep + f * per_gpu
        sq = sq + experts[lo:lo + per_gpu].pow(2).sum()
        local.append(sq)
    ref = float(torch.cat([t.flatten() for t in dense] + [experts.flatten()]).pow(2).sum())

    def reduce_over(members_of):
        return [float(sum(local[m] for m in members_of(r))) for r in range(world)]

    replica = reduce_over(lambda r: [kolibri_coords(r)[0] * shard + j for j in range(shard)])
    whole = reduce_over(lambda r: range(world))
    rail = reduce_over(lambda r: [kolibri_coords(r)[0] * shard + f * ep + kolibri_coords(r)[2]
                                  for f in range(efsdp)])
    return {"ref_sq": ref, "replica": replica, "world": whole, "rail": rail, "world_size": world,
            "params_per_rank_experts": per_gpu}


if __name__ == "__main__":
    for layout in ("kolibri", "megatron"):
        res = run_gloo_demo(layout)
        good = {round(v[1], 6) for v in res["per_rank"]}
        bad = {round(v[2], 6) for v in res["per_rank"]}
        print(f"{layout:9s} reference {res['ref']:.6f} | grouped {good} | naive world sum {bad}")
    sim = simulate_kolibri_mesh()
    ref = sim["ref_sq"] ** 0.5
    print(f"Kolibri mesh ({sim['world_size']} ranks): correct/ref = {sim['replica'][0] ** 0.5 / ref:.4f}, "
          f"world-sum/ref = {sim['world'][0] ** 0.5 / ref:.4f} (sqrt(6) = {6 ** 0.5:.4f}), "
          f"rail-only/ref ranges {min(sim['rail']) ** 0.5 / ref:.3f}..{max(sim['rail']) ** 0.5 / ref:.3f}")
