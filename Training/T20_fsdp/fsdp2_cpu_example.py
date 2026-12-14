"""The real FSDP2 API (torch.distributed.fsdp.fully_shard) on CPU + gloo, next to minimal_fsdp.py.

Shows, on 4 CPU processes:
  1. parameters become DTensors: (Shard(0),) on a 1-D mesh (FSDP), (Replicate(), Shard(0)) on a 2-D mesh (HSDP)
  2. MixedPrecisionPolicy(param_dtype=bf16, reduce_dtype=fp32): bf16 unsharded weights and compute,
     fp32 sharded weights (the master copy) and fp32 gradients
  3. three gradient-accumulation recipes on HSDP, all equal to a single-process reference:
       "sync"    : reduce-scatter + all-reduce on every micro-step (FSDP2 default)
       "kolibri" : reduce-scatter every micro-step, replica all-reduce once (set_requires_all_reduce),
                   params kept unsharded between micro-steps (set_reshard_after_backward)
       "nosync"  : accumulate UNSHARDED grads, reduce once (set_requires_gradient_sync), FSDP1's no_sync

Run:  python fsdp2_cpu_example.py
"""
import os
import tempfile

import torch
import torch.distributed as dist
import torch.multiprocessing as mp
import torch.nn.functional as F
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.fsdp import MixedPrecisionPolicy, fully_shard

from minimal_fsdp import TinyNet, free_port, make_data, train_reference


def build(mesh, mp_policy=None):
    torch.manual_seed(0)
    model = TinyNet()
    kw = dict(mesh=mesh, mp_policy=mp_policy or MixedPrecisionPolicy())
    for blk in model.blocks:                        # bottom-up: one communication group per block
        fully_shard(blk, **kw)
    fully_shard(model, **kw)                        # root: the head; not resharded after forward
    return model


def train(model, mode="sync", steps=3, ga=2, lr=1e-2):
    rank, world = dist.get_rank(), dist.get_world_size()
    opt = torch.optim.AdamW(model.parameters(), lr=lr)  # sees fp32 DTensor shards
    for step in range(steps):
        x, y = make_data(step)
        xs, ys = x.chunk(world)[rank].chunk(ga), y.chunk(world)[rank].chunk(ga)
        for m, (xm, ym) in enumerate(zip(xs, ys)):
            last = m == ga - 1
            if mode == "kolibri":
                model.set_requires_all_reduce(last)       # HSDP: replica all-reduce only on the last micro-step
                model.set_is_last_backward(last)          # FSDP's end-of-backward finalisation once
                model.set_reshard_after_backward(last)    # keep params -> no all-gather in the next forward
            elif mode == "nosync":
                model.set_requires_gradient_sync(last)    # no reduce-scatter, no all-reduce until the last
                model.set_is_last_backward(last)
                model.set_reshard_after_backward(last)
            loss = F.mse_loss(model(xm).float(), ym) / ga
            loss.backward()
        opt.step()
        opt.zero_grad(set_to_none=True)
    mods = list(model.blocks) + [model.head]
    return [torch.cat([p.full_tensor().detach().float().reshape(-1) for p in m.parameters()]) for m in mods]


def dtype_probe(mesh):
    """Which dtypes does FSDP2 use where, under param_dtype=bf16 / reduce_dtype=fp32?"""
    model = build(mesh, MixedPrecisionPolicy(param_dtype=torch.bfloat16, reduce_dtype=torch.float32))
    seen = {}
    blk = model.blocks[0]
    blk.register_forward_pre_hook(lambda mod, args: seen.update(unsharded=mod.up.weight.dtype, inp=args[0].dtype))
    blk.register_forward_hook(lambda mod, args, out: seen.update(out=out.dtype))
    x, y = make_data(0)
    F.mse_loss(model(x[:4]).float(), y[:4]).backward()
    p = blk.up.weight                                    # after backward: the sharded DTensor again
    seen.update(sharded=p.dtype, grad=p.grad.dtype, placements=str(p.placements),
                local=tuple(p.to_local().shape), full=tuple(p.shape))
    return seen


def _worker(rank, world, port, out_path):
    os.environ["MASTER_ADDR"], os.environ["MASTER_PORT"] = "127.0.0.1", str(port)
    torch.set_num_threads(1)                          # tiny model: threads only add contention
    dist.init_process_group("gloo", rank=rank, world_size=world)
    try:
        fsdp_mesh = init_device_mesh("cpu", (world,), mesh_dim_names=("shard",))
        hsdp_mesh = init_device_mesh("cpu", (2, world // 2), mesh_dim_names=("replicate", "shard"))
        res = {"fsdp": train(build(fsdp_mesh), "sync")}
        for mode in ("sync", "kolibri", "nosync"):
            res["hsdp_" + mode] = train(build(hsdp_mesh), mode)
        res["dtypes_fsdp"] = dtype_probe(fsdp_mesh)
        hs = build(hsdp_mesh).blocks[0].up.weight
        res["hsdp_placements"] = str(hs.placements)
        if rank == 0:
            torch.save(res, out_path)
    finally:
        dist.destroy_process_group()


def launch(world=4):
    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "fsdp2.pt")
        mp.spawn(_worker, args=(world, free_port(), path), nprocs=world, join=True)
        return torch.load(path, weights_only=False)


def main():
    res = launch(4)
    _, ref = train_reference(steps=3)
    print("dtypes under MixedPrecisionPolicy(bf16, fp32):", res["dtypes_fsdp"])
    print("HSDP placements of a weight:", res["hsdp_placements"])
    for key in ("fsdp", "hsdp_sync", "hsdp_kolibri", "hsdp_nosync"):
        err = max((a - b).abs().max().item() for a, b in zip(res[key], ref))
        print(f"{key:13s} max |param - reference| after 3 steps x 2 micro-steps = {err:.2e}")


if __name__ == "__main__":
    main()
