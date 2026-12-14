"""The three checkpointing experiments of Lesson 30, as rank functions for ckpt_lib.run_ranks.

  1. reshard   save a sharded checkpoint on 2 ranks (FSDP2), load it on 4 ranks as FSDP-4 and as HSDP 2x2
  2. async     dcp.async_save on its own gloo group: how long training is blocked vs how long the write takes,
               and proof that the checkpoint holds the state at save time while training keeps changing it
  3. resume    bitwise resume across a real process restart, plus negative controls that forget one piece
               of state (RNG, data cursor, LR scheduler, router bias) and must FAIL
  4. sdc       cross-replica fingerprints on HSDP 2x2 catch a single 1-ulp flip on one replica

Run:  python experiments.py          (prints a short report; the tests assert the same things)
"""
import os
import sys
import tempfile
import time

import torch
import torch.distributed as dist
import torch.distributed.checkpoint as dcp
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.tensor import Shard, distribute_tensor

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ckpt_lib import ALL_PARTS, build, full_optim, full_params, run_ranks, train   # noqa: E402


# ---------------------------------------------------------------- 1. resharding on load
def save_two(rank, world, ckpt):
    app = build((world,))
    torch.manual_seed(1234 + rank)
    train(app, 3)
    dcp.save({"app": app}, checkpoint_id=ckpt)               # every rank writes its shard + .metadata
    ref = {"params": full_params(app.model), "optim": full_optim(app.opt), "step": app.step}
    app.model.eval()                                         # dropout off: compare layouts, not RNG
    ref["next_losses"] = train(app, 2)                       # how the 2-rank run continues
    ref["next_params"] = full_params(app.model)
    return ref


def load_four(rank, world, ckpt):
    out = {}
    for name, shape in (("fsdp4", (4,)), ("hsdp2x2", (2, 2))):
        app = build(shape, seed=99, keep=("sched", "loader", "bias"))   # no RNG: the world size changed
        dcp.load({"app": app}, checkpoint_id=ckpt)           # reads only the byte ranges this rank owns
        p = app.model.up
        out[name] = {"params": full_params(app.model), "optim": full_optim(app.opt), "step": app.step,
                     "placements": str(p.placements), "local_rows": p.to_local().shape[0]}
        app.model.eval()
        out[name]["next_losses"] = train(app, 2)             # continue on the new layout
        out[name]["next_params"] = full_params(app.model)
    return out


# ---------------------------------------------------------------- 2. asynchronous save
def async_save_check(rank, world, ckpt, mb=32):
    app = build((world,))
    torch.manual_seed(1234 + rank)
    train(app, 2)
    ckpt_pg = dist.new_group(backend="gloo")                 # separate group: no collective deadlock
    ref = full_params(app.model)
    t0 = time.perf_counter()
    fut = dcp.async_save({"app": app}, checkpoint_id=ckpt, process_group=ckpt_pg)
    t_block = time.perf_counter() - t0                       # training was blocked only this long
    train(app, 2)                                            # keep training while the thread writes
    fut.result()                                             # one checkpoint in flight: wait before the next
    app2 = build((world,), seed=99)
    dcp.load({"app": app2}, checkpoint_id=ckpt)
    got = full_params(app2.model)
    snapshot_ok = all(torch.equal(ref[k], got[k]) for k in ref)

    # timing on a bigger sharded tensor (mb MiB per rank) so the two phases are measurable
    mesh = init_device_mesh("cpu", (world,))
    big = distribute_tensor(torch.randn(world * mb * 2 ** 18), mesh, [Shard(0)])
    t0 = time.perf_counter()
    fut = dcp.async_save({"big": big}, checkpoint_id=ckpt + "_big", process_group=ckpt_pg)
    t_block_big = time.perf_counter() - t0
    fut.result()
    t_total_big = time.perf_counter() - t0
    return {"snapshot_ok": snapshot_ok, "t_block": t_block, "t_block_big": t_block_big,
            "t_total_big": t_total_big, "mb_per_rank": mb}


def gpu_stager_check(rank, world, ckpt):
    """PyTorch 2.9+ path on a real GPU: DefaultStager backgrounds even the D2H copy into pinned memory.
    Contract: wait for staging_completion before optimizer.step() changes the weights."""
    from torch.distributed.checkpoint.staging import DefaultStager
    torch.manual_seed(0)
    model = torch.nn.Sequential(torch.nn.Linear(1024, 4096), torch.nn.GELU(), torch.nn.Linear(4096, 1024)).cuda()
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    x = torch.randn(256, 1024, device="cuda")
    model(x).square().mean().backward(); opt.step(); opt.zero_grad()            # optimizer state exists now
    ref = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    stager = DefaultStager()                       # pinned + shared memory, async staging, non_blocking copies
    t0 = time.perf_counter()
    resp = dcp.async_save({"model": model.state_dict(), "optim": opt.state_dict()},
                          checkpoint_id=ckpt, async_stager=stager)
    t_return = time.perf_counter() - t0
    model(x).square().mean().backward()            # forward/backward may overlap the D2H copy
    resp.staging_completion.result()               # ...but the optimizer may not touch the weights before this
    t_staged = time.perf_counter() - t0
    opt.step(); opt.zero_grad()
    resp.upload_completion.result()                # one checkpoint in flight
    t_done = time.perf_counter() - t0
    stager.close()
    fresh = {"model": {k: torch.zeros_like(v) for k, v in model.state_dict().items()}}
    dcp.load(fresh, checkpoint_id=ckpt)            # load just the model part, in place
    ok = all(torch.equal(ref[k], fresh["model"][k].cpu()) for k in ref)
    moved = any(not torch.equal(ref[k], v.detach().cpu()) for k, v in model.state_dict().items())
    return {"snapshot_ok": ok, "weights_moved_after": moved, "t_return": t_return,
            "t_staged": t_staged, "t_done": t_done, "type": type(resp).__name__}


# ---------------------------------------------------------------- 3. bitwise resume
def resume_phase1(rank, world, ckpt):
    app = build((world,))
    torch.manual_seed(1234 + rank)                           # per-rank dropout streams
    losses_a = train(app, 6)                                 # run A: 6 steps straight
    params_a = full_params(app.model)
    app = build((world,))
    torch.manual_seed(1234 + rank)
    train(app, 3)                                            # run B: 3 steps, then save and "crash"
    dcp.save({"app": app}, checkpoint_id=ckpt)
    return {"losses_a": losses_a, "params_a": params_a}


def resume_phase2(rank, world, ckpt, variants):
    out = {}
    for v in variants:                                       # "full" or the name of the part to forget
        keep = ALL_PARTS if v == "full" else tuple(p for p in ALL_PARTS if p != v)
        app = build((world,), seed=99, keep=keep)            # different init: state must come from disk
        torch.manual_seed(999)                               # a fresh process has some other RNG state
        dcp.load({"app": app}, checkpoint_id=ckpt)
        out[v] = {"losses": train(app, 3), "params": full_params(app.model), "step": app.step}
    return out


def bitwise_equal(a, b):
    return all(torch.equal(x, y) for x, y in zip(a["losses"], b["losses"])) and \
        all(torch.equal(a["params"][k], b["params"][k]) for k in a["params"])


def run_resume(variants=("full",) + ALL_PARTS):
    with tempfile.TemporaryDirectory() as d:
        ckpt = os.path.join(d, "step3")
        p1 = run_ranks(resume_phase1, 2, ckpt)               # processes exit here: a real restart
        p2 = run_ranks(resume_phase2, 2, ckpt, variants)
    ref = {"losses": p1[0]["losses_a"][6:], "params": p1[0]["params_a"]}   # steps 4..6 of run A
    return {v: bitwise_equal(ref, p2[0][v]) for v in variants}, p2[0]


# ---------------------------------------------------------------- 4. SDC tripwire (cross-replica fingerprints)
def sdc_check(rank, world):
    """HSDP 2x2: replicas {0,2} and {1,3} hold the same shards. Flip one mantissa bit on rank 3."""
    from sdc import odd_replicas
    app = build((2, 2))
    torch.manual_seed(1234)                                  # same dropout on all ranks: replicas stay equal
    train(app, 2)
    mesh = app.model.up.device_mesh
    rep = mesh.get_group("replicate")
    params = list(app.model.parameters())
    clean = odd_replicas(params, rep)
    if rank == 3:                                            # a "mercurial core" flips 1 ulp in one weight
        with torch.no_grad():
            loc = app.model.up.to_local()
            loc.view(-1)[5] = torch.nextafter(loc.view(-1)[5], torch.tensor(float("inf")))
    dirty = odd_replicas(params, rep)
    return {"clean": clean, "dirty": dirty, "replicate_ranks": dist.get_process_group_ranks(rep)}


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as d:
        ck = os.path.join(d, "ckpt")
        two = run_ranks(save_two, 2, ck)[0]
        four = run_ranks(load_four, 4, ck)[0]
        for name, r in four.items():
            same = all(torch.equal(two["params"][k], r["params"][k]) for k in r["params"])
            print(f"reshard 2 -> {name:8s} placements={r['placements']:28s} rows/rank={r['local_rows']}  "
                  f"params bitwise equal: {same}")
        a = run_ranks(async_save_check, 2, os.path.join(d, "async"))[0]
        print(f"async_save: snapshot intact while training continued: {a['snapshot_ok']}; "
              f"{a['mb_per_rank']} MiB/rank blocked {a['t_block_big']*1e3:.1f} ms of {a['t_total_big']*1e3:.1f} ms")
    res, _ = run_resume()
    print("bitwise resume (full state):", res["full"])
    for part in ALL_PARTS:
        print(f"  forget {part:6s} -> bitwise equal: {res[part]}   (must be False)")
    sdc = run_ranks(sdc_check, 4)
    print(f"SDC tripwire (HSDP 2x2, 1 ulp flipped on rank 3): clean={sdc[0]['clean']} "
          f"suspects in replicate group {sdc[1]['replicate_ranks']}: {sdc[1]['dirty']}")
