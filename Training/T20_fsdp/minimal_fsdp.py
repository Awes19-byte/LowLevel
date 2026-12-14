"""Minimal FSDP (ZeRO-3) for the R4 coding drill of Lesson 20 ("FSDP2 & ZeRO").

Per wrapped module (an FSDP "unit"), with FSDP1's FlatParameter design:
  1. Flatten the unit's parameters into ONE padded 1-D buffer. Each rank keeps 1/world of it as
     `self.shard`, the only persistent copy and the only tensor the optimizer sees.
  2. Forward pre-hook: all-gather the shards into the full buffer; the module's weights become views of it.
  3. Forward hook: free the full buffer (reshard_after_forward=True) and put a pre-backward hook on the output.
  4. Pre-backward hook (a tensor hook on the unit's output): re-gather into the SAME storage that autograd
     saved, so the saved weight views see real numbers again.
  5. Backward of the all-gather Function: reduce-scatter the full gradient into this rank's gradient shard
     (averaged over ranks), then free the full buffer again.

CPU + gloo, fp32, blocking collectives. Real FSDP issues the same collectives asynchronously on separate CUDA
streams (that is what lets them overlap with compute) and casts to bf16 before the all-gather.

Demo:  python minimal_fsdp.py        (spawns 2 CPU processes; prints layout, traffic, memory timeline)
"""
import math
import os
import socket
import tempfile

import torch
import torch.distributed as dist
import torch.multiprocessing as mp
import torch.nn.functional as F
from torch import nn


# ----------------------------------------------------------------------------------------------- bookkeeping
class Stats:
    """What one rank did: collectives issued, elements moved, unsharded bytes alive over time."""

    def __init__(self):
        self.ag_calls = self.rs_calls = 0
        self.ag_elems = self.rs_elems = 0          # elements of the FULL buffer per collective
        self.alive = self.peak = 0                 # bytes of unsharded params + held unsharded grads
        self.timeline = []                         # (event, unit, bytes alive after the event)

    def mark(self, event, unit, delta):
        self.alive += delta
        self.peak = max(self.peak, self.alive)
        self.timeline.append((event, unit, self.alive))


# ----------------------------------------------------------------------------------------------- the core
class _AllGather(torch.autograd.Function):
    """forward: my shard -> full flat buffer (all-gather). backward: full grad -> my grad shard (reduce-scatter)."""

    @staticmethod
    def forward(ctx, shard, unit):
        ctx.unit = unit
        return unit._gather_new()

    @staticmethod
    def backward(ctx, grad_full):
        return ctx.unit._reduce_scatter(grad_full), None


class FlatShardUnit:
    def __init__(self, module, name, stats, reshard_after_forward=True):
        self.module, self.name, self.stats = module, name, stats
        self.reshard_after_forward = reshard_after_forward
        self.world, self.rank = dist.get_world_size(), dist.get_rank()
        self.param_names = [n for n, _ in module.named_parameters()]
        params = [p.detach() for _, p in module.named_parameters()]
        self.shapes = [p.shape for p in params]
        self.numels = [p.numel() for p in params]
        self.numel = sum(self.numels)
        self.padded = math.ceil(self.numel / self.world) * self.world   # equal chunks for the collectives
        flat = torch.zeros(self.padded)
        flat[:self.numel] = torch.cat([p.reshape(-1) for p in params])
        dist.broadcast(flat, src=0)                                       # identical start on every rank
        n = self.padded // self.world
        self.shard = nn.Parameter(flat[self.rank * n:(self.rank + 1) * n].clone())
        self.nbytes = self.padded * flat.element_size()
        for pname in self.param_names:                                    # drop the original full parameters
            owner, attr = self._owner(pname)
            del owner._parameters[attr]
            setattr(owner, attr, None)
        self.full, self.freed = None, True
        self.sync_grads, self.grad_acc = True, None                       # no_sync-style accumulation
        module.register_forward_pre_hook(self._pre_forward)
        module.register_forward_hook(self._post_forward)

    def _owner(self, pname):
        *path, attr = pname.split(".")
        mod = self.module
        for p in path:
            mod = getattr(mod, p)
        return mod, attr

    # -- collectives (torch 2.13 names; all_gather_into_tensor / reduce_scatter_tensor are the deprecated ones)
    def _all_gather_into(self, out):
        dist.all_gather_single(out, self.shard.detach())
        self.stats.ag_calls += 1
        self.stats.ag_elems += self.padded

    def _gather_new(self):                                 # runs inside _AllGather.forward
        full = torch.empty(self.padded)
        self._all_gather_into(full)
        self.freed = False
        self.stats.mark("all-gather (forward)", self.name, +self.nbytes)
        return full

    def _reduce_scatter(self, grad_full):                  # runs inside _AllGather.backward
        g = grad_full.contiguous()
        if self.grad_acc is not None:                      # add the earlier, un-synced micro-steps
            g = g + self.grad_acc
        if not self.sync_grads:                            # no_sync: keep the UNSHARDED gradient, skip comm
            if self.grad_acc is None:
                self.stats.mark("hold unsharded grad", self.name, +self.nbytes)
            self.grad_acc = g
            self._free("free after backward")
            return None
        if self.grad_acc is not None:
            self.grad_acc = None
            self.stats.mark("drop unsharded grad", self.name, -self.nbytes)
        out = torch.empty(self.padded // self.world)
        dist.reduce_scatter_single(out, g, op=dist.ReduceOp.SUM)        # gloo: SUM, then average by hand
        self.stats.rs_calls += 1
        self.stats.rs_elems += self.padded
        self._free("free after backward")
        return out / self.world

    def _free(self, event):
        if not self.freed:
            self.full.untyped_storage().resize_(0)         # release the memory, keep the tensor object
            self.freed = True
            self.stats.mark(event, self.name, -self.nbytes)

    # -- hooks
    def _pre_forward(self, module, args):
        self.full = _AllGather.apply(self.shard, self)     # every rank now holds the whole unit
        offset = 0
        for pname, shape, n in zip(self.param_names, self.shapes, self.numels):
            owner, attr = self._owner(pname)
            setattr(owner, attr, self.full[offset:offset + n].view(shape))   # weights = views of the buffer
            offset += n

    def _post_forward(self, module, args, out):
        if out.requires_grad:
            out.register_hook(self._pre_backward)          # fires when d(loss)/d(out) is computed
        if self.reshard_after_forward:
            self._free("free after forward")

    def _pre_backward(self, grad):
        if self.freed:                                     # re-gather into the storage autograd saved
            self.full.untyped_storage().resize_(self.nbytes)
            self._all_gather_into(self.full.data)          # .data: refill without bumping the version counter
            self.freed = False
            self.stats.mark("re-gather (backward)", self.name, +self.nbytes)
        return grad


def gather_full(unit):
    """All-gather a unit's current flat parameters (for checking against a reference)."""
    out = torch.empty(unit.padded)
    dist.all_gather_single(out, unit.shard.detach())
    return out[:unit.numel]


def flat_shard_layout(module, world):
    """FSDP1-style flat sharding: rank -> [(param, start, end, shape)] element ranges it owns.
    Flat chunks cut matrices at arbitrary element offsets (often mid-row). FSDP2 instead gives every rank
    whole rows (dim 0) of every parameter, which is what matrix optimizers such as Muon need."""
    named = [(n, p.shape, p.numel()) for n, p in module.named_parameters()]
    total = sum(k for _, _, k in named)
    chunk = math.ceil(total / world)
    layout, offset = {r: [] for r in range(world)}, 0
    for name, shape, numel in named:
        for r in range(world):
            lo, hi = max(offset, r * chunk), min(offset + numel, (r + 1) * chunk)
            if lo < hi:
                layout[r].append((name, lo - offset, hi - offset, tuple(shape)))
        offset += numel
    return layout


def mid_row_cuts(layout):
    """(rank, param) pairs whose flat slice of a 2-D weight starts or ends inside a row."""
    cuts = []
    for r, pieces in layout.items():
        for name, lo, hi, shape in pieces:
            if len(shape) == 2 and (lo % shape[1] or hi % shape[1]):
                cuts.append((r, name))
    return cuts


# ----------------------------------------------------------------------------------------------- toy model
class Block(nn.Module):
    """Pre-norm residual MLP block: a stand-in for a transformer block."""

    def __init__(self, d, hidden):
        super().__init__()
        self.norm = nn.LayerNorm(d)
        self.up = nn.Linear(d, hidden)
        self.down = nn.Linear(hidden, d)

    def forward(self, x):
        return x + self.down(F.gelu(self.up(self.norm(x))))


class TinyNet(nn.Module):
    def __init__(self, d=12, hidden=20, n_blocks=3, n_out=5):
        super().__init__()
        self.blocks = nn.ModuleList(Block(d, hidden) for _ in range(n_blocks))
        self.head = nn.Linear(d, n_out)

    def forward(self, x):
        for blk in self.blocks:
            x = blk(x)
        return self.head(x)


def wrap(model, stats, reshard_after_forward=True):
    """One unit per block (bottom-up), plus the head. Like FSDP2's root, the head is never resharded after
    forward: backward needs it immediately."""
    units = [FlatShardUnit(b, f"block{i}", stats, reshard_after_forward) for i, b in enumerate(model.blocks)]
    units.append(FlatShardUnit(model.head, "head", stats, reshard_after_forward=False))
    return units


GLOBAL_BATCH = 24


def make_data(step, d=12, n_out=5):
    g = torch.Generator().manual_seed(1000 + step)
    return torch.randn(GLOBAL_BATCH, d, generator=g), torch.randn(GLOBAL_BATCH, n_out, generator=g)


def train_fsdp(steps=4, reshard_after_forward=True, ga=1, sync_every_micro=True, lr=1e-2):
    """Train TinyNet with minimal FSDP. Each rank takes its slice of the global batch, split into `ga`
    micro-batches. Returns (global losses, final full flat params per unit, stats, units)."""
    rank, world = dist.get_rank(), dist.get_world_size()
    torch.manual_seed(0)
    model = TinyNet()
    stats = Stats()
    units = wrap(model, stats, reshard_after_forward)
    opt = torch.optim.AdamW([u.shard for u in units], lr=lr)          # optimizer state is sharded too
    losses = []
    for step in range(steps):
        x, y = make_data(step)
        xs, ys = x.chunk(world)[rank].chunk(ga), y.chunk(world)[rank].chunk(ga)
        total = torch.zeros(())
        for m, (xm, ym) in enumerate(zip(xs, ys)):
            last = m == ga - 1
            for u in units:
                u.sync_grads = sync_every_micro or last
            loss = F.mse_loss(model(xm), ym) / ga
            loss.backward()
            total += loss.detach()
        dist.all_reduce(total)
        losses.append(total.item() / world)
        opt.step()
        opt.zero_grad(set_to_none=True)
    return losses, [gather_full(u) for u in units], stats, units


def train_reference(steps=4, lr=1e-2):
    """Single process, full global batch: what FSDP must reproduce."""
    torch.manual_seed(0)
    model = TinyNet()
    opt = torch.optim.AdamW(model.parameters(), lr=lr)
    losses = []
    for step in range(steps):
        x, y = make_data(step)
        loss = F.mse_loss(model(x), y)
        loss.backward()
        opt.step()
        opt.zero_grad(set_to_none=True)
        losses.append(loss.item())
    mods = list(model.blocks) + [model.head]
    return losses, [torch.cat([p.detach().reshape(-1) for p in m.parameters()]) for m in mods]


# ----------------------------------------------------------------------------------------------- launching
def free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _worker(rank, world, port, out_path, configs):
    os.environ["MASTER_ADDR"], os.environ["MASTER_PORT"] = "127.0.0.1", str(port)
    torch.set_num_threads(1)                          # tiny model: threads only add contention
    dist.init_process_group("gloo", rank=rank, world_size=world)
    try:
        results = {}
        for key, kw in configs.items():
            losses, full, stats, units = train_fsdp(**kw)
            results[key] = dict(losses=losses, full=full, ag_calls=stats.ag_calls, rs_calls=stats.rs_calls,
                                ag_elems=stats.ag_elems, rs_elems=stats.rs_elems, peak=stats.peak,
                                timeline=stats.timeline, padded=[u.padded for u in units],
                                nbytes=[u.nbytes for u in units])
        if rank == 0:
            torch.save(results, out_path)
    finally:
        dist.destroy_process_group()


def launch(world, configs, out_path):
    mp.spawn(_worker, args=(world, free_port(), out_path, configs), nprocs=world, join=True)
    return torch.load(out_path, weights_only=False)


def main():
    world, steps = 2, 4
    print("FSDP1-style flat layout of one Block over 3 ranks (matrices are cut mid-row):")
    for r, pieces in flat_shard_layout(Block(12, 20), 3).items():
        print(f"  rank {r}: " + ", ".join(f"{n}[{lo}:{hi}]" for n, lo, hi, _ in pieces))
    with tempfile.TemporaryDirectory() as tmp:
        res = launch(world, {"zero3": dict(steps=steps), "zero2": dict(steps=steps, reshard_after_forward=False)},
                     os.path.join(tmp, "res.pt"))
    ref_losses, ref_full = train_reference(steps)
    for key in ("zero3", "zero2"):
        r = res[key]
        err = max((a - b).abs().max().item() for a, b in zip(r["full"], ref_full))
        print(f"\n[{key}] losses {['%.5f' % v for v in r['losses']]}")
        print(f"        reference {['%.5f' % v for v in ref_losses]}   max |param diff| = {err:.2e}")
        print(f"        per step: {r['ag_calls'] // steps} all-gathers ({r['ag_elems'] // steps} elems), "
              f"{r['rs_calls'] // steps} reduce-scatters ({r['rs_elems'] // steps} elems); "
              f"peak unsharded = {r['peak']} B")
    print("\nUnsharded bytes alive during step 1 (zero3, rank 0):")
    tl = res["zero3"]["timeline"]
    per_step = len(tl) // steps
    for ev, unit, alive in tl[:per_step]:
        print(f"  {ev:24s} {unit:7s} -> {alive:6d} B")


if __name__ == "__main__":
    main()
