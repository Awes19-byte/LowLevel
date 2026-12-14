"""Checkpointing toolkit for Lesson 30 (CPU + gloo, so it runs on any laptop).

What is here
  TinyMoELM   a tiny language model with dropout (so RNG state matters) and an EQB-style router bias:
              a buffer that is NOT trained by gradients but updated from global token counts after every
              optimizer step, like Kolibri's `moe.router.expert_bias`. Forget to save it and the resumed run
              routes tokens differently.
  StepLoader  the global batch is a pure function of (seed, micro-step). Each rank takes rows rank::world.
              Its whole state is two integers, and it is independent of the world size (elastic-safe).
  AppState    a DCP `Stateful` holding everything an exact resume needs: model, optimizer, LR scheduler,
              data cursor, per-rank RNG states, step counter. `keep=` drops parts on purpose (negative tests).
  run_ranks   spawn N gloo processes on a free port and collect what each rank returns.
"""
import os
import socket
import tempfile

import torch
import torch.distributed as dist
import torch.multiprocessing as mp
import torch.nn as nn
import torch.nn.functional as F
from torch.distributed.checkpoint.state_dict import StateDictOptions, get_state_dict, set_state_dict
from torch.distributed.checkpoint.stateful import Stateful
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.fsdp import fully_shard

VOCAB, D, E, K, SEQ, GBS = 64, 32, 8, 2, 16, 8      # E = 8 experts, top-2; global batch 8 sequences
ALL_PARTS = ("sched", "loader", "rng", "bias")


class TinyMoELM(nn.Module):
    def __init__(self):
        super().__init__()
        self.emb = nn.Embedding(VOCAB, D)
        self.router = nn.Linear(D, E, bias=False)
        self.up = nn.Parameter(torch.randn(E, D, 2 * D) * D ** -0.5)      # experts stacked on dim 0
        self.down = nn.Parameter(torch.randn(E, 2 * D, D) * (2 * D) ** -0.5)
        self.head = nn.Linear(D, VOCAB, bias=False)
        self.register_buffer("expert_bias", torch.zeros(E))              # balancing state, no gradient

    def forward(self, tok):
        x = F.dropout(self.emb(tok), 0.1, self.training)                 # consumes the CPU RNG stream
        s = torch.sigmoid(self.router(x))                                  # [B, S, E]
        idx = (s + self.expert_bias).topk(K, dim=-1).indices              # the bias changes selection only
        h = torch.einsum("bsd,edf->bsef", x, self.up)                      # all experts (tiny E): dense
        y = torch.einsum("bsef,efd->bsed", F.silu(h), self.down)          # [B, S, E, D]
        gate = s.gather(-1, idx).unsqueeze(-1)                             # [B, S, K, 1]
        y = (y.gather(2, idx.unsqueeze(-1).expand(*idx.shape, D)) * gate).sum(2)
        return self.head(x + y), idx


class StepLoader(Stateful):
    """Micro-batch m of the run = rows rank::world of a global batch drawn from seed*1_000_003 + m."""

    def __init__(self, seed, rank, world, gbs=GBS):
        self.seed, self.rank, self.world, self.gbs, self.micro = seed, rank, world, gbs, 0

    def next(self):
        g = torch.Generator().manual_seed(self.seed * 1_000_003 + self.micro)
        tok = torch.randint(0, VOCAB, (self.gbs, SEQ + 1), generator=g)[self.rank::self.world]
        self.micro += 1
        return tok[:, :-1], tok[:, 1:]

    def state_dict(self):
        return {"seed": self.seed, "micro": self.micro}

    def load_state_dict(self, sd):
        self.seed, self.micro = int(sd["seed"]), int(sd["micro"])


def rng_snapshot():
    """Every rank's CPU (+CUDA) RNG state, gathered so the list is identical on all ranks.
    A replicated value: DCP's planner dedups it and writes one copy."""
    mine = {"cpu": torch.get_rng_state()}
    if torch.cuda.is_available():
        mine["cuda"] = torch.cuda.get_rng_state()
    allr = [None] * dist.get_world_size()
    dist.all_gather_object(allr, mine)
    return allr


class AppState(Stateful):
    def __init__(self, model, opt, sched, loader, keep=ALL_PARTS):
        self.model, self.opt, self.sched, self.loader, self.keep, self.step = model, opt, sched, loader, keep, 0

    def state_dict(self):
        msd, osd = get_state_dict(self.model, self.opt)                  # sharded DTensors, canonical names
        if "bias" not in self.keep:                                       # what register_buffer(...,
            msd.pop("expert_bias")                                        #   persistent=False) would do
        sd = {"model": msd, "optim": osd, "step": self.step}
        if "sched" in self.keep:
            sd["sched"] = self.sched.state_dict()
        if "loader" in self.keep:
            sd["loader"] = self.loader.state_dict()
        if "rng" in self.keep:
            sd["rng"] = rng_snapshot()
        return sd

    def load_state_dict(self, sd):
        # NB: dcp.load has ALREADY copied the values in place into the tensors state_dict() returned
        set_state_dict(self.model, self.opt, model_state_dict=sd["model"], optim_state_dict=sd["optim"],
                       options=StateDictOptions(strict="bias" in self.keep))
        self.step = int(sd["step"])
        if "sched" in self.keep:
            self.sched.load_state_dict(sd["sched"])
        if "loader" in self.keep:
            self.loader.load_state_dict(sd["loader"])
        if "rng" in self.keep:
            st = sd["rng"][dist.get_rank()]
            torch.set_rng_state(st["cpu"])
            if "cuda" in st and torch.cuda.is_available():
                torch.cuda.set_rng_state(st["cuda"])


def build(mesh_shape, seed=0, data_seed=7, keep=ALL_PARTS):
    """FSDP2 (1-D mesh) or HSDP (2-D mesh) model + AdamW + warmup scheduler + loader, wrapped in AppState."""
    torch.manual_seed(seed)
    model = TinyMoELM()
    names = ("shard",) if len(mesh_shape) == 1 else ("replicate", "shard")
    mesh = init_device_mesh("cpu", mesh_shape, mesh_dim_names=names)
    fully_shard(model, mesh=mesh)                                         # experts sharded on dim 0
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=0.1)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / 10))   # 10-step warmup
    loader = StepLoader(data_seed, dist.get_rank(), dist.get_world_size())
    return AppState(model, opt, sched, loader, keep)


def train(app, steps, ga=2):
    """`steps` optimizer steps of `ga` micro-batches. Returns the per-micro-batch losses."""
    losses = []
    for _ in range(steps):
        counts = torch.zeros(E)
        for _ in range(ga):
            x, y = app.loader.next()
            logits, idx = app.model(x)
            loss = F.cross_entropy(logits.flatten(0, 1), y.flatten()) / ga
            loss.backward()
            counts += torch.bincount(idx.flatten(), minlength=E).float()
            losses.append(loss.detach().clone())
        torch.nn.utils.clip_grad_norm_(app.model.parameters(), 1.0)
        app.opt.step()
        app.sched.step()
        app.opt.zero_grad(set_to_none=True)
        dist.all_reduce(counts)                                           # global token counts per expert
        with torch.no_grad():                                             # sign rule: push load to the mean
            app.model.expert_bias += 1e-2 * torch.sign(counts.mean() - counts)
        app.step += 1
    return losses


def full_params(model):
    """Unsharded copies of every parameter and buffer (for bitwise comparisons)."""
    out = {n: p.full_tensor().detach().clone() for n, p in model.named_parameters()}
    out["expert_bias"] = model.expert_bias.detach().clone()
    return out


def full_optim(opt):
    """Unsharded Adam moments, in parameter order."""
    res = []
    for group in opt.param_groups:
        for p in group["params"]:
            st = opt.state[p]
            res.append((st["exp_avg"].full_tensor().clone(), st["exp_avg_sq"].full_tensor().clone()))
    return res


def free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _entry(rank, world, port, fn, args, out_dir, backend):
    os.environ["MASTER_ADDR"], os.environ["MASTER_PORT"] = "127.0.0.1", str(port)
    torch.set_num_threads(1)
    dist.init_process_group(backend, rank=rank, world_size=world)
    try:
        res = fn(rank, world, *args)
        torch.save(res, os.path.join(out_dir, f"rank{rank}.pt"))
    finally:
        dist.barrier()
        dist.destroy_process_group()


def run_ranks(fn, world, *args, backend="gloo"):
    """Run fn(rank, world, *args) on `world` fresh processes (a real restart: new PIDs, new PG)."""
    with tempfile.TemporaryDirectory() as out_dir:
        mp.spawn(_entry, args=(world, free_port(), fn, args, out_dir, backend), nprocs=world, join=True)
        return [torch.load(os.path.join(out_dir, f"rank{r}.pt"), weights_only=False) for r in range(world)]
