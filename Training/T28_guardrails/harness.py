"""T28 guardrails: a tiny harness for numerics and distributed-equivalence tests.

Everything runs on CPU processes with the gloo backend, so no GPU and no cluster are
needed. Verified with torch 2.13 (CPU gloo). Used by test_t28_equivalence.py.
"""
import os
import socket

import torch
import torch.distributed as dist
import torch.multiprocessing as mp
import torch.nn as nn
import torch.nn.functional as F
from torch.distributed.fsdp import FSDPModule
from torch.distributed.tensor import DTensor

IGNORE = -100


# ------------------------------------------------------------------ spawning
def free_port() -> int:
    """Bind to port 0 so parallel test runs never collide on MASTER_PORT."""
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _worker(rank, world, port, fn, args):
    os.environ["MASTER_ADDR"], os.environ["MASTER_PORT"] = "127.0.0.1", str(port)
    torch.set_num_threads(1)            # fixed thread count -> fixed CPU reduction order
    dist.init_process_group("gloo", rank=rank, world_size=world)
    try:
        fn(rank, world, *args)
    finally:
        dist.destroy_process_group()


def spawn(fn, world, *args):
    """Run fn(rank, world, *args) on `world` CPU processes; child exceptions re-raise here."""
    mp.spawn(_worker, args=(world, free_port(), fn, args), nprocs=world, join=True)


# ------------------------------------------------------------------ helpers
def full(t):
    """Materialise a (possibly sharded) DTensor as a plain tensor."""
    return t.full_tensor() if isinstance(t, DTensor) else t


def rel_err(a, b) -> float:
    """Relative L2 error ||a - b|| / ||b|| in fp64."""
    a, b = full(a).double(), full(b).double()
    return ((a - b).norm() / b.norm().clamp_min(1e-30)).item()


def fsdp_sum_grads(model: nn.Module) -> None:
    """Loss already divided by the GLOBAL token count -> FSDP must SUM, not average.
    The setter is per FSDP module and does NOT recurse (root-only leaves children at 1/DP).
    factor 1.0 selects PREMUL_SUM, which gloo rejects, so force a plain SUM on CPU."""
    for m in model.modules():
        if isinstance(m, FSDPModule):
            m.set_gradient_divide_factor(1.0)
            if dist.get_backend() == "gloo":
                m.set_force_sum_reduction_for_comms(True)


def within_naive_error(out, ref, naive, factor=2.0, floor=1e-6) -> bool:
    """FlashAttention's rule: the new kernel's max error vs an fp32/fp64 reference must be
    at most `factor` x the error of a straightforward implementation in the SAME precision.
    The tolerance then scales with the problem instead of being a magic number."""
    err = (out.double() - ref.double()).abs().max().item()
    base = (naive.double() - ref.double()).abs().max().item()
    return err <= factor * base + floor


@torch.no_grad()
def first_divergent_layer(model_a, model_b, x, rtol=1e-2):
    """Run the same input through two models with the same module names (e.g. BF16 vs FP8,
    eager vs compiled) and return (name, rel_err) of the first leaf module whose output
    differs by more than rtol, plus the full per-layer error list. Forward hooks only."""
    outs = {"a": {}, "b": {}}

    def hook(tag, name):
        def f(_mod, _inp, out):
            if torch.is_tensor(out):
                outs[tag][name] = out.detach().float().clone()
        return f

    handles = []
    for tag, model in (("a", model_a), ("b", model_b)):
        for name, mod in model.named_modules():
            if name and not list(mod.children()):          # leaf modules, in call order
                handles.append(mod.register_forward_hook(hook(tag, name)))
    try:
        model_a(x)
        model_b(x)
    finally:
        for h in handles:
            h.remove()
    errs = [(n, rel_err(outs["b"][n], outs["a"][n])) for n in outs["a"] if n in outs["b"]]
    first = next(((n, e) for n, e in errs if e > rtol), None)
    return first, errs


# ------------------------------------------------------------------ toy models
class MLP(nn.Module):
    def __init__(self, d=16, h=64):
        super().__init__()
        self.norm = nn.LayerNorm(d)              # replicated under TP
        self.w1 = nn.Linear(d, h, bias=False)    # column-parallel
        self.w2 = nn.Linear(h, d, bias=False)    # row-parallel: partial sums all-reduced

    def forward(self, x):
        return self.w2(F.gelu(self.w1(self.norm(x))))


class TinyLM(nn.Module):
    def __init__(self, vocab=32, d=16):
        super().__init__()
        self.emb, self.mlp = nn.Embedding(vocab, d), MLP(d)
        self.head = nn.Linear(d, vocab, bias=False)

    def forward(self, tok):
        return self.head(self.mlp(self.emb(tok)))
