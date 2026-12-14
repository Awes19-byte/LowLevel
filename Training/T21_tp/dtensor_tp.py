"""The same idea with PyTorch's DTensor API: a TorchTitan-style TP + SP plan and loss parallelism.

Runs on CPU processes with gloo (PyTorch 2.13). Compares loss and gradients with an unsharded copy and
counts the collectives DTensor emits with CommDebugMode.

    python dtensor_tp.py
"""
import copy
import os
import sys

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.tensor import Replicate, Shard, distribute_tensor
from torch.distributed.tensor.debug import CommDebugMode
from torch.distributed.tensor.parallel import (ColwiseParallel, PrepareModuleInput, RowwiseParallel,
                                               SequenceParallel, loss_parallel, parallelize_module)

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from dist_utils import launch       # noqa: E402

V, H, FFN, B, S = 64, 16, 32, 2, 8  # vocab, hidden, MLP width, batch, sequence (divisible by tp = 2 or 4)


class MLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.w1, self.w3 = nn.Linear(H, FFN, bias=False), nn.Linear(H, FFN, bias=False)
        self.w2 = nn.Linear(FFN, H, bias=False)

    def forward(self, x):
        return self.w2(F.silu(self.w1(x)) * self.w3(x))


class Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.norm, self.mlp = nn.RMSNorm(H), MLP()

    def forward(self, x):
        return x + self.mlp(self.norm(x))


class Tiny(nn.Module):
    def __init__(self):
        super().__init__()
        self.emb, self.layers = nn.Embedding(V, H), nn.ModuleList([Block(), Block()])
        self.norm, self.output = nn.RMSNorm(H), nn.Linear(H, V, bias=False)

    def forward(self, tok):
        x = self.emb(tok)
        for blk in self.layers:
            x = blk(x)
        return self.output(self.norm(x))


BLOCK_PLAN = {                                          # same shape as TorchTitan's Llama plan
    "norm": SequenceParallel(),                         # RMSNorm on s/tp tokens
    "mlp": PrepareModuleInput(input_layouts=(Shard(1),), desired_input_layouts=(Replicate(),)),  # all-gather
    "mlp.w1": ColwiseParallel(),                        # weight Shard(0): output features split
    "mlp.w3": ColwiseParallel(),
    "mlp.w2": RowwiseParallel(output_layouts=Shard(1)),  # weight Shard(1); Partial -> Shard(1) = reduce-scatter
}
TOP_PLAN = {
    "emb": RowwiseParallel(input_layouts=Replicate(), output_layouts=Shard(1)),   # vocab-parallel embedding
    "norm": SequenceParallel(),
    "output": ColwiseParallel(input_layouts=Shard(1), use_local_output=False),     # logits stay Shard(-1)
}


def _counts(mode):
    return {str(k).split(".")[-1]: v for k, v in mode.get_comm_counts().items()}


def check(rank, world):
    mesh = init_device_mesh("cpu", (world,), mesh_dim_names=("tp",))
    torch.manual_seed(0)
    ref = Tiny()
    model = copy.deepcopy(ref)
    for blk in model.layers:
        parallelize_module(blk, mesh, BLOCK_PLAN)
    parallelize_module(model, mesh, TOP_PLAN)
    tok, labels = torch.randint(0, V, (B, S)), torch.randint(0, V, (B, S))

    res = {"w1_placement": str(model.layers[0].mlp.w1.weight.placements),
           "w2_placement": str(model.layers[0].mlp.w2.weight.placements),
           "w1_local_shape": tuple(model.layers[0].mlp.w1.weight.to_local().shape)}
    with CommDebugMode() as fwd:
        logits = model(tok)
    res["logits_placement"] = str(logits.placements)
    with loss_parallel():                                # cross-entropy on vocab shards, never gathers logits
        with CommDebugMode() as lossm:
            loss = F.cross_entropy(logits.flatten(0, 1), labels.flatten(0, 1))
        with CommDebugMode() as bwd:
            loss.backward()                              # backward must run inside loss_parallel too
    res["fwd_comms"], res["loss_comms"], res["bwd_comms"] = _counts(fwd), _counts(lossm), _counts(bwd)
    # a replicated norm weight used on a token shard: its grad is left Partial and reduced lazily
    res["norm_grad_placement"] = str(model.layers[0].norm.weight.grad.placements)

    ref_loss = F.cross_entropy(ref(tok).flatten(0, 1), labels.flatten(0, 1))
    ref_loss.backward()
    res["loss_err"] = abs(loss.item() - ref_loss.item())
    worst = 0.0
    for (name, p), (_, q) in zip(model.named_parameters(), ref.named_parameters()):
        g = p.grad.full_tensor() if hasattr(p.grad, "full_tensor") else p.grad
        worst = max(worst, float((g - q.grad).abs().max()))
    res["grad_err"] = worst

    # redistribute = "change the seating"; each transition is one collective
    t = distribute_tensor(torch.arange(16.0).reshape(4, 4), mesh, [Shard(0)])
    with CommDebugMode() as m:
        t.redistribute(mesh, [Replicate()])              # Shard -> Replicate: all-gather
        t.redistribute(mesh, [Shard(1)])                 # Shard(0) -> Shard(1): all-to-all (gloo: AG + chunk)
    res["redistribute_comms"] = _counts(m)
    return res


def run(world):
    return launch(check, world)


if __name__ == "__main__":
    for world in (2, 4):
        r = run(world)[0]
        print(f"world={world}: |loss - ref| = {r['loss_err']:.1e}, max |grad - ref| = {r['grad_err']:.1e}")
        print(f"  w1 {r['w1_placement']} local {r['w1_local_shape']}, w2 {r['w2_placement']}, "
              f"logits {r['logits_placement']}")
        print(f"  forward comms {r['fwd_comms']}")
        print(f"  loss_parallel cross-entropy comms {r['loss_comms']}")
        print(f"  backward comms {r['bwd_comms']}; RMSNorm weight grad {r['norm_grad_placement']}")
        print(f"  redistribute comms {r['redistribute_comms']}")
