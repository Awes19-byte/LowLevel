"""meta_init.py - meta-device initialisation and deferred materialisation (the TorchTitan pattern).

  1. with torch.device("meta"): build the model      -> shapes and dtypes only, zero bytes
  2. apply parallelism (fully_shard)                   -> parameters become meta DTensors (local shards)
  3. model.to_empty(device=...)                        -> allocate ONLY the local shards, uninitialised
  4. with torch.no_grad(): model.init_weights()        -> fill them; re-create buffers such as RoPE tables

Demos:
  kolibri_skeleton()  builds a Kolibri-1-shaped skeleton (50 layers, 384 experts stored as stacked
                      tensors) on meta: exactly 78,103,074,560 parameters, 0 bytes allocated, 312 GB if fp32.
  meta_matches_eager  meta -> to_empty -> init_weights gives the same weights as an eager build.
  fsdp_meta (gloo, 2 CPU ranks)  each rank allocates only its half; shows the RNG pitfall (on CPU, DTensor
                      has no RNG tracker, so every rank draws the same numbers for its shard) and a fix that
                      draws each full parameter from a seeded generator, one parameter at a time, and keeps
                      only the local slice.

Usage:  python meta_init.py
"""
from __future__ import annotations

import os
import socket
import time

import torch
import torch.nn as nn


class Block(nn.Module):
    def __init__(self, d, ffn):
        super().__init__()
        self.norm = nn.RMSNorm(d)
        self.qkv = nn.Linear(d, 3 * d, bias=False)
        self.o = nn.Linear(d, d, bias=False)
        self.up = nn.Linear(d, ffn, bias=False)
        self.down = nn.Linear(ffn, d, bias=False)


class TinyLM(nn.Module):
    def __init__(self, vocab=64, d=32, layers=2, ffn=64, seq=16):
        super().__init__()
        self.emb = nn.Embedding(vocab, d)
        self.blocks = nn.ModuleList(Block(d, ffn) for _ in range(layers))
        self.head = nn.Linear(d, vocab, bias=False)
        self.d, self.seq = d, seq
        self.register_buffer("rope", self._rope(), persistent=False)   # not in the checkpoint

    def _rope(self):
        inv = 1.0 / (10000 ** (torch.arange(0, self.d, 2, dtype=torch.float32) / self.d))
        return torch.outer(torch.arange(self.seq, dtype=torch.float32), inv)

    @torch.no_grad()
    def init_weights(self):
        """Called after to_empty: every parameter AND buffer must be (re)written here."""
        for name, p in self.named_parameters():
            if p.ndim == 1:
                nn.init.ones_(p)
            else:
                nn.init.trunc_normal_(p, std=0.02)
        self.rope.copy_(self._rope().to(self.rope.device))


def meta_matches_eager(seed=0):
    eager = TinyLM()                               # the constructor's default init consumes RNG ...
    torch.manual_seed(seed)                        # ... so seed right before init_weights, in both paths
    eager.init_weights()
    with torch.device("meta"):
        lazy = TinyLM()
    assert all(p.is_meta for p in lazy.parameters()) and lazy.rope.is_meta
    lazy.to_empty(device="cpu")                    # storage now exists but holds garbage
    torch.manual_seed(seed)
    lazy.init_weights()
    a, b = eager.state_dict(), lazy.state_dict()
    same = all(torch.equal(a[k], b[k]) for k in a) and torch.equal(eager.rope, lazy.rope)
    return same


class KolibriSkeleton(nn.Module):
    """Kolibri-1 shapes (official config): 50 layers, d 2,560, 48 q / 4 kv heads of 128, 384 routed experts of
    width 512 + 1 shared, router with bias, 4 sandwich norms + q/k norms, untied 128k embeddings.
    Experts are stacked (n, w, d) tensors as in grouped-GEMM implementations."""

    def __init__(self, L=50, d=2560, nq=48, nkv=4, dh=128, n=384, w=512, vocab=128000):
        super().__init__()
        P = lambda *s: nn.Parameter(torch.empty(*s))   # noqa: E731
        self.emb = P(vocab, d)
        self.layers = nn.ModuleList()
        for _ in range(L):
            m = nn.Module()
            m.wq, m.wk, m.wv, m.wo = P(nq * dh, d), P(nkv * dh, d), P(nkv * dh, d), P(d, nq * dh)
            m.w1, m.w3, m.w2 = P(n, w, d), P(n, w, d), P(n, d, w)              # routed experts
            m.s1, m.s3, m.s2 = P(w, d), P(w, d), P(d, w)                       # shared expert
            m.router, m.router_bias = P(n, d), P(n)
            m.norms, m.qk_norm = P(4, d), P(2, dh)
            self.layers.append(m)
        self.final_norm, self.head = P(d), P(vocab, d)


def kolibri_skeleton():
    before = torch.cuda.memory_allocated() if torch.cuda.is_available() else 0
    t0 = time.perf_counter()
    with torch.device("meta"):
        m = KolibriSkeleton()
    dt = time.perf_counter() - t0
    n = sum(p.numel() for p in m.parameters())
    after = torch.cuda.memory_allocated() if torch.cuda.is_available() else 0
    return dict(params=n, fp32_GB=n * 4 / 1e9, bytes_allocated=after - before, seconds=dt,
                per_gpu_shard_params_128way=n / 128)


# ----------------------------------------------------------------------------- FSDP2 on meta, 2 CPU ranks
def _free_port():
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    port = s.getsockname()[1]
    s.close()
    return port


def init_sharded_exact(model, seed):
    """Shard-correct init without a DTensor RNG tracker: draw each FULL parameter from its own seeded generator
    (peak extra memory = the largest single parameter, not the model), keep the local Shard(0) slice."""
    import torch.distributed as dist
    rank, world = dist.get_rank(), dist.get_world_size()
    with torch.no_grad():
        for i, (name, p) in enumerate(model.named_parameters()):
            g = torch.Generator().manual_seed(seed * 1000 + i)
            full = torch.ones(p.shape) if p.ndim == 1 else torch.randn(p.shape, generator=g) * 0.02
            p.to_local().copy_(full.chunk(world, dim=0)[rank])


def reference_init(model, seed):
    with torch.no_grad():
        for i, (name, p) in enumerate(model.named_parameters()):
            g = torch.Generator().manual_seed(seed * 1000 + i)
            p.copy_(torch.ones(p.shape) if p.ndim == 1 else torch.randn(p.shape, generator=g) * 0.02)


def _worker(rank, world, port, q):
    import warnings
    warnings.filterwarnings("ignore")
    import torch.distributed as dist
    from torch.distributed.device_mesh import init_device_mesh
    from torch.distributed.fsdp import fully_shard
    os.environ["MASTER_ADDR"], os.environ["MASTER_PORT"] = "127.0.0.1", str(port)
    torch.set_num_threads(1)
    dist.init_process_group("gloo", rank=rank, world_size=world)
    try:
        mesh = init_device_mesh("cpu", (world,))
        with torch.device("meta"):
            model = TinyLM()
        for b in model.blocks:
            fully_shard(b, mesh=mesh)
        fully_shard(model, mesh=mesh)
        w = model.blocks[0].up.weight
        res = dict(rank=rank, is_meta=w.to_local().is_meta, global_shape=tuple(w.shape),
                   local_shape=tuple(w.to_local().shape))
        model.to_empty(device="cpu")
        res["local_numel"] = sum(p.to_local().numel() for p in model.parameters())
        res["global_numel"] = sum(p.numel() for p in model.parameters())
        # pitfall: plain init on CPU DTensors -> every rank draws the SAME numbers for its own shard
        torch.manual_seed(0)
        model.init_weights()
        full = model.blocks[0].up.weight.full_tensor()
        h = full.shape[0] // world
        res["naive_shards_identical"] = bool(torch.equal(full[:h], full[h:2 * h]))
        # fix: one full parameter at a time from a seeded generator, keep the local slice
        init_sharded_exact(model, seed=0)
        model.rope.copy_(model._rope())
        ref = TinyLM()
        reference_init(ref, seed=0)
        res["exact_matches_reference"] = all(
            torch.equal(p.full_tensor(), r) for p, r in zip(model.parameters(), ref.parameters()))
        q.put(res)
    finally:
        dist.destroy_process_group()


def fsdp_meta(world=2):
    import torch.multiprocessing as mp
    ctx = mp.get_context("spawn")
    q = ctx.SimpleQueue()
    mp.start_processes(_worker, args=(world, _free_port(), q), nprocs=world, start_method="spawn")
    return sorted((q.get() for _ in range(world)), key=lambda r: r["rank"])


def main():
    k = kolibri_skeleton()
    print(f"Kolibri skeleton on meta: {k['params']:,} params in {k['seconds']:.2f} s, "
          f"{k['bytes_allocated']} bytes allocated; fp32 would be {k['fp32_GB']:.1f} GB "
          f"(B200: 180 GB); 128-way shard = {k['per_gpu_shard_params_128way'] / 1e9:.2f}B params per GPU")
    print("meta -> to_empty -> init_weights equals eager init:", meta_matches_eager())
    for r in fsdp_meta():
        print(r)
    print("(RoPE buffer: to_empty leaves it uninitialised; init_weights must recompute it.)")


if __name__ == "__main__":
    main()
