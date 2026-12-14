"""Activation-checkpointing policies on a small MoE transformer: what each one saves, recomputes and costs.

Lesson 26 (Training track). The model is a Kolibri-shaped toy: pre-norm blocks with GQA attention (SDPA) and a
top-k MoE feed-forward with thin SwiGLU experts. Routing uses a FIXED, perfectly balanced table (token t goes to
experts (t + j*E/k) mod E), so the toy has no host syncs and no load imbalance; the router still produces
differentiable gate weights. Dispatch copies every token k times, exactly as a real MoE does, so the MoE
activations are k times larger than the hidden state, as in Kolibri.

Policies (all non-reentrant torch.utils.checkpoint, PyTorch 2.13):
  none            save everything autograd wants
  full            checkpoint every block: keep the block input, replay the block in backward
  full_every2     checkpoint every second block (layer-level selective AC)
  sac_gemm        op-level SAC: save matmul (mm/bmm) and attention outputs, recompute norms, SwiGLU, dispatch
  sac_moe         Kolibri-style: save attention-side GEMMs and attention, recompute the whole MoE FFN + dispatch
  save_on_cpu     no recompute; every saved tensor goes to pinned CPU memory (the naive "offload everything")
  offload_async   same bytes, but copied on a side stream (saved_tensors_hooks + events), no prefetch

Measured trap (PyTorch 2.13): in EAGER mode a {MUST,PREFER}_CPU_OFFLOAD policy is treated exactly like
recompute (the dispatch mode only caches *_SAVE outputs); the offload is implemented in the torch.compile path (not tested here).
`offload_policy_context()` builds such a policy so the test suite can show it.

Run:  python sac_model.py            (needs a CUDA GPU; prints memory, time and executed FLOPs per policy)
"""
from __future__ import annotations

import functools
import math
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import CheckpointPolicy, checkpoint, create_selective_checkpoint_contexts
from torch.utils.flop_counter import FlopCounterMode

aten = torch.ops.aten


@dataclass
class Cfg:
    d: int = 512          # hidden size h
    n_q: int = 8          # query heads
    n_kv: int = 2         # KV heads (GQA)
    d_head: int = 64
    n_exp: int = 8        # routed experts E
    top_k: int = 4        # experts per token k
    d_exp: int = 256      # expert width f (thin, like Kolibri's 512 at d = 2,560)
    layers: int = 4
    batch: int = 2
    seq: int = 1024       # tests use this; main() uses batch 4 x seq 2048 so the GPU, not Python, sets the time

    @property
    def tokens(self) -> int:
        return self.batch * self.seq


class RMSNorm(nn.Module):
    """Eager RMSNorm with an fp32 upcast: several pointwise ops, each of which autograd may save."""

    def __init__(self, d: int):
        super().__init__()
        self.w = nn.Parameter(torch.ones(d))

    def forward(self, x):
        xf = x.float()
        return (xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + 1e-6)).to(x.dtype) * self.w


class Attention(nn.Module):
    def __init__(self, c: Cfg):
        super().__init__()
        self.c = c
        self.wqkv = nn.Linear(c.d, (c.n_q + 2 * c.n_kv) * c.d_head, bias=False)
        self.wo = nn.Linear(c.n_q * c.d_head, c.d, bias=False)

    def forward(self, x):                                   # x: [T, d] with T = batch * seq
        c = self.c
        qkv = self.wqkv(x)                                  # aten.mm
        q, k, v = qkv.split([c.n_q * c.d_head, c.n_kv * c.d_head, c.n_kv * c.d_head], dim=-1)
        shp = lambda t, h: t.view(c.batch, c.seq, h, c.d_head).transpose(1, 2)
        o = F.scaled_dot_product_attention(shp(q, c.n_q), shp(k, c.n_kv), shp(v, c.n_kv),
                                           is_causal=True, enable_gqa=True)   # FA keeps O + LSE only
        return self.wo(o.transpose(1, 2).reshape(-1, c.n_q * c.d_head))       # aten.mm


class ToyMoE(nn.Module):
    """Top-k MoE with a static balanced routing table and E thin SwiGLU experts run as one batched GEMM."""

    def __init__(self, c: Cfg):
        super().__init__()
        assert c.n_exp % c.top_k == 0, "the balanced table needs E divisible by k"
        self.c = c
        self.router = nn.Linear(c.d, c.n_exp, bias=False)
        self.w13 = nn.Parameter(torch.randn(c.n_exp, c.d, 2 * c.d_exp) / math.sqrt(c.d))
        self.w2 = nn.Parameter(torch.randn(c.n_exp, c.d_exp, c.d) / math.sqrt(c.d_exp))
        self._tables: dict = {}

    def table(self, n_tok: int, device):
        key = (n_tok, str(device))
        if key not in self._tables:
            c = self.c
            t = torch.arange(n_tok, device=device)
            eid = (t[:, None] + torch.arange(c.top_k, device=device)[None, :] * (c.n_exp // c.top_k)) % c.n_exp
            order = torch.argsort(eid.flatten(), stable=True)  # dispatched rows grouped by expert, equal counts
            self._tables[key] = (eid, order, order // c.top_k)
        return self._tables[key]

    def forward(self, x):                                   # x: [T, d]
        c = self.c
        eid, order, tok = self.table(x.shape[0], x.device)
        gates = torch.softmax(self.router(x).float(), dim=-1).gather(1, eid).to(x.dtype)  # [T, k]
        xd = x.index_select(0, tok)                         # dispatch: the k-fold copy, [T*k, d]
        h = torch.bmm(xd.view(c.n_exp, -1, c.d), self.w13)  # expert gate/up GEMM, [E, T*k/E, 2f]
        g, u = h.chunk(2, dim=-1)
        y = torch.bmm(F.silu(g) * u, self.w2).view(-1, c.d)  # expert down GEMM, [T*k, d]
        y = y * gates.flatten()[order].unsqueeze(1)
        return torch.zeros_like(x).index_add(0, tok, y)     # combine


class Block(nn.Module):
    def __init__(self, c: Cfg):
        super().__init__()
        self.n1, self.attn, self.n2, self.moe = RMSNorm(c.d), Attention(c), RMSNorm(c.d), ToyMoE(c)

    def forward(self, x):
        x = x + self.attn(self.n1(x))
        return x + self.moe(self.n2(x))


# ---------------------------------------------------------------- policies
ATTN_OPS = {aten._scaled_dot_product_flash_attention.default,
            aten._scaled_dot_product_efficient_attention.default,
            aten._scaled_dot_product_cudnn_attention.default,
            aten._scaled_dot_product_flash_attention_for_cpu.default}
GEMM_OPS = {aten.mm.default, aten.addmm.default, aten.bmm.default}


def _sac(save: set, offload: set = frozenset()):
    """An op-level policy: MUST_SAVE ops in `save`, MUST_CPU_OFFLOAD ops in `offload`, recompute the rest.
    The policy receives OpOverloads (aten.mm.default), so compare overloads, not packets (aten.mm)."""
    def policy(ctx, op, *args, **kwargs):
        if op in save:
            return CheckpointPolicy.MUST_SAVE
        if op in offload:
            return CheckpointPolicy.MUST_CPU_OFFLOAD
        return CheckpointPolicy.PREFER_RECOMPUTE
    return functools.partial(create_selective_checkpoint_contexts, policy)


SAC_CONTEXTS = {
    "sac_gemm": _sac(GEMM_OPS | ATTN_OPS),
    "sac_moe": _sac({aten.mm.default, aten.addmm.default} | ATTN_OPS),        # bmm (experts) + dispatch recomputed
    # eager 2.13 treats CPU_OFFLOAD as recompute, so this behaves exactly like sac_moe (see the tests)
    "offload_experts": _sac({aten.mm.default, aten.addmm.default} | ATTN_OPS, offload={aten.bmm.default}),
}
POLICIES = ["none", "full", "full_every2", "sac_gemm", "sac_moe", "save_on_cpu", "offload_async"]


class AsyncOffload(torch.autograd.graph.saved_tensors_hooks):
    """Teaching version of activation offload: big saved tensors are copied to pinned host memory on a side
    stream while compute continues; backward waits for the copy's event and copies back. Missing on purpose:
    a pinned-buffer pool (pinning per tensor is slow) and prefetch (backward waits for every H2D copy)."""

    def __init__(self, stream: torch.cuda.Stream, min_bytes: int = 1 << 20):
        def pack(t):
            if not t.is_cuda or t.numel() * t.element_size() < min_bytes:
                return t
            host = torch.empty(t.shape, dtype=t.dtype, pin_memory=True)
            stream.wait_stream(torch.cuda.current_stream())     # t must be fully written first
            with torch.cuda.stream(stream):
                host.copy_(t, non_blocking=True)                 # D2H overlaps the next kernels
            t.record_stream(stream)                              # allocator: t's block is in use on `stream`
            ev = torch.cuda.Event()
            ev.record(stream)
            return host, t.device, ev

        def unpack(p):
            if isinstance(p, torch.Tensor):
                return p
            host, dev, ev = p
            torch.cuda.current_stream().wait_event(ev)          # the D2H copy must have finished
            return host.to(dev, non_blocking=True)

        super().__init__(pack, unpack)


_SIDE: dict = {}


class Model(nn.Module):
    def __init__(self, c: Cfg):
        super().__init__()
        self.c = c
        self.blocks = nn.ModuleList(Block(c) for _ in range(c.layers))

    def forward(self, x, policy: str = "none"):
        for i, blk in enumerate(self.blocks):
            if policy in ("none", "save_on_cpu") or (policy == "full_every2" and i % 2 == 1):
                x = blk(x)
            elif policy in ("full", "full_every2"):
                x = checkpoint(blk, x, use_reentrant=False)          # always pass use_reentrant explicitly
            else:
                x = checkpoint(blk, x, use_reentrant=False, context_fn=SAC_CONTEXTS[policy])
        return x


def build(c: Cfg, device, dtype=torch.bfloat16, seed: int = 0) -> Model:
    torch.manual_seed(seed)
    return Model(c).to(device=device, dtype=dtype)


def loss_fn(model: Model, x, policy: str):
    if policy == "save_on_cpu":
        with torch.autograd.graph.save_on_cpu(pin_memory=True):
            out = model(x, "none")
    elif policy == "offload_async":
        side = _SIDE.setdefault(str(x.device), torch.cuda.Stream(x.device))
        with AsyncOffload(side):
            out = model(x, "none")
    else:
        out = model(x, policy)
    return out.float().pow(2).mean()


def grads(model: Model, x, policy: str):
    model.zero_grad(set_to_none=True)
    loss_fn(model, x, policy).backward()
    return [p.grad.detach().clone() for p in model.parameters()]


def executed_flops(model: Model, x, policy: str) -> int:
    """FLOPs actually executed for forward + backward (recompute included): the HFU numerator."""
    with FlopCounterMode(display=False) as fc:
        loss_fn(model, x, policy).backward()
    model.zero_grad(set_to_none=False)
    return fc.get_total_flops()


def measure(policy: str, c: Cfg = Cfg(), iters: int = 8, warmup: int = 2) -> dict:
    """Peak memory (torch.cuda.max_memory_allocated) and step time for one policy on the current GPU.
    held = bytes still allocated when forward ends (what backward will read); peak = fwd+bwd peak above the
    params+grads baseline (adds the recompute working set and backward temporaries)."""
    dev = torch.device("cuda")
    model = build(c, dev)
    x = torch.randn(c.tokens, c.d, device=dev, dtype=torch.bfloat16)
    for _ in range(warmup):                                  # allocates grads, warms kernels and the allocator
        loss_fn(model, x, policy).backward()
    model.zero_grad(set_to_none=False)
    torch.cuda.synchronize()
    base = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    loss = loss_fn(model, x, policy)
    torch.cuda.synchronize()
    held = torch.cuda.memory_allocated() - base
    loss.backward()
    torch.cuda.synchronize()
    peak = torch.cuda.max_memory_allocated() - base
    del loss
    ev = [(torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)) for _ in range(iters)]
    for s, e in ev:
        s.record()
        loss_fn(model, x, policy).backward()
        e.record()
    torch.cuda.synchronize()
    ms = sorted(s.elapsed_time(e) for s, e in ev)[iters // 2]
    out = {"policy": policy, "held_MB": held / 2**20, "peak_MB": peak / 2**20, "ms": ms,
           "flops": executed_flops(model, x, policy)}
    del model, x
    torch.cuda.empty_cache()
    return out


def pinned_bandwidth(mib: int = 256, reps: int = 5) -> tuple[float, float]:
    """Measured host<->device copy bandwidth (GB/s, 1e9 B/s) with pinned memory: (device->host, host->device)."""
    n = mib * 2**20
    g = torch.empty(n, dtype=torch.uint8, device="cuda")
    h = torch.empty(n, dtype=torch.uint8, pin_memory=True)
    out = []
    for src, dst in ((g, h), (h, g)):
        dst.copy_(src, non_blocking=True)
        torch.cuda.synchronize()
        s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        s.record()
        for _ in range(reps):
            dst.copy_(src, non_blocking=True)
        e.record()
        torch.cuda.synchronize()
        out.append(n * reps / (s.elapsed_time(e) * 1e-3) / 1e9)
    return out[0], out[1]


def main():
    c = Cfg(batch=4, seq=2048)
    print(f"toy MoE transformer: L={c.layers} d={c.d} heads={c.n_q}/{c.n_kv} E={c.n_exp} k={c.top_k} "
          f"f={c.d_exp}, {c.tokens} tokens/micro-batch, bf16, torch {torch.__version__}, "
          f"{torch.cuda.get_device_name()}")
    rows = [measure(p, c) for p in POLICIES]
    ref = rows[0]
    print(f"{'policy':<16}{'held at bwd start':>19}{'peak fwd+bwd':>15}{'step':>10}{'exec FLOPs':>12}")
    for r in rows:
        print(f"{r['policy']:<16}{r['held_MB']:>12.0f} MiB{r['held_MB'] / ref['held_MB']:>6.2f}x"
              f"{r['peak_MB']:>9.0f} MiB{r['ms']:>8.2f} ms{r['flops'] / ref['flops']:>10.3f}x")
    d2h, h2d = pinned_bandwidth()
    print(f"pinned copies: device->host {d2h:.1f} GB/s, host->device {h2d:.1f} GB/s")


if __name__ == "__main__":
    main()
