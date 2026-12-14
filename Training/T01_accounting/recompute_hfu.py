"""MFU vs HFU, measured: activation checkpointing raises executed FLOPs (HFU) but not model FLOPs (MFU).

1. FlopCounterMode counts one training step (forward + backward) of a stack of MLP blocks in three variants:
   no checkpointing (6N per token), torch.utils.checkpoint with its default early stop (7N here: recompute
   stops once the tensors backward needs exist, so each block's trailing `down` matmul is NOT re-run), and
   checkpointing with early stop disabled (8N, the textbook "full recompute", HFU/MFU = 4/3).
2. On a CUDA GPU it also times the variants and a large bf16 matmul (the ceiling you can actually reach on
   this card), then prints tokens/s, model TFLOP/s (always 6N per token), executed TFLOP/s, and both as a
   fraction of that matmul ceiling.  Usage:  python recompute_hfu.py
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint, set_checkpoint_early_stop
from torch.utils.flop_counter import FlopCounterMode


class Block(nn.Module):
    def __init__(self, d: int, f: int):
        super().__init__()
        self.up = nn.Linear(d, f, bias=False)
        self.down = nn.Linear(f, d, bias=False)

    def forward(self, x):
        return x + self.down(F.gelu(self.up(x)))


class Stack(nn.Module):
    def __init__(self, n_layers: int = 8, d: int = 1024, f: int = 4096, recompute: bool = False):
        super().__init__()
        self.blocks = nn.ModuleList(Block(d, f) for _ in range(n_layers))
        self.recompute = recompute

    def forward(self, x):
        for b in self.blocks:
            x = checkpoint(b, x, use_reentrant=False) if self.recompute else b(x)
        return x


def n_matmul_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.dim() == 2)


def step_flops(model: nn.Module, x: torch.Tensor) -> int:
    """Matmul FLOPs executed by one forward + backward (FlopCounterMode ignores elementwise ops)."""
    with FlopCounterMode(display=False) as fc:
        model(x).float().pow(2).mean().backward()
    model.zero_grad(set_to_none=True)
    return fc.get_total_flops()


def _time_ms(fn, iters: int = 20, warmup: int = 5) -> float:
    for _ in range(warmup):
        fn()
    ev = [(torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)) for _ in range(iters)]
    for s, e in ev:
        s.record(); fn(); e.record()
    torch.cuda.synchronize()
    return sorted(s.elapsed_time(e) for s, e in ev)[iters // 2]


def matmul_ceiling(n: int = 8192) -> float:
    """Best bf16 matmul FLOP/s on this GPU: a measured stand-in for 'peak' (cf. Stas Bekman's MAMF)."""
    a = torch.randn(n, n, device="cuda", dtype=torch.bfloat16)
    b = torch.randn(n, n, device="cuda", dtype=torch.bfloat16)
    ms = _time_ms(lambda: a @ b, iters=30)
    return 2 * n**3 / (ms / 1e3)


VARIANTS = [("no checkpointing", False, True), ("checkpoint, early stop (default)", True, True),
            ("checkpoint, early stop off", True, False)]


def main(tokens: int = 4096, d: int = 1024, f: int = 4096, n_layers: int = 8):
    torch.manual_seed(0)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    dt = torch.bfloat16 if dev == "cuda" else torch.float32
    x = torch.randn(tokens, d, device=dev, dtype=dt, requires_grad=True)
    res = []
    for name, rc, early in VARIANTS:
        m = Stack(n_layers, d, f, recompute=rc).to(dev, dt)
        N = n_matmul_params(m)
        with set_checkpoint_early_stop(early):
            fl = step_flops(m, x)
            r = dict(name=name, N=N, flops=fl, ratio=fl / (N * tokens))
            if dev == "cuda":
                def fwd_bwd():
                    m(x).float().pow(2).mean().backward()
                    m.zero_grad(set_to_none=True)
                r["ms"] = _time_ms(fwd_bwd)
        res.append(r)
    print(f"N = {res[0]['N']:,} matmul weights, {tokens} tokens per step")
    for r in res:
        print(f"{r['name']:34s} executed FLOPs / (N x tokens) = {r['ratio']:.3f}")
    if dev != "cuda":
        return res
    peak = matmul_ceiling()
    print(f"measured bf16 matmul ceiling on {torch.cuda.get_device_name(0)}: {peak / 1e12:.1f} TFLOP/s")
    for r in res:
        tok_s = tokens / (r["ms"] / 1e3)
        model_fs = 6 * r["N"] * tok_s                 # model FLOPs: always 6N per token
        exec_fs = r["flops"] / (r["ms"] / 1e3)        # what the GPU actually ran
        print(f"{r['name']:34s} {r['ms']:6.2f} ms  {tok_s:9,.0f} tok/s  model {model_fs / 1e12:5.1f} TF/s "
              f"({model_fs / peak:4.0%} 'MFU')  executed {exec_fs / 1e12:5.1f} TF/s ({exec_fs / peak:4.0%} 'HFU')")
    return res


if __name__ == "__main__":
    main()
