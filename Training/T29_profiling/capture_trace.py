"""capture_trace.py - capture a PyTorch profiler trace of a small training loop on one GPU.

A two-block transformer (bf16, causal SDPA) trains for a few steps under torch.profiler with a
schedule. Two optional pathologies let you see their signatures in Perfetto or analyze_trace.py:
  --sync-every N   call loss.item() every N steps (a host-device sync: cudaStreamSynchronize + DtoH copy)
  --stall-ms X     sleep X ms on the CPU at the start of every step (a fake data-loader stall)

Usage:  python capture_trace.py --out-dir traces [--sync-every 1] [--stall-ms 5]
Then:   python analyze_trace.py traces/*.json     or drag a file into https://ui.perfetto.dev
"""
from __future__ import annotations

import argparse
import os
import time

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.profiler import ProfilerActivity, profile, record_function, schedule

SCHEDULE = dict(skip_first=2, wait=1, warmup=1, active=3, repeat=1)   # 7 steps, the last 3 recorded


class Block(nn.Module):
    def __init__(self, d=512, heads=8, ffn=2048):
        super().__init__()
        self.h = heads
        self.ln1, self.ln2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.qkv, self.proj = nn.Linear(d, 3 * d), nn.Linear(d, d)
        self.up, self.down = nn.Linear(d, ffn), nn.Linear(ffn, d)

    def forward(self, x):
        b, t, d = x.shape
        q, k, v = self.qkv(self.ln1(x)).view(b, t, 3, self.h, d // self.h).permute(2, 0, 3, 1, 4)
        a = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        x = x + self.proj(a.transpose(1, 2).reshape(b, t, d))
        return x + self.down(F.gelu(self.up(self.ln2(x))))


def capture(out_dir, sync_every=0, stall_ms=0.0, batch=4, seq=512, d=512, n_blocks=2,
            record_shapes=False, with_stack=False, seed=0):
    """Train under the profiler; returns the list of exported trace files."""
    assert torch.cuda.is_available(), "needs a CUDA GPU"
    os.makedirs(out_dir, exist_ok=True)
    torch.manual_seed(seed)
    model = nn.Sequential(*[Block(d) for _ in range(n_blocks)]).cuda().to(torch.bfloat16)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-4, fused=True)
    x = torch.randn(batch, seq, d, device="cuda", dtype=torch.bfloat16)
    rank = int(os.environ.get("RANK", 0))
    written = []

    def on_ready(prof):                      # export inside the callback: one file per cycle
        path = os.path.join(out_dir, f"rank{rank}_step{prof.step_num}.json")
        prof.export_chrome_trace(path)
        written.append(path)

    n_steps = sum(SCHEDULE.values()) - SCHEDULE["repeat"]
    with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA],
                 schedule=schedule(**SCHEDULE), on_trace_ready=on_ready,
                 record_shapes=record_shapes, with_stack=with_stack) as prof:
        for step in range(n_steps):
            with record_function("data"):
                if stall_ms:
                    time.sleep(stall_ms / 1e3)
            with record_function("forward"):
                loss = model(x).float().square().mean()
            with record_function("backward"):
                loss.backward()
            with record_function("optimizer"):
                opt.step()
                opt.zero_grad(set_to_none=True)
            if sync_every and step % sync_every == 0:
                _ = loss.item()                  # deliberate host sync
            prof.step()                          # REQUIRED once per iteration
    torch.cuda.synchronize()
    return written, prof


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out-dir", default="traces")
    ap.add_argument("--sync-every", type=int, default=0)
    ap.add_argument("--stall-ms", type=float, default=0.0)
    ap.add_argument("--record-shapes", action="store_true")
    a = ap.parse_args()
    files, prof = capture(a.out_dir, a.sync_every, a.stall_ms, record_shapes=a.record_shapes)
    print(prof.key_averages().table(sort_by="self_cuda_time_total", row_limit=12, max_name_column_width=48))
    print("wrote", files)
