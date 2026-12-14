"""Memory forensics for Lesson 26: snapshots, allocated vs reserved, fragmentation, leaks and the OOM message.

  python memory_snapshot.py               capture a snapshot of 2 training steps, print a text "memory_viz"
                                          (peak, top live tensors at the peak by source line), then run the
                                          fragmentation demo, the leak demo and a deliberate (capped) OOM.

The .pickle it writes can be dragged into https://pytorch.org/memory_viz (runs locally in the browser).
All numbers are per process, so other jobs on a shared GPU do not change them.
"""
from __future__ import annotations

import linecache
import os
import pickle
import subprocess
import sys
from collections import defaultdict

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from sac_model import Cfg, build, loss_fn  # noqa: E402

MiB = 2**20


def capture(path: str, policy: str = "none", steps: int = 2, c: Cfg = Cfg()) -> int:
    """Record every allocation/free with its stack for `steps` training steps and dump a snapshot.
    Returns memory_allocated() at the moment recording started (the trace only sees later events)."""
    model = build(c, "cuda")
    x = torch.randn(c.tokens, c.d, device="cuda", dtype=torch.bfloat16)
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    base = torch.cuda.memory_allocated()
    torch.cuda.memory._record_memory_history(max_entries=100_000)   # ~2 us per event, a few kB each
    try:
        for _ in range(steps):
            loss_fn(model, x, policy).backward()
            model.zero_grad(set_to_none=True)
        torch.cuda.synchronize()
        torch.cuda.memory._dump_snapshot(path)
    finally:
        torch.cuda.memory._record_memory_history(enabled=None)     # stop recording
    return base


def replay(path: str, base: int = 0, tag: str = "sac_model.py") -> dict:
    """A tiny text version of memory_viz: replay the trace, find the peak of live bytes, and group the
    tensors alive at the peak by the first stack frame that lies in `tag`."""
    with open(path, "rb") as f:
        snap = pickle.load(f)
    trace = snap["device_traces"][0]
    live, cur, peak, peak_i, curve = {}, base, base, -1, []
    for i, ev in enumerate(trace):
        if ev["action"] == "alloc":
            live[ev["addr"]] = ev
            cur += ev["size"]
        elif ev["action"] == "free_completed" and ev["addr"] in live:
            cur -= live.pop(ev["addr"])["size"]
        else:
            continue
        curve.append(cur)
        if cur > peak:
            peak, peak_i = cur, i
    # rebuild the live set at the peak
    at_peak = {}
    for ev in trace[:peak_i + 1]:
        if ev["action"] == "alloc":
            at_peak[ev["addr"]] = ev
        elif ev["action"] == "free_completed":
            at_peak.pop(ev["addr"], None)
    groups = defaultdict(int)
    for ev in at_peak.values():
        fr = next((f for f in ev.get("frames", []) if f["filename"].endswith(tag)), None)
        label = (f"line {fr['line']:>3}: {linecache.getline(fr['filename'], fr['line']).strip()[:60]}"
                 if fr else "(not allocated by model code: grads, optimizer, loss)")
        groups[label] += ev["size"]
    segs = snap["segments"]
    reserved = sum(s["total_size"] for s in segs)
    allocated = sum(b["size"] for s in segs for b in s["blocks"] if b["state"] == "active_allocated")
    return {"peak": peak, "curve": curve, "events": len(trace),
            "top": sorted(groups.items(), key=lambda kv: -kv[1]),
            "reserved_at_dump": reserved, "allocated_at_dump": allocated}


_FRAG = r"""
import torch
MiB = 2**20
a = [torch.empty(16 * MiB, dtype=torch.uint8, device="cuda") for _ in range(8)]
del a
b = [torch.empty(32 * MiB, dtype=torch.uint8, device="cuda") for _ in range(4)]
print(torch.cuda.memory_allocated() // MiB, torch.cuda.memory_reserved() // MiB)
"""


def fragmentation_demo(expandable: bool) -> tuple[int, int]:
    """8 x 16 MiB, free, then 4 x 32 MiB (the PyTorch fragmentation devlog example), in a fresh process
    because the allocator config is read once at CUDA init. Returns (allocated MiB, reserved MiB)."""
    env = {k: v for k, v in os.environ.items() if k not in ("PYTORCH_ALLOC_CONF", "PYTORCH_CUDA_ALLOC_CONF")}
    if expandable:
        env["PYTORCH_ALLOC_CONF"] = "expandable_segments:True"
    out = subprocess.run([sys.executable, "-c", _FRAG], env=env, capture_output=True, text=True, check=True)
    alloc, res = out.stdout.split()
    return int(alloc), int(res)


def leak_demo(mode: str, steps: int = 3, c: Cfg = Cfg()) -> list[int]:
    """memory_allocated() after each training step while 'logging' something every step.
    clean : log out.detach().norm()  -> a 2-byte scalar, nothing leaks
    detach: log out.detach()         -> shares the output's storage: leaks one [T, d] tensor per step
    graph : log an eval forward run WITHOUT torch.no_grad() -> keeps that forward's whole autograd graph alive"""
    model = build(c, "cuda")
    x = torch.randn(c.tokens, c.d, device="cuda", dtype=torch.bfloat16)
    logged, after = [], []
    for _ in range(steps):
        out = model(x)
        out.float().pow(2).mean().backward()
        if mode == "clean":
            logged.append(out.detach().norm())
        elif mode == "detach":
            logged.append(out.detach())
        elif mode == "graph":
            logged.append(model(x).float().mean())      # eval metric, grad mode still on
        model.zero_grad(set_to_none=False)
        del out
        torch.cuda.synchronize()
        after.append(torch.cuda.memory_allocated())
    del logged, model, x
    torch.cuda.empty_cache()
    return after


def capped_oom(fraction: float = 0.02) -> str:
    """Trigger a real OOM inside a per-process cap (set_per_process_memory_fraction) and return the message.
    The cap only limits this process's caching allocator, so it is safe on a shared GPU."""
    torch.cuda.set_per_process_memory_fraction(fraction)
    keep = [torch.empty(64 * MiB, dtype=torch.uint8, device="cuda")]
    try:
        while True:
            keep.append(torch.empty(64 * MiB, dtype=torch.uint8, device="cuda"))
    except torch.OutOfMemoryError as e:
        return str(e)
    finally:
        del keep
        torch.cuda.set_per_process_memory_fraction(1.0)
        torch.cuda.empty_cache()


def main():
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "t26_snapshot.pickle")
    base = capture(path)
    r = replay(path, base)
    print(f"snapshot: {r['events']} events -> {path}  (drag into https://pytorch.org/memory_viz)")
    print(f"peak live bytes from the trace {r['peak'] / MiB:.0f} MiB vs max_memory_allocated "
          f"{torch.cuda.max_memory_allocated() / MiB:.0f} MiB")
    print("tensors alive at the peak, by source line:")
    for k, v in r["top"][:8]:
        print(f"  {v / MiB:8.1f} MiB  {k}")
    for exp in (False, True):
        a, res = fragmentation_demo(exp)
        print(f"8x16 MiB, free, 4x32 MiB, expandable_segments={exp}: allocated {a} MiB, reserved {res} MiB")
    for mode in ("clean", "detach", "graph"):
        after = leak_demo(mode)
        print(f"leak demo {mode:>6}: allocated after each step (MiB) {[round(a / MiB) for a in after]}")
    print("capped OOM message:\n  " + capped_oom().replace("\n", "\n  "))


if __name__ == "__main__":
    main()
