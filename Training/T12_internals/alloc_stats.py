"""alloc_stats.py - the CUDA caching allocator, measured: rounding, segments, fragmentation,
expandable_segments, and what empty_cache really does.

The allocator reads PYTORCH_ALLOC_CONF once, when CUDA is first used, so each configuration runs in a
fresh subprocess (run_config). Inside it, run_all() measures:
  rules        - 512 B rounding; <= 1 MiB requests come from 2 MiB segments, 1-10 MiB from 20 MiB
                 segments, >= 10 MiB get their own segment rounded to 2 MiB.
  order        - allocate 8 x 16 MiB, free, then 4 x 32 MiB: the 16 MiB segments cannot merge, so the
                 allocator reserves 256 MiB for 128 MiB of tensors (the reverse order needs 128 MiB).
  wobble       - a "training loop" whose activation sizes change every step (varying sequence lengths):
                 24 layers keep a saved activation and free a temporary. Reports peak allocated vs peak
                 reserved and the inactive-split bytes (slivers).
  wobble_cap   - the same loop under a 400 MiB per-process cap: without expandable segments it runs out of
                 memory with ~125 MiB "reserved but unallocated"; with them it fits.
  empty_cache  - releases unused segments (reserved drops, live tensors stay) and counts a device-wide
                 sync (num_sync_all_streams); the next allocation calls cudaMalloc again.

Usage:  python alloc_stats.py            (compares "" with "expandable_segments:True")
"""
from __future__ import annotations

import json
import os
import random
import subprocess
import sys

MiB = 2**20


def _stats():
    import torch
    s = torch.cuda.memory_stats()
    return {k: s.get(k, 0) for k in (
        "allocated_bytes.all.current", "allocated_bytes.all.peak", "reserved_bytes.all.current",
        "reserved_bytes.all.peak", "segment.all.current", "inactive_split_bytes.all.peak",
        "num_alloc_retries", "num_ooms", "num_device_alloc", "num_device_free", "num_sync_all_streams")}


def _fresh():
    import torch
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()


def rules():
    import torch
    out = []
    for nbytes in (1_000_000, 3_000_000, 50 * MiB + 1):
        _fresh()
        t = torch.empty(nbytes, dtype=torch.uint8, device="cuda")
        out.append(dict(request=nbytes, block=torch.cuda.memory_allocated(), reserved=torch.cuda.memory_reserved()))
        del t
    return out


def order():
    import torch
    res = {}
    for name, first, second in (("16_then_32", (8, 16), (4, 32)), ("32_then_16", (4, 32), (8, 16))):
        _fresh()
        a = [torch.empty(first[1] * MiB, dtype=torch.uint8, device="cuda") for _ in range(first[0])]
        del a
        b = [torch.empty(second[1] * MiB, dtype=torch.uint8, device="cuda") for _ in range(second[0])]
        res[name] = dict(allocated_MiB=torch.cuda.memory_allocated() / MiB,
                         reserved_MiB=torch.cuda.memory_reserved() / MiB)
        del b
    return res


def wobble(steps=30, layers=24, cap_mib=None, seed=0):
    import torch
    _fresh()
    if cap_mib:
        torch.cuda.set_per_process_memory_fraction(cap_mib * MiB / torch.cuda.get_device_properties(0).total_memory)
    rng = random.Random(seed)
    oom = False
    try:
        for _ in range(steps):
            n = rng.randint(6, 13)                                  # this step's "sequence length", in MiB
            saved = []
            for layer in range(layers):
                saved.append(torch.empty(n * MiB + 4096 * layer, dtype=torch.uint8, device="cuda"))
                tmp = torch.empty(int(n * MiB * 1.5), dtype=torch.uint8, device="cuda")
                del tmp
            del saved                                               # backward done: all freed
    except torch.OutOfMemoryError:
        oom = True
    finally:
        if cap_mib:
            torch.cuda.set_per_process_memory_fraction(1.0)
    s = _stats()
    return dict(oom=oom, peak_allocated_MiB=s["allocated_bytes.all.peak"] / MiB,
                peak_reserved_MiB=s["reserved_bytes.all.peak"] / MiB,
                inactive_split_peak_MiB=s["inactive_split_bytes.all.peak"] / MiB,
                alloc_retries=s["num_alloc_retries"], ooms=s["num_ooms"])


def empty_cache():
    import torch
    _fresh()
    live = torch.empty(64 * MiB, dtype=torch.uint8, device="cuda")
    dead = torch.empty(64 * MiB, dtype=torch.uint8, device="cuda")
    del dead
    before = _stats()
    torch.cuda.empty_cache()
    after = _stats()
    again = torch.empty(64 * MiB, dtype=torch.uint8, device="cuda")
    after_alloc = _stats()
    del live, again
    return dict(reserved_before_MiB=before["reserved_bytes.all.current"] / MiB,
                reserved_after_MiB=after["reserved_bytes.all.current"] / MiB,
                allocated_after_MiB=after["allocated_bytes.all.current"] / MiB,
                device_wide_syncs=after["num_sync_all_streams"] - before["num_sync_all_streams"],
                cudaMalloc_calls_next_alloc=after_alloc["num_device_alloc"] - after["num_device_alloc"])


def run_all():
    import torch
    torch.empty(0, device="cuda")
    return dict(conf=os.environ.get("PYTORCH_ALLOC_CONF", ""), rules=rules(), order=order(), wobble=wobble(),
                wobble_cap=wobble(cap_mib=400), empty_cache=empty_cache())


def run_config(conf: str):
    env = dict(os.environ)
    env.pop("PYTORCH_CUDA_ALLOC_CONF", None)
    env["PYTORCH_ALLOC_CONF"] = conf
    out = subprocess.run([sys.executable, os.path.abspath(__file__), "--child"], env=env,
                         capture_output=True, text=True, timeout=120, check=True)
    return json.loads(out.stdout.strip().splitlines()[-1])


def main():
    for conf in ("", "expandable_segments:True"):
        r = run_config(conf)
        print(f"== PYTORCH_ALLOC_CONF='{conf}' ==")
        for x in r["rules"]:
            print(f"  request {x['request']:>10,d} B -> block {x['block']:>10,d} B, reserved {x['reserved'] / MiB:.0f} MiB")
        for k, v in r["order"].items():
            print(f"  order {k}: allocated {v['allocated_MiB']:.0f} MiB, reserved {v['reserved_MiB']:.0f} MiB")
        print("  wobbling shapes:", r["wobble"])
        print("  same, 400 MiB cap:", r["wobble_cap"])
        print("  empty_cache:", r["empty_cache"])


if __name__ == "__main__":
    if "--child" in sys.argv:
        print(json.dumps(run_all()))
    else:
        main()
