"""analyze_trace.py - summarise PyTorch profiler (Kineto) Chrome traces.

Reports, per rank:
  * the top-k GPU kernels by total time,
  * the share of the analysed window spent in communication kernels (NCCL by default),
  * how much of that communication is exposed (no compute kernel running at the same time),
  * idle time on the compute stream (window minus the union of its kernels),
  * host-blocking sync calls (cudaStreamSynchronize & co.) and device-to-host copies.
With several traces (one per rank) it also prints a straggler hint: in a synchronous job the
straggler is the rank with the LONGEST compute and the SHORTEST communication kernels, because
everybody else waits for it inside the collective.

Trace schema (verified on PyTorch 2.13, see README): GPU events have ph="X", cat in
{"kernel","gpu_memcpy","gpu_memset"}, pid = device, tid = stream and args.correlation; the CPU call
that launched them (cat "cuda_runtime" or "cuda_driver") carries the same args.correlation.
Steps are CPU-side "user_annotation" events named "ProfilerStep#N". Like HTA, a GPU event belongs
to the step in which its launching CPU call happened.

Usage:  python analyze_trace.py rank0.json [rank1.json ...] [--top 10] [--comm-regex '^nccl'] [--drop-last]
"""
from __future__ import annotations

import argparse
import bisect
import gzip
import json
import re
from collections import defaultdict

GPU_CATS = {"kernel", "gpu_memcpy", "gpu_memset"}
LAUNCH_CATS = {"cuda_runtime", "cuda_driver"}
HOST_SYNC_CALLS = {"cudaStreamSynchronize", "cudaDeviceSynchronize", "cudaEventSynchronize", "cudaMemcpy"}


def load_trace(path):
    opener = gzip.open if str(path).endswith(".gz") else open
    with opener(path, "rt") as f:
        return json.load(f)


# ---------- interval helpers: half-open [start, end) in microseconds ----------
def union(intervals):
    """Merge overlapping intervals; returns a sorted list of disjoint [s, e]."""
    out = []
    for s, e in sorted(intervals):
        if out and s <= out[-1][1]:
            out[-1][1] = max(out[-1][1], e)
        else:
            out.append([s, e])
    return out


def total(intervals):
    return sum(e - s for s, e in intervals)


def intersect(a, b):
    """Intersection of two merged, sorted interval lists."""
    i = j = 0
    out = []
    while i < len(a) and j < len(b):
        s, e = max(a[i][0], b[j][0]), min(a[i][1], b[j][1])
        if s < e:
            out.append([s, e])
        if a[i][1] < b[j][1]:
            i += 1
        else:
            j += 1
    return out


def clip(intervals, lo, hi):
    return [[max(s, lo), min(e, hi)] for s, e in intervals if e > lo and s < hi]


# ---------- the analysis ----------
def gpu_events(trace, comm_regex=r"^nccl", drop_last=False):
    """GPU events of the analysed ProfilerSteps, each tagged with its step and comm flag."""
    ev = trace["traceEvents"] if isinstance(trace, dict) else trace
    steps = sorted((e for e in ev if e.get("cat") == "user_annotation"
                    and str(e.get("name", "")).startswith("ProfilerStep#")), key=lambda e: e["ts"])
    if drop_last and len(steps) > 1:          # HTA drops the last step by default
        steps = steps[:-1]
    starts = [s["ts"] for s in steps]

    def step_of(ts):
        k = bisect.bisect_right(starts, ts) - 1
        if k >= 0 and ts < steps[k]["ts"] + steps[k]["dur"]:
            return int(steps[k]["name"].split("#")[1])
        return None

    launch_ts = {e["args"]["correlation"]: e["ts"] for e in ev
                 if e.get("cat") in LAUNCH_CATS and "correlation" in e.get("args", {})}
    comm = re.compile(comm_regex)
    out = []
    for e in ev:
        if e.get("ph") != "X" or e.get("cat") not in GPU_CATS:
            continue
        corr = e.get("args", {}).get("correlation")
        step = step_of(launch_ts[corr]) if corr in launch_ts else None
        if steps and step is None:             # launched outside the analysed steps
            continue
        out.append({"name": e["name"], "s": e["ts"], "e": e["ts"] + e["dur"], "cat": e["cat"],
                    "stream": (e["pid"], e["tid"]), "step": step,
                    "comm": e["cat"] == "kernel" and bool(comm.search(e["name"]))})
    host = [e for e in ev if e.get("cat") in LAUNCH_CATS and e.get("name") in HOST_SYNC_CALLS
            and (not steps or step_of(e["ts"]) is not None)]
    return out, host, [int(s["name"].split("#")[1]) for s in steps]


def analyze(trace, comm_regex=r"^nccl", drop_last=False, top=10):
    gpu, host, steps = gpu_events(trace, comm_regex, drop_last)
    if not gpu:
        raise ValueError("no GPU events found in the analysed steps")
    lo, hi = min(g["s"] for g in gpu), max(g["e"] for g in gpu)
    window = hi - lo
    kernels = [g for g in gpu if g["cat"] == "kernel"]
    busy_by_stream = defaultdict(float)
    for k in kernels:
        if not k["comm"]:
            busy_by_stream[k["stream"]] += k["e"] - k["s"]
    compute_stream = max(busy_by_stream, key=busy_by_stream.get)

    comp_stream_iv = union([[k["s"], k["e"]] for k in kernels if k["stream"] == compute_stream])
    comp_any_iv = union([[k["s"], k["e"]] for k in kernels if not k["comm"]])
    comm_iv = union([[k["s"], k["e"]] for k in kernels if k["comm"]])
    all_iv = union([[g["s"], g["e"]] for g in gpu])
    comm_us = total(comm_iv)
    exposed_us = comm_us - total(intersect(comm_iv, comp_any_iv))

    per_name = defaultdict(lambda: [0, 0.0])
    for k in kernels:
        per_name[k["name"]][0] += 1
        per_name[k["name"]][1] += k["e"] - k["s"]
    kernel_sum = sum(v[1] for v in per_name.values())
    top_k = sorted(per_name.items(), key=lambda kv: -kv[1][1])[:top]

    # per step: from the end of the previous step's GPU work to the end of this step's GPU work,
    # so an idle gap at the start of a step (data stall, sync bubble) is charged to that step
    per_step, prev_end = {}, None
    for st in steps:
        gs = [g for g in gpu if g["step"] == st]
        if not gs:
            continue
        b = max(g["e"] for g in gs)
        a = prev_end if prev_end is not None else min(g["s"] for g in gs)
        busy = total(clip(comp_stream_iv, a, b))
        per_step[st] = {"gpu_time_us": b - a, "compute_idle_us": (b - a) - busy}
        prev_end = b

    dtoh = [g for g in gpu if g["cat"] == "gpu_memcpy" and "DtoH" in g["name"]]
    return {
        "steps": steps, "window_us": window, "compute_stream": compute_stream,
        "compute_busy_us": total(comp_stream_iv), "compute_idle_us": window - total(comp_stream_iv),
        "compute_idle_pct": 100 * (window - total(comp_stream_iv)) / window,
        "gpu_idle_all_streams_us": window - total(all_iv),
        "comm_us": comm_us, "comm_pct": 100 * comm_us / window,
        "exposed_comm_us": exposed_us, "exposed_comm_pct": 100 * exposed_us / window,
        "overlap_pct": 100 * (1 - exposed_us / comm_us) if comm_us else None,
        "top_kernels": [(n, c, t, 100 * t / kernel_sum) for n, (c, t) in top_k],
        "host_syncs": len(host), "host_sync_us": sum(e["dur"] for e in host), "dtoh_copies": len(dtoh),
        "per_step": per_step,
    }


def rank_of(trace, default):
    return trace.get("distributedInfo", {}).get("rank", default) if isinstance(trace, dict) else default


def straggler_hint(results):
    """results: {rank: analyze(...)}. Returns (rank, reason) or None if there is no communication."""
    if len(results) < 2 or not any(r["comm_us"] for r in results.values()):
        return None
    shortest_comm = min(results, key=lambda r: results[r]["comm_us"])
    longest_compute = max(results, key=lambda r: results[r]["compute_busy_us"])
    why = "shortest communication (arrives last, waits least)"
    if shortest_comm == longest_compute:
        why += " and longest compute"
    return shortest_comm, why


def short(name, n=70):
    return name if len(name) <= n else name[: n - 3] + "..."


def report(path_list, top=10, comm_regex=r"^nccl", drop_last=False):
    results = {}
    for i, p in enumerate(path_list):
        tr = load_trace(p)
        results[rank_of(tr, i)] = r = analyze(tr, comm_regex, drop_last, top)
        print(f"== rank {rank_of(tr, i)}  ({p})  steps {r['steps']}")
        print(f"   window {r['window_us'] / 1e3:.2f} ms | compute stream {r['compute_stream']} idle "
              f"{r['compute_idle_us'] / 1e3:.2f} ms ({r['compute_idle_pct']:.1f}%)")
        ov = "n/a" if r["overlap_pct"] is None else f"{r['overlap_pct']:.0f}% overlapped"
        print(f"   comm {r['comm_pct']:.1f}% of window, exposed {r['exposed_comm_pct']:.1f}% ({ov})")
        print(f"   host syncs {r['host_syncs']} ({r['host_sync_us'] / 1e3:.2f} ms), DtoH copies {r['dtoh_copies']}")
        print(f"   top {top} kernels by total time:")
        for name, count, t, pct in r["top_kernels"]:
            print(f"     {t / 1e3:9.3f} ms  {pct:5.1f}%  x{count:<4d} {short(name)}")
    hint = straggler_hint(results)
    if hint:
        print(f"straggler hint: rank {hint[0]} - {hint[1]}")
    return results


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("traces", nargs="+")
    ap.add_argument("--top", type=int, default=10)
    ap.add_argument("--comm-regex", default=r"^nccl",
                    help="kernels counted as communication; add e.g. your MoE dispatch kernels")
    ap.add_argument("--drop-last", action="store_true", help="ignore the last ProfilerStep (HTA default)")
    a = ap.parse_args()
    report(a.traces, a.top, a.comm_regex, a.drop_last)
