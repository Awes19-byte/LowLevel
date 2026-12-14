"""
Rung 3 — attribute every microsecond of a decode step.

Parses the Chrome-format trace that jax.profiler writes and produces a
three-level accounting:

    host wall time per step        (what you measured with perf_counter)
      = device module time         (the XLA executable, on-device)
      + host gap                   (dispatch, Python, transfer, sync)

    device module time
      = sum of op durations        (kernels doing work)
      + intra-module gap           (launch latency between kernels)

Both gaps are real and they have different fixes. Confusing them is why people
"optimize" a model by rewriting kernels when their problem was that they never
turned on donation, or vice versa.

    python attribute.py prof/ --step-ms 3.412 --list
    python attribute.py prof/ --step-ms 3.412 --iters 30 --bytes 2.54e9
"""

import argparse
import collections
import glob
import gzip
import json
import os
import re


def load(path):
    if os.path.isdir(path):
        hits = sorted(glob.glob(os.path.join(path, "**", "*.trace.json.gz"),
                                recursive=True))
        if not hits:
            raise SystemExit(f"no *.trace.json.gz under {path}")
        path = hits[-1]
    print(f"trace: {path}")
    op = gzip.open if path.endswith(".gz") else open
    return json.load(op(path))


def index(trace):
    ev = trace["traceEvents"]
    pnames, tnames = {}, {}
    for e in ev:
        if e.get("ph") == "M":
            if e.get("name") == "process_name":
                pnames[e["pid"]] = e["args"]["name"]
            elif e.get("name") == "thread_name":
                tnames[(e["pid"], e["tid"])] = e["args"]["name"]
    return ev, pnames, tnames


def pick(pnames, tnames, want):
    """Find the (pid, tid) whose thread name matches `want`, preferring device
    processes. Trace layouts differ across JAX and platform versions, so this
    is deliberately loose — use --list if it picks wrong."""
    cands = []
    for (pid, tid), tn in tnames.items():
        pn = pnames.get(pid, "")
        if re.search(want, tn, re.I):
            score = 2 if re.search(r"gpu|tpu|device", pn, re.I) else 0
            cands.append((score, pid, tid, pn, tn))
    if not cands:
        return None
    cands.sort(reverse=True)
    return cands[0][1], cands[0][2]


def events_on(ev, pid, tid):
    return [e for e in ev
            if e.get("ph") == "X" and e.get("pid") == pid and e.get("tid") == tid]


def categorize(name):
    n = name.lower()
    if "fusion" in n:
        return "fusion (elementwise)"
    if any(k in n for k in ("dot", "gemm", "matmul", "cublas", "cutlass")):
        return "matmul"
    if any(k in n for k in ("copy", "bitcast", "transpose", "reshape")):
        return "copy / layout"
    if any(k in n for k in ("reduce", "softmax", "rsqrt", "norm")):
        return "reduction"
    if any(k in n for k in ("concat", "slice", "gather", "scatter", "dynamic")):
        return "cache movement"
    if "convert" in n:
        return "dtype convert"
    return "other"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("path")
    ap.add_argument("--step-ms", type=float, required=False,
                    help="measured wall ms per step from decode_step.py")
    ap.add_argument("--iters", type=int, default=None,
                    help="steps captured in the trace; inferred if omitted")
    ap.add_argument("--bytes", type=float, default=None,
                    help="predicted bytes moved per step, from rung 1")
    ap.add_argument("--top", type=int, default=15)
    ap.add_argument("--list", action="store_true")
    args = ap.parse_args()

    ev, pnames, tnames = index(load(args.path))

    if args.list:
        for (pid, tid), tn in sorted(tnames.items()):
            n = len(events_on(ev, pid, tid))
            print(f"  pid={pid:>6} tid={tid:>4}  {pnames.get(pid,'?'):<28} "
                  f"{tn:<40} {n:>6} events")
        return

    ops_key = pick(pnames, tnames, r"xla ops|stream")
    mod_key = pick(pnames, tnames, r"xla modules")
    if ops_key is None:
        raise SystemExit("no XLA op thread found; run with --list. On CPU "
                         "backends this thread does not exist — you need a GPU "
                         "trace for this rung.")

    ops = events_on(ev, *ops_key)
    mods = events_on(ev, *mod_key) if mod_key else []
    iters = args.iters or max(len(mods), 1)

    total_op = sum(e["dur"] for e in ops) / iters
    total_mod = (sum(e["dur"] for e in mods) / iters) if mods else None

    by_name = collections.Counter()
    cnt = collections.Counter()
    by_cat = collections.Counter()
    for e in ops:
        by_name[e["name"]] += e["dur"]
        cnt[e["name"]] += 1
        by_cat[categorize(e["name"])] += e["dur"]

    print(f"\nkernels launched per step : {sum(cnt.values())/iters:.0f}")
    print(f"sum of op durations       : {total_op:9.1f} us")
    if total_mod:
        print(f"device module time        : {total_mod:9.1f} us")
        print(f"  intra-module gap        : {total_mod-total_op:9.1f} us "
              f"({(total_mod-total_op)/total_mod*100:5.1f}% of module)")
    if args.step_ms:
        wall = args.step_ms * 1000
        base = total_mod or total_op
        print(f"host wall time            : {wall:9.1f} us")
        print(f"  host gap                : {wall-base:9.1f} us "
              f"({(wall-base)/wall*100:5.1f}% of step)")

    print(f"\nby category")
    for c, d in by_cat.most_common():
        print(f"  {c:<22} {d/iters:9.1f} us  {d/max(total_op*iters,1)*100:5.1f}%")

    print(f"\ntop {args.top} ops")
    for name, d in by_name.most_common(args.top):
        print(f"  {d/iters:9.1f} us  {d/max(total_op*iters,1)*100:5.1f}%  "
              f"x{cnt[name]/iters:5.0f}  {name[:70]}")

    if args.bytes and args.step_ms:
        eff = args.bytes / (args.step_ms / 1e3)
        print(f"\nimplied bandwidth from wall time : {eff/1e9:8.1f} GB/s")
        print(f"implied bandwidth from op time   : "
              f"{args.bytes/(total_op*iters/iters/1e6)/1e9:8.1f} GB/s")
        print("Compare both to your rung 2 measured peak. If the second is "
              "close to peak and the first is not, your problem is gaps, not "
              "kernels.")


if __name__ == "__main__":
    main()
