"""
Rung 9c — the sealed prediction harness.

The ladder's whole method is predict-then-measure, and by rung 9 the honest
version of that requires enforcement, because you now know the system well
enough to unconsciously reverse-engineer a prediction from a measurement you
have already glanced at.

So: predictions are hashed and timestamped before the measurement exists, and
scoring refuses to run against a config whose prediction was filed after its
measurement.

    python validate.py predict --config "b32_kv4096_w8" --value 6.4 --err 0.15 \
        --metric step_ms --note "weight quant at high batch, KV term dominates"
    python validate.py measure --config "b32_kv4096_w8" --metric step_ms --value 7.1
    python validate.py score
    python validate.py holdout          # propose configs you have not run

Nothing here checks your physics. It checks your honesty, which at this stage
is the harder problem.
"""

import argparse
import hashlib
import json
import os
import time

LOG = "predictions.jsonl"


def _hash(rec):
    return hashlib.sha256(json.dumps(
        {k: rec[k] for k in ("config", "metric", "value", "rel_err")},
        sort_keys=True).encode()).hexdigest()[:12]


def load():
    if not os.path.exists(LOG):
        return []
    return [json.loads(l) for l in open(LOG) if l.strip()]


def append(rec):
    with open(LOG, "a") as f:
        f.write(json.dumps(rec) + "\n")


def cmd_predict(a):
    recs = load()
    if any(r["kind"] == "measurement" and r["config"] == a.config
           and r["metric"] == a.metric for r in recs):
        raise SystemExit(
            f"a measurement for {a.config}/{a.metric} already exists. "
            "Filing a prediction now would not be a prediction. Pick a "
            "config you have not measured — see `holdout`.")
    rec = dict(kind="prediction", config=a.config, metric=a.metric,
               value=a.value, rel_err=a.err, note=a.note or "",
               t=time.time())
    rec["sha"] = _hash(rec)
    append(rec)
    print(f"sealed {rec['sha']}  {a.config}/{a.metric} = "
          f"{a.value} +/- {a.err*100:.0f}%")


def cmd_measure(a):
    recs = load()
    if not any(r["kind"] == "prediction" and r["config"] == a.config
               and r["metric"] == a.metric for r in recs):
        print(f"warning: no sealed prediction for {a.config}/{a.metric}. "
              "This measurement will not count toward your score.")
    append(dict(kind="measurement", config=a.config, metric=a.metric,
                value=a.value, t=time.time()))
    print(f"recorded {a.config}/{a.metric} = {a.value}")


def cmd_score(a):
    recs = load()
    preds = {(r["config"], r["metric"]): r
             for r in recs if r["kind"] == "prediction"}
    meas = {(r["config"], r["metric"]): r
            for r in recs if r["kind"] == "measurement"}

    rows, inside, n = [], 0, 0
    for key, p in preds.items():
        if key not in meas:
            continue
        mv = meas[key]["value"]
        if meas[key]["t"] < p["t"]:
            print(f"  EXCLUDED {key}: measured before predicted")
            continue
        n += 1
        err = (p["value"] - mv) / mv if mv else float("inf")
        ok = abs(err) <= p["rel_err"]
        inside += ok
        rows.append((key, p["value"], mv, err, p["rel_err"], ok, p["note"]))

    if not n:
        print("nothing scorable yet")
        return

    print(f"{'config/metric':<34}{'pred':>10}{'meas':>10}{'err':>9}"
          f"{'bar':>7}  ")
    for (c, mt), pv, mv, err, bar, ok, note in sorted(rows):
        print(f"{c+'/'+mt:<34}{pv:>10.4g}{mv:>10.4g}{err*100:>8.1f}%"
              f"{bar*100:>6.0f}%  {'OK' if ok else 'MISS'}")
        if not ok and note:
            print(f"    note: {note}")

    cov = inside / n
    print(f"\ncoverage: {inside}/{n} = {cov*100:.0f}% inside stated error bars")
    if cov > 0.95 and n >= 8:
        print("Above 95% with this many points usually means your error bars "
              "are too wide to be falsifiable, not that your model is "
              "excellent. Tighten them and re-run.")
    elif cov < 0.6:
        print("Under 60% means the bars are dishonest or a term is missing. "
              "Find the term before widening the bars.")
    else:
        print("Coverage in the 60-95% band is what a calibrated model with "
              "honest bars looks like.")


HOLDOUT = [
    ("b1_kv32768_w16",   "batch 1, 32k context, bf16 — the KV-dominated corner"),
    ("b256_kv512_w16",   "batch 256, 512 context — the compute-bound corner"),
    ("b32_kv4096_w4",    "int4 weights at moderate batch"),
    ("b32_kv4096_kv8",   "int8 KV at moderate batch — compare to the above"),
    ("b8_kv8192_spec5",  "speculation, gamma 5, mid batch"),
    ("b128_kv8192_spec5", "speculation where rung 7 says it should be dead"),
    ("mixed_8dec_1pre512", "8 decodes plus a 512-token prefill chunk"),
    ("b64_kv2048_moe",   "toy MoE at the batch where distinct-expert count saturates"),
]


def cmd_holdout(a):
    recs = load()
    done = {r["config"] for r in recs if r["kind"] == "measurement"}
    print("Configs to predict BEFORE measuring. Pick at least six.\n")
    for c, why in HOLDOUT:
        mark = "done" if c in done else "    "
        print(f"  [{mark}] {c:<22} {why}")
    print("\nThe first two are the corners of the space and the two after "
          "them are the quantization comparison that most write-ups get "
          "backwards. If your model only works in the middle of the grid, it "
          "is an interpolation, not a model.")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("predict")
    p.add_argument("--config", required=True)
    p.add_argument("--metric", required=True)
    p.add_argument("--value", type=float, required=True)
    p.add_argument("--err", type=float, required=True,
                   help="relative, e.g. 0.15 for +/-15%")
    p.add_argument("--note", default="")
    p.set_defaults(fn=cmd_predict)

    p = sub.add_parser("measure")
    p.add_argument("--config", required=True)
    p.add_argument("--metric", required=True)
    p.add_argument("--value", type=float, required=True)
    p.set_defaults(fn=cmd_measure)

    sub.add_parser("score").set_defaults(fn=cmd_score)
    sub.add_parser("holdout").set_defaults(fn=cmd_holdout)

    a = ap.parse_args()
    a.fn(a)


if __name__ == "__main__":
    main()
