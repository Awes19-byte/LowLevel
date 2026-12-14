"""
Place your rung 1 workloads on your rung 2 roofline.

    python plot_roofline.py --hw hw.json --out roofline.png

Needs cost_model.py from rung 1 on the path, with its TODOs filled in.

The plot is not the deliverable. The deliverable is being able to explain,
without looking, why each point sits where it does — and what the horizontal
asymptote in the batch sweep means for your serving strategy.
"""

import argparse
import json
import sys

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, "../Lesson_1")
import cost_model as cm


def ai_ceiling(cfg, kv_len, dtype="bf16"):
    """Arithmetic intensity as batch -> infinity.

    Decode FLOPs grow linearly in batch. Decode bytes have one term that does
    not grow with batch (weights) and one that does (KV). So AI does not grow
    without bound — it saturates at a value set entirely by the ratio of
    per-token FLOPs to per-token KV bytes.

    Derive the closed form. If your number is above your ridge point, batching
    can eventually make you compute bound. If it is below, no batch size in the
    universe will, and you should stop trying.
    """
    # TODO
    raise NotImplementedError


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--hw", default="hw.json")
    ap.add_argument("--out", default="roofline.png")
    args = ap.parse_args()

    hw_raw = json.load(open(args.hw))
    peak_bw, peak_flops = hw_raw["peak_bw"], hw_raw["peak_flops"]
    ridge = peak_flops / peak_bw

    hw = cm.HardwareConfig(peak_flops=peak_flops, peak_bw=peak_bw,
                           hbm_bytes=0, name=hw_raw["device"])
    cfg = cm.LLAMA_3_2_1B

    ai = np.logspace(-1, 4, 400)
    attainable = np.minimum(ai * peak_bw, peak_flops)

    fig, ax = plt.subplots(figsize=(9, 6))
    ax.loglog(ai, attainable / 1e12, lw=2, color="black", label="roofline")
    ax.axvline(ridge, ls=":", color="gray")
    ax.text(ridge * 1.1, peak_flops / 1e12 * 0.12,
            f"ridge {ridge:.0f} FLOP/byte", fontsize=9, color="gray")

    pts = []
    for kv in (512, 2048, 8192, 32768):
        a = cm.decode_arithmetic_intensity(cfg, 1, kv)
        pts.append((a, a * peak_bw, f"decode b=1 kv={kv}", "tab:red"))

    for b in (1, 8, 64, 512):
        a = cm.decode_arithmetic_intensity(cfg, b, 2048)
        pts.append((a, min(a * peak_bw, peak_flops),
                    f"decode b={b} kv=2048", "tab:orange"))

    for s in (512, 2048, 8192):
        a = cm.prefill_flops(cfg, 1, s) / cm.decode_bytes_moved(cfg, 1, s)
        pts.append((a, min(a * peak_bw, peak_flops), f"prefill s={s}",
                    "tab:blue"))

    for a, y, label, c in pts:
        ax.plot(a, y / 1e12, "o", color=c, ms=6)
        ax.annotate(label, (a, y / 1e12), fontsize=7,
                    xytext=(5, 4), textcoords="offset points")

    ceil = ai_ceiling(cfg, 2048)
    ax.axvline(ceil, ls="--", color="tab:orange", alpha=0.7)
    ax.text(ceil * 1.05, peak_flops / 1e12 * 0.5,
            f"AI ceiling at kv=2048\n(batch -> inf): {ceil:.0f}",
            fontsize=8, color="tab:orange")

    ax.set_xlabel("arithmetic intensity (FLOP/byte)")
    ax.set_ylabel("attainable TFLOP/s")
    ax.set_title(f"{hw.name} — measured roofline, {cfg.name} workloads")
    ax.grid(alpha=0.25, which="both")
    fig.tight_layout()
    fig.savefig(args.out, dpi=140)
    print(f"wrote {args.out}")
    print(f"ridge point       : {ridge:.1f}")
    print(f"AI ceiling kv=2048: {ceil:.1f}")
    print("compute bound reachable by batching: "
          f"{'yes' if ceil > ridge else 'NO — not at any batch size'}")


if __name__ == "__main__":
    main()
