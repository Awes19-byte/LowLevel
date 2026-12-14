"""Reliability arithmetic used in Lesson 30 (every number the lesson quotes is asserted in test_t30_goodput.py).

  mtbf_hours        job MTBF from a per-GPU-hour failure rate: M = 1 / (N * r)
  young_interval    Young/Daly first-order optimum T* = sqrt(2 C M)
  waste_fraction    first-order waste C/T + (T/2 + R)/M
  ettr_meta         Meta's Eq. 2: ETTR ~ [1 - (R + T/2)/M] / (1 + C/T)   (arXiv 2410.21680)
  kolibri_*         Kolibri-1 official numbers (tech report Tables 34-35) and what they imply
  evict_straggler   is a confirmed straggler worth a planned restart?
  spares_p99        spare nodes needed so that a Poisson number of nodes-in-repair is covered 99% of the time

Run:  python goodput.py
"""
from math import exp, sqrt

# Kolibri-1 pre-training, official (model card + tech report)
KOL = dict(gpus=768, nodes=96, hours=511.0, failures=38, steps=264_750, step_s=5.94,
           ckpt_steps=250, downtime_min=29.4, startup_min=7.6, recompute_min=8.2,
           hw_failures=10, storage_failures=10, link_failures=2, unknown_failures=16)
# Llama 3 405B (arXiv 2407.21783): 419 unexpected interruptions in 54 days on 16,384 H100
LLAMA3 = dict(gpus=16_384, days=54, failures=419)


def rate_per_gpu_hour(failures, gpus, hours):
    return failures / (gpus * hours)


def mtbf_hours(gpus, rate):
    return 1.0 / (gpus * rate)


def young_interval(C, M):
    """T* = sqrt(2 C M); C = blocking checkpoint cost, M = MTBF (same units)."""
    return sqrt(2.0 * C * M)


def implied_C(T, M):
    """The blocking cost for which T would be Young-optimal: C = T^2 / (2M)."""
    return T * T / (2.0 * M)


def waste_fraction(T, C, R, M):
    """C/T (saving) + T/(2M) (expected rework) + R/M (restart). Valid for C << T << M."""
    return C / T + (T / 2.0 + R) / M


def ettr_meta(T, C, R, M):
    return (1.0 - (R + T / 2.0) / M) / (1.0 + C / T)


def kolibri_summary():
    k = KOL
    M_h = k["hours"] / k["failures"]
    per_fail = k["downtime_min"] + k["startup_min"] + k["recompute_min"]
    lost_h = k["failures"] * per_fail / 60.0
    stepping_h = k["steps"] * k["step_s"] / 3600.0
    T_s = k["ckpt_steps"] * k["step_s"]
    return dict(
        mtbf_h=M_h,
        per_failure_min=per_fail,
        lost_h=lost_h,
        lost_frac=lost_h / k["hours"],
        downtime_frac=k["failures"] * k["downtime_min"] / 60 / k["hours"],
        startup_frac=k["failures"] * k["startup_min"] / 60 / k["hours"],
        recompute_frac=k["failures"] * k["recompute_min"] / 60 / k["hours"],
        stepping_h=stepping_h,
        stepping_frac=stepping_h / k["hours"],
        other_h=k["hours"] - lost_h - stepping_h,
        ckpt_interval_min=T_s / 60,
        implied_C_s=implied_C(T_s, M_h * 3600),
        expected_rework_min=T_s / 2 / 60,
        rate_per_1000_gpu_h=1000 * rate_per_gpu_hour(k["failures"], k["gpus"], k["hours"]),
        checkpoints=k["steps"] // k["ckpt_steps"],
    )


def kolibri_young(C_s, step_s=KOL["step_s"]):
    """Young interval for Kolibri's MTBF (511 h / 38) and blocking cost C_s: (seconds, minutes, steps)."""
    M = KOL["hours"] / KOL["failures"] * 3600
    T = young_interval(C_s, M)
    return T, T / 60, T / step_s


def kolibri_improved(downtime_min=5.0, startup_min=3.0, ckpt_every_min=10.0, failures=28):
    """T8 what-if: warm spares + pre-pulled images, compile cache + parallel load, async checkpoints every
    ~10 min (expected rework = half an interval), storage hardening removes 10 of the 38 failures."""
    per_fail = downtime_min + startup_min + ckpt_every_min / 2
    lost_h = failures * per_fail / 60
    return dict(per_failure_min=per_fail, lost_h=lost_h, lost_frac=lost_h / KOL["hours"])


def evict_straggler(slowdown, hours_left, restart_min, ckpt_s=0.0):
    """A straggler that makes every step (1+s)x longer wastes s/(1+s) of the remaining wall-clock.
    A planned eviction (checkpoint first, so no lost work) costs one restart. Evict if waste > cost."""
    waste_h = hours_left * slowdown / (1.0 + slowdown)
    cost_h = restart_min / 60.0 + ckpt_s / 3600.0
    return waste_h > cost_h, waste_h, cost_h


def break_even_slowdown(hours_left, restart_min):
    c = restart_min / 60.0 / hours_left
    return c / (1.0 - c)


def poisson_quantile(lam, q=0.99):
    k, p, cdf = 0, exp(-lam), exp(-lam)
    while cdf < q:
        k += 1
        p *= lam / k
        cdf += p
    return k


def spares_p99(replacements_per_day, repair_days):
    return poisson_quantile(replacements_per_day * repair_days, 0.99)


if __name__ == "__main__":
    s = kolibri_summary()
    print(f"Kolibri MTBF {s['mtbf_h']:.2f} h; {s['rate_per_1000_gpu_h']:.3f} failures per 1,000 GPU-h")
    print(f"recovery {s['per_failure_min']:.1f} min/failure -> {s['lost_h']:.1f} h = {100*s['lost_frac']:.1f}% "
          f"(downtime {100*s['downtime_frac']:.1f}%, startup {100*s['startup_frac']:.1f}%, "
          f"recompute {100*s['recompute_frac']:.1f}%)")
    print(f"stepping at the median rate {s['stepping_h']:.1f} h = {100*s['stepping_frac']:.1f}%; "
          f"unattributed {s['other_h']:.1f} h")
    print(f"250 steps = {s['ckpt_interval_min']:.2f} min, Young-optimal if C = {s['implied_C_s']:.1f} s")
    for C in (2, 5, 10, 23, 30, 60):
        T, Tm, steps = kolibri_young(C)
        print(f"  C = {C:>3} s -> T* = {Tm:5.1f} min = {steps:4.0f} steps")
    i = kolibri_improved()
    print(f"improved: {i['per_failure_min']:.0f} min/failure x 28 -> {i['lost_h']:.1f} h = {100*i['lost_frac']:.1f}%")
    print(f"evict a 1% straggler with 240 h left and a 45 min restart? {evict_straggler(0.01, 240, 45)[0]}; "
          f"break-even slowdown {100*break_even_slowdown(240, 45):.2f}%")
    print(f"spare nodes (P99): 12 node replacements in 21 days, 2-day repair -> {spares_p99(12/21, 2)}")
