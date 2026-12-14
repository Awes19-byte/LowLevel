"""Every reliability number quoted in Lesson 30 comes from these formulas.

Run from the project root:
    /home/o-mahfoudhi/anaconda3/envs/Experiment/bin/python -m pytest Training/T30_ckpt -q
"""
import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from goodput import (KOL, LLAMA3, break_even_slowdown, ettr_meta, evict_straggler,  # noqa: E402
                     implied_C, kolibri_improved, kolibri_summary, kolibri_young, mtbf_hours,
                     rate_per_gpu_hour, spares_p99, waste_fraction, young_interval)


def test_kolibri_official_breakdown():
    s = kolibri_summary()
    assert s["mtbf_h"] == pytest.approx(13.45, abs=0.01)                 # 511 h / 38
    assert s["lost_h"] == pytest.approx(28.7, abs=0.15)                  # TR: 28.7 h (phases sum to 45.2 min)
    assert s["lost_frac"] == pytest.approx(0.056, abs=0.001)             # 5.6 %, not the prep sheet's ~3 %
    assert s["downtime_frac"] == pytest.approx(0.036, abs=0.001)
    assert s["stepping_frac"] == pytest.approx(0.855, abs=0.001)         # 264,750 x 5.94 s = 436.8 h
    assert s["other_h"] == pytest.approx(45.5, abs=0.2)                  # not broken down in the TR
    assert s["rate_per_1000_gpu_h"] == pytest.approx(0.1, abs=0.005)     # TR: 0.1 per 1,000 GPU-h


def test_young_daly_kolibri():
    s = kolibri_summary()
    assert s["ckpt_interval_min"] == pytest.approx(24.75)                # 250 steps x 5.94 s
    assert s["implied_C_s"] == pytest.approx(22.8, abs=0.1)              # 250 steps is optimal for C ~ 23 s
    assert s["expected_rework_min"] == pytest.approx(12.4, abs=0.1)      # observed: 8.2 min
    T, Tm, steps = kolibri_young(30)
    assert Tm == pytest.approx(28.4, abs=0.05) and round(steps) == 287
    assert round(kolibri_young(30, step_s=6.95)[2]) == 245               # the prep sheet's "~240 steps"
    assert round(kolibri_young(5)[2]) == 117 and round(kolibri_young(2)[2]) == 74


def test_optimum_balances_save_cost_and_rework():
    M, C, R = 48_420.0, 23.0, 37 * 60.0
    T = young_interval(C, M)
    assert C / T == pytest.approx(T / (2 * M))                           # the two curved terms are equal
    w = waste_fraction(T, C, R, M)
    assert w < waste_fraction(0.7 * T, C, R, M) and w < waste_fraction(1.4 * T, C, R, M)
    assert implied_C(T, M) == pytest.approx(C)
    # Kolibri as a model: 250 steps, C=23 s, R = 29.4 + 7.6 min -> ~7.7 % waste, ETTR ~0.92
    T250 = 250 * 5.94
    assert waste_fraction(T250, 23, R, M) == pytest.approx(0.0767, abs=0.001)
    assert ettr_meta(T250, 23, R, M) == pytest.approx(0.924, abs=0.002)


def test_scale_llama3_and_meta():
    r_l = rate_per_gpu_hour(LLAMA3["failures"], LLAMA3["gpus"], LLAMA3["days"] * 24)
    assert mtbf_hours(16_384, r_l) == pytest.approx(3.09, abs=0.01)
    r_k = rate_per_gpu_hour(KOL["failures"], KOL["gpus"], KOL["hours"])
    assert r_k / r_l == pytest.approx(4.9, abs=0.05)                     # Kolibri ~5x Llama 3 per GPU-hour
    assert mtbf_hours(16_384, r_k) * 60 == pytest.approx(37.8, abs=0.2)  # Kolibri's rate at 16k GPUs
    r_meta = 6.5 / 1000 / 8 / 24                                         # RSC-1: 6.5 per 1,000 node-days
    assert mtbf_hours(16_384, r_meta) == pytest.approx(1.80, abs=0.01)
    assert mtbf_hours(131_072, r_meta) * 60 == pytest.approx(13.5, abs=0.1)
    M16 = mtbf_hours(16_384, r_l) * 3600                                 # 16k GPUs need fast recovery
    assert waste_fraction(young_interval(23, M16), 23, 37 * 60, M16) == pytest.approx(0.264, abs=0.002)
    assert waste_fraction(young_interval(5, M16), 5, 300, M16) == pytest.approx(0.057, abs=0.001)


def test_improvement_plan_and_operations():
    i = kolibri_improved()
    assert i["per_failure_min"] == 13 and i["lost_frac"] == pytest.approx(0.012, abs=0.001)
    assert evict_straggler(0.01, 240, 45)[0] and not evict_straggler(0.001, 240, 45)[0]
    assert break_even_slowdown(240, 45) == pytest.approx(0.0031, abs=0.0001)
    assert spares_p99(12 / 21, 2) == 4                                   # 10 HW + 2 link failures in 21 days
    assert spares_p99(38 / 21, 2) == 9                                   # if every failure needed a new node
