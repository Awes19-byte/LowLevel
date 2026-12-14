"""T28: a noise-aware performance-test helper.

Rules it encodes: correctness is checked by the caller first; warm up; time GPU work with
CUDA events; interleave A and B so drift hits both arms; compare MEDIANS with a RELATIVE
threshold; and refuse to pass or fail when the measurement itself is too noisy.
"""
import math
import statistics
import time
from dataclasses import dataclass
from statistics import NormalDist

import torch


def time_ms(fn, iters=20) -> float:
    """Mean ms per call over `iters` back-to-back calls. CUDA events on GPU (the host
    clock would only measure kernel *launches*), perf_counter on CPU."""
    if torch.cuda.is_available() and torch.cuda.is_initialized():
        start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        start.record()
        for _ in range(iters):
            fn()
        end.record()
        torch.cuda.synchronize()
        return start.elapsed_time(end) / iters
    t0 = time.perf_counter()
    for _ in range(iters):
        fn()
    return (time.perf_counter() - t0) * 1e3 / iters


def interleaved_ab(fn_a, fn_b, rounds=15, warmup=3, iters=20):
    """A, B, A, B, ...: clock, thermal and neighbour drift hit both arms equally."""
    for _ in range(warmup):
        fn_a()
        fn_b()
    a, b = [], []
    for _ in range(rounds):
        a.append(time_ms(fn_a, iters))
        b.append(time_ms(fn_b, iters))
    return a, b


def iqr_rel(v) -> float:
    """Inter-quartile range / median: the noise gate torch.utils.benchmark warns on (>10%)."""
    q1, _, q3 = statistics.quantiles(v, n=4)
    return (q3 - q1) / statistics.median(v)


@dataclass
class Verdict:
    status: str        # "PASS", "FAIL" or "NOISY"
    median_a: float
    median_b: float
    ratio: float       # median_b / median_a  (>1 = B slower)
    noise: float       # worst IQR/median of the two arms


def compare(a, b, max_regression=0.05, max_noise=0.10) -> Verdict:
    """B may be at most `max_regression` slower than A (Megatron uses rtol 5% on the
    median steady-state iteration time). If either arm is noisier than `max_noise`,
    return NOISY: rerun, never pass or fail on noise."""
    ma, mb = statistics.median(a), statistics.median(b)
    noise = max(iqr_rel(a), iqr_rel(b))
    if noise > max_noise:
        status = "NOISY"
    else:
        status = "PASS" if mb <= ma * (1 + max_regression) else "FAIL"
    return Verdict(status, ma, mb, mb / ma, noise)


def samples_per_arm(cv: float, delta: float, alpha=0.05, power=0.8) -> int:
    """Steps per arm to detect a relative change `delta` in mean step time when each step
    has coefficient of variation `cv` (two-sided test): n = 2 cv^2 (z_{1-a/2} + z_power)^2 / delta^2.
    Assumes independent steps; real step times are autocorrelated, so treat it as a minimum."""
    z = NormalDist().inv_cdf(1 - alpha / 2) + NormalDist().inv_cdf(power)
    return math.ceil(2 * cv * cv * z * z / (delta * delta))
