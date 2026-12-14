"""Testing performance itself: sample sizes, the noise gate, and an interleaved A/B."""
import copy
import random

import pytest
import torch

from harness import TinyLM, first_divergent_layer
from perf import compare, interleaved_ab, samples_per_arm


def test_sample_size_formula():
    # 2 cv^2 (1.96 + 0.84)^2 / delta^2 = 15.7 cv^2 / delta^2
    assert samples_per_arm(0.02, 0.01) == 63      # 2% step noise, detect 1%
    assert samples_per_arm(0.01, 0.01) == 16
    assert samples_per_arm(0.02, 0.005) == 252


def test_noise_gate_on_synthetic_samples():
    rng = random.Random(0)
    base = [10 + rng.gauss(0, 0.05) for _ in range(15)]
    same = [10 + rng.gauss(0, 0.05) for _ in range(15)]
    slower = [10.8 + rng.gauss(0, 0.05) for _ in range(15)]           # 8% regression
    noisy = [10 * rng.choice([0.7, 1.0, 1.4]) for _ in range(15)]     # thermal / neighbour noise
    assert compare(base, same).status == "PASS"
    assert compare(base, slower).status == "FAIL"
    assert compare(base, noisy).status == "NOISY"                     # never pass/fail on noise


def test_cpu_regression_is_never_passed():
    x = torch.randn(256, 256)
    fast = lambda: x @ x
    slow = lambda: [x @ x for _ in range(8)]                          # 8x the work
    a, b = interleaved_ab(fast, slow, rounds=7, warmup=1, iters=3)
    assert compare(a, b).status in ("FAIL", "NOISY")                  # a loaded host may be NOISY


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
def test_fused_rmsnorm_correct_then_not_slower():
    torch.cuda.init()
    x = torch.randn(4096, 8192, device="cuda", dtype=torch.bfloat16)
    w = torch.randn(8192, device="cuda", dtype=torch.bfloat16)
    base = lambda: (x.float() * torch.rsqrt(x.float().pow(2).mean(-1, keepdim=True) + 1e-6)).to(x.dtype) * w
    cand = lambda: torch.nn.functional.rms_norm(x, (8192,), w, 1e-6)
    torch.testing.assert_close(cand(), base(), rtol=1.6e-2, atol=1e-2)   # correctness FIRST
    a, b = interleaved_ab(base, cand)
    v = compare(a, b)
    print(f"\n[perf] baseline {v.median_a:.3f} ms, fused {v.median_b:.3f} ms, noise {v.noise:.1%}")
    if v.status == "NOISY":
        pytest.skip(f"too noisy to judge: IQR/median {v.noise:.1%}")
    assert v.status == "PASS", v


def test_first_divergent_layer_finds_the_planted_layer():
    torch.manual_seed(0)
    a = TinyLM()
    b = copy.deepcopy(a)
    with torch.no_grad():                         # emulate a lossy kernel in ONE layer
        b.mlp.w2.weight.add_(0.05 * torch.randn_like(b.mlp.w2.weight))
    first, errs = first_divergent_layer(a, b, torch.randint(0, 32, (2, 8)), rtol=1e-3)
    assert first is not None and first[0] == "mlp.w2", errs
    assert dict(errs)["mlp.w1"] == 0.0            # layers before it are bitwise equal
