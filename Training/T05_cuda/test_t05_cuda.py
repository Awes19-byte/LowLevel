"""Lesson 05 hands-on tests: compile every .cu file with nvcc, run it, check correctness and robust shapes.

Timing assertions are deliberately loose (other jobs may share the GPU); correctness checks are exact.
Run:  cd /home/o-mahfoudhi/PycharmProjects/LowLevel && python -m pytest Training/T05_cuda -q
"""
import pathlib
import subprocess
import sys

import pytest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import run_all  # noqa: E402


def _gpu_available():
    try:
        return subprocess.run(["nvidia-smi", "-L"], capture_output=True, timeout=15).returncode == 0
    except Exception:
        return False


pytestmark = pytest.mark.skipif(run_all.nvcc_path() is None or not _gpu_available(),
                                reason="needs nvcc and an NVIDIA GPU")


@pytest.fixture(scope="session")
def exes(tmp_path_factory):
    return run_all.compile_all(tmp_path_factory.mktemp("t05_bin"))


def _run(exes, name):
    code, out = run_all.run(exes[name])
    res, checks = run_all.parse(out)
    assert code == 0 and "SUMMARY PASS" in out, out
    assert checks and all(checks.values()), out
    return res


def _run_until(exes, name, ok, attempts=3):
    """Re-run a timing-sensitive program a few times; pass if the shape shows up once (shared GPU)."""
    res = None
    for _ in range(attempts):
        res = _run(exes, name)
        if ok(res):
            return res
    pytest.fail(f"{name}: expected shape not observed in {attempts} runs: {res}")


def test_t05_transpose(exes):
    r = _run(exes, "transpose")                       # all five variants verified element by element
    assert r["smem33"] > 1.3 * r["naive"]             # staging through shared memory fixes the strided writes
    assert r["copy"] > r["naive"]


def test_t05_banks(exes):
    r = _run(exes, "banks")
    assert r["w32_stride32"] > 4.0                    # 32-way conflict: about 16x on Ada, 32x where LDS is full rate
    assert r["w32_stride33"] < 1.5                    # +1 padding: gcd(33, 32) = 1
    assert r["w32_stride8"] > 2.0 and r["w128_stride2"] > 1.5


def test_t05_coalesce(exes):
    r = _run(exes, "coalesce")
    assert r["stride32"] < 0.4 * r["stride1"]         # one 32-byte sector per 4-byte element: <= 12.5% useful
    assert r["offset1"] > 0.7 * r["offset0"]          # misalignment costs at most one extra sector per request
    assert r["vec16B_low"] > 1.2 * r["vec4B_low"]     # wide loads put more bytes in flight at low occupancy


def test_t05_divergence(exes):
    r = _run_until(exes, "divergence", lambda r: r["lane_varying"] > 1.5 and r["sorted"] < 1.3)
    assert r["four_way"] > 2.5


def test_t05_warp(exes):
    _run(exes, "warp")                                # shuffles, cg::reduce, __reduce_add_sync, vote, compaction


def test_t05_reduce(exes):
    r = _run(exes, "reduce")
    assert r["distinct_twopass"] == 1                 # fixed-order second pass: bitwise reproducible
    assert r["modern_twopass"] > r["harris1"]


def test_t05_atomics(exes):
    r = _run(exes, "atomics")
    assert r["distinct_int"] == 1                     # integer atomics: exact, order does not matter
    assert r["spread_64k"] > 3 * r["one_address"]     # contention on one address serialises


def test_t05_scan(exes):
    _run(exes, "scan")                                # warp scan, reduce-then-scan (ragged + 16M) and CUB


def test_t05_moe_offsets(exes):
    r = _run(exes, "moe_offsets")                     # histogram, offsets and both scatters checked against CPU
    assert r["assignments"] == 49152 * 6
    assert r["distinct_perm_sort"] == 1


def test_t05_streams(exes):
    r = _run_until(exes, "streams", lambda r: r["legacy_blocking_ms"] > 1.4 * r["legacy_nonblocking_ms"]
                   and r["pipe_pinned_4streams"] < 0.9 * r["pipe_pinned_1stream"])
    assert r["block_h2d_pinned_ms"] < 1.0             # pinned async copy only enqueues
    assert r["block_d2h_pageable_ms"] > 5 * r["block_d2h_pinned_ms"]


def test_t05_unified(exes):
    r = _run(exes, "unified")
    assert r["read_faulting_ms"] > 3 * r["read_after_prefetch_ms"]


def test_t05_gridsync(exes):
    r = _run(exes, "gridsync")                        # includes: oversized cooperative launch is refused
    assert r["coresident_blocks"] > 0


def test_t05_barriers(exes):
    r = _run(exes, "barriers")                        # named-barrier handoff + mbarrier-tracked memcpy_async
    assert r["pipelined_sum"] > 50                    # GB/s; loose (shared GPU), the point is correctness
