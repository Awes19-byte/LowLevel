"""Tests for Lesson 11's hands-on: the floor-time model, the counter-permission check, the target script and the
SGEMM ladder (correctness, SASS facts, ordering). GPU and nvcc tests skip when unavailable."""
import os
import shutil
import subprocess
import sys
import tempfile

import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import target  # noqa: E402

NVCC = os.environ.get("NVCC", "/usr/local/cuda-12.4/bin/nvcc")
try:
    import torch
    HAS_GPU = torch.cuda.is_available()
except ImportError:  # pragma: no cover
    HAS_GPU = False


def test_floor_time_matches_lesson_numbers():
    # Kolibri RMSNorm on one micro-batch: 49,152 x 2,560 bf16 read + write = 503 MB -> 63 us at 8 TB/s
    nbytes = 2 * 2 * 49152 * 2560
    t, bound = target.floor_time(49152 * 2560 * 4, nbytes, target.B200["bf16"], target.B200["bw"])
    assert bound == "memory" and abs(nbytes / 1e6 - 503.3) < 0.1 and abs(t * 1e6 - 62.9) < 0.1
    # Kolibri Q projection: 49,152 x 6,144 x 2,560 -> 1.55 TFLOP, 887 MB, compute-bound, 0.69 ms at 2.25 PF
    f, b = target.gemm_cost(49152, 6144, 2560)
    t, bound = target.floor_time(f, b, target.B200["bf16"], target.B200["bw"])
    assert bound == "compute" and abs(f / 1e12 - 1.546) < 0.01 and abs(b / 1e6 - 887) < 1
    assert abs(t * 1e3 - 0.687) < 0.01
    assert abs(target.sol_fraction(2 * t, t) - 0.5) < 1e-12


def test_counters_allowed_parsing():
    txt = "ResmanDebugLevel: 4294967295\nRmProfilingAdminOnly: 1\nEnableMSI: 1\n"
    assert target.counters_allowed(txt, euid=1000) is False
    assert target.counters_allowed(txt, euid=0) is True
    assert target.counters_allowed(txt.replace("AdminOnly: 1", "AdminOnly: 0"), euid=1000) is True
    assert target.counters_allowed("EnableMSI: 1\n", euid=1000) is None


@pytest.mark.skipif(not HAS_GPU, reason="needs a CUDA GPU")
def test_target_script_runs_and_classifies():
    out = subprocess.run([sys.executable, os.path.join(HERE, "target.py"), "--quick"], capture_output=True,
                         text=True, timeout=120)
    assert out.returncode == 0, out.stderr
    rows = {l.split()[0]: l.split() for l in out.stdout.splitlines()[2:]}
    assert set(rows) == {"gemm", "add", "transpose", "tiny"}
    assert rows["gemm"][3] == "compute" and rows["add"][3] == "memory"
    sol = {k: float(v[4].rstrip("%")) for k, v in rows.items()}
    # invariants that survive a busy shared GPU: the copy-like add is far closer to its floor than the tiny kernel
    assert sol["add"] > 40 and sol["tiny"] < 5 and sol["add"] > 10 * sol["tiny"]


@pytest.mark.skipif(not HAS_GPU, reason="needs a CUDA GPU")
def test_profile_mode_runs_inside_nvtx():
    out = subprocess.run([sys.executable, os.path.join(HERE, "target.py"), "--profile", "tiny", "--quick"],
                         capture_output=True, text=True, timeout=120)
    assert out.returncode == 0 and "t11_tiny" in out.stdout


@pytest.fixture(scope="module")
def ladder_exe():
    if not (HAS_GPU and os.path.exists(NVCC)):
        pytest.skip("needs nvcc and a CUDA GPU")
    d = tempfile.mkdtemp(prefix="t11_")
    exe = os.path.join(d, "sgemm_ladder")
    r = subprocess.run([NVCC, "-O3", "-arch=sm_89", "-lineinfo", "-Xptxas", "-v",
                        os.path.join(HERE, "sgemm_ladder.cu"), "-lcublas", "-o", exe],
                       capture_output=True, text=True, timeout=180)
    assert r.returncode == 0, r.stderr
    yield exe, r.stderr
    shutil.rmtree(d, ignore_errors=True)


def test_ladder_correct_and_ordered(ladder_exe):
    exe, _ = ladder_exe
    out = subprocess.run([exe, "1024"], capture_output=True, text=True, timeout=120)
    assert out.returncode == 0, out.stdout
    rungs = {l.split(",")[1]: l.split(",") for l in out.stdout.splitlines() if l.startswith("RUNG")}
    assert len(rungs) == 5
    for r in rungs.values():
        assert float(r[5]) < 1e-3                        # matches cuBLAS (FP32, TF32 off)
    ms = {k: float(v[2]) for k, v in rungs.items()}
    assert ms["1_naive"] > 2 * ms["4_reg_blocked"]       # register blocking beats the naive kernel by a wide margin


def test_ladder_sass_no_spills_and_vector_loads(ladder_exe):
    exe, ptxas = ladder_exe
    assert "0 bytes spill stores" in ptxas and " spill stores" in ptxas
    assert all(l.strip().startswith("0 bytes stack frame, 0 bytes spill stores") for l in ptxas.splitlines()
               if "spill stores" in l)
    cuobj = os.path.join(os.path.dirname(NVCC), "cuobjdump")
    sass = subprocess.run([cuobj, "-sass", "-fun", "_Z12regblock_veciPKfS0_Pf", exe], capture_output=True,
                          text=True, timeout=60).stdout
    assert "LDG.E.128" in sass and "STG.E.128" in sass and "STL" not in sass
    scal = subprocess.run([cuobj, "-sass", "-fun", "_Z8regblockiPKfS0_Pf", exe], capture_output=True,
                          text=True, timeout=60).stdout
    assert "LDG.E.128" not in scal and sass.count("FFMA") == scal.count("FFMA") == 256
