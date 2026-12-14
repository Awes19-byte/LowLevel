"""Lesson 06: occupancy calculator (vs NVIDIA's examples and the CUDA occupancy API), Little's law, waves.
Run:  python -m pytest Training/T06_occupancy -q"""
import os
import shutil
import sys

import pytest

sys.path.insert(0, os.path.dirname(__file__))
import occupancy as O                                   # noqa: E402

KiB = 1024
B200, H100, RTX = O.GPUS["B200"], O.GPUS["H100"], O.GPUS["RTX4080L"]


def test_lesson_worked_examples_b200():
    assert O.occupancy(B200, 256, 32)["occupancy"] == 1.0            # 32 regs = the 100 % budget (65,536 / 2,048)
    r = O.occupancy(B200, 256, 72)
    assert (r["blocks"], r["warps"], r["limiter"]) == (3, 24, "registers")
    assert O.occupancy(B200, 128, 64, 113 * KiB)["blocks"] == 2       # 113 KiB + 1 KiB reserve fits twice in 228 KiB
    assert O.occupancy(B200, 128, 64, 114 * KiB)["blocks"] == 1       # one more KiB halves occupancy
    assert O.occupancy(B200, 1024, 72)["limiter"] == "cannot launch"  # 72*32 regs x 32 warps > 65,536
    assert O.occupancy(B200, 1024, 64)["occupancy"] == 0.5
    fa4 = O.occupancy(B200, 512, 128, 200 * KiB)                      # FA4-like: 1 CTA, 16 warps, whole register file
    assert (fa4["blocks"], fa4["occupancy"]) == (1, 0.25)


def test_programming_guide_examples_cc10():
    assert O.occupancy(B200, 768, 32)["occupancy"] == 0.75            # 2 x 768 threads would exceed 2,048
    r = O.occupancy(B200, 32, 16)
    assert (r["occupancy"], r["limiter"]) == (0.5, "blocks")          # 32-block limit with 1-warp blocks
    assert O.occupancy(B200, 64, 16)["occupancy"] == 1.0


def test_register_cliffs_256_threads():
    cliffs = {32: 1.0, 33: .75, 40: .75, 41: .625, 48: .625, 49: .5, 64: .5, 65: .375, 80: .375,
              81: .25, 128: .25, 129: .125, 255: .125}
    for regs, occ in cliffs.items():
        assert O.occupancy(H100, 256, regs)["occupancy"] == occ, regs
    assert O.occupancy(H100, 256, 37)["regs_alloc_per_thread"] == 40  # 37 regs are allocated as 40


def test_same_kernel_different_occupancy_per_gpu():
    # 1,024-thread blocks with 37 registers: one block per SM everywhere, but 48 vs 64 max warps
    assert round(O.occupancy(RTX, 1024, 37)["occupancy"], 3) == 0.667
    assert O.occupancy(H100, 1024, 37)["occupancy"] == 0.5


def test_littles_law_numbers():
    assert abs(O.bytes_in_flight_per_sm(B200, 600e-9) - 32.4e3) < 0.1e3
    assert abs(O.threads_needed_per_sm(B200, 600e-9, 16) - 2027) < 2  # 16 B/thread needs ~99 % occupancy
    assert O.threads_needed_per_sm(B200, 600e-9, 4) > 2048            # 4 B/thread cannot saturate B200
    assert abs(O.achievable_bw(B200, 600e-9, 4, 1.0) / 8e12 - 0.25) < 0.01
    assert abs(O.bytes_in_flight_per_sm(H100, 374e-9) - 9.49e3) < 0.05e3


def test_waves_nvidia_a100_example_and_kolibri():
    a = O.waves(2304, 1536, 256, 128, 108)
    b = O.waves(2304, 1544, 256, 128, 108)
    assert (a["tiles"], a["full_waves"], b["tiles"], b["full_waves"], b["last_wave_busy"]) == (108, 1, 117, 2, 9)
    eff = {k: O.waves(M, N, 256, 256, 74) for k, (M, N, K) in O.KOLIBRI_GEMMS.items()}
    assert round(eff["Q projection"]["wave_eff"], 3) == 0.988
    assert round(eff["K (or V) projection alone"]["wave_eff"], 3) == 0.865
    assert round(eff["fused QKV"]["wave_eff"], 3) == 0.995
    assert round(eff["one expert gate+up"]["wave_eff"], 3) == 0.649
    assert round(eff["one expert wgrad (down)"]["waves"], 2) == 0.27
    grouped = O.waves(48 * 6144, 1024, 256, 256, 74)                  # 48 local experts in one launch
    assert round(grouped["wave_eff"], 3) == 0.988
    assert O.streamk_eff(6144, 1024, 2560, 256, 256, 64, 74) > 0.99    # Stream-K fixes the lone expert's tail


@pytest.mark.skipif(shutil.which("nvidia-smi") is None or not os.path.exists(os.environ.get(
    "NVCC", "/usr/local/cuda-12.4/bin/nvcc")), reason="needs an NVIDIA GPU and nvcc")
def test_calculator_matches_cuda_occupancy_api():
    import run_cuda
    rows = [r for r in run_cuda.run("occ") if r[0] == "OCC"]
    assert len(rows) > 200
    for _, name, regs, static_smem, threads, dyn_smem, api_blocks in rows:
        mine = O.occupancy(RTX, int(threads), int(regs), int(static_smem) + int(dyn_smem))["blocks"]
        assert mine == int(api_blocks), (name, regs, threads, dyn_smem)
