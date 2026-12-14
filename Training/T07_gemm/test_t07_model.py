"""CPU tests: the B200 tiling model behind Lesson 07's explorer and the grouped-GEMM scheduling model.

Every number asserted here is quoted in the lesson; if a test fails, the lesson text is wrong too.
"""
from math import ceil, isclose

import pytest

from grouped import (group_tiles, makespan_dynamic, makespan_static, padding_waste, prefix_starts,
                     static_schedule)
from tiling_model import CLK, gemm_ai, gemm_model, wave_efficiency


def test_clock_implied_by_spec_peak():
    # 2.25 PFLOP/s / (148 SMs x 8,192 FLOP/clk) = 1.856 GHz
    assert isclose(CLK, 1.856e9, rel_tol=1e-3)


@pytest.mark.parametrize("tile, ratio", [("128x128", 1.0), ("128x256", 0.75), ("256x128", 0.75), ("256x256", 0.5)])
def test_smem_to_mma_cycle_ratio(tile, ratio):
    # SMEM/MMA = 64 (M + N) / (M N) for one SM (BF16); a CTA pair halves the B operand each SM reads.
    assert isclose(gemm_model(8192, 8192, 8192, tile=tile)["ratio"], ratio, rel_tol=1e-9)


def test_tile_intensity_and_stage_size():
    m = gemm_model(8192, 8192, 8192, tile="256x256", bk=64, stages=4)
    assert m["ai_tile"] == 128                    # FLOP per operand byte per SM
    assert m["stage"] == 32 * 1024                # (128 rows of A + 128 cols of B) x 64 x 2 B
    assert m["t_mma"] == 512                      # 2*128*256*64 / 8192 clocks per stage
    assert m["smem"] == 4 * 32 * 1024 + 128 * 64 * 2
    assert m["max_stages"] == 6                   # (227 KiB - 16 KiB epilogue) // 32 KiB
    one = gemm_model(8192, 8192, 8192, tile="128x256", bk=64)
    assert one["stage"] == 48 * 1024 and isclose(one["ai_tile"], 85.33, rel_tol=1e-3)


def test_m64_runs_at_half_rate():
    assert gemm_model(4096, 4096, 4096, tile="64x256")["eta_inst"] == 0.5


def test_wave_quantisation():
    # A100 example from NVIDIA's guide: 117 tiles on 108 SMs -> a 9-tile tail wave
    assert isclose(wave_efficiency(117, 108), 117 / 216)
    # B200, CTA pairs: 74 units per wave
    m = gemm_model(4096, 4096, 4096, tile="256x256")
    assert m["units"] == 74 and m["tiles"] == 256 and m["waves"] == 4
    assert isclose(m["eta_wave"], 256 / 296)


def test_tmem_double_buffer_rule():
    assert gemm_model(8192, 8192, 8192, tile="256x256", dtype="bf16")["double_buffer"]          # 2 x 256 = 512 cols
    assert not gemm_model(8192, 8192, 8192, tile="256x256", dtype="mxfp8")["double_buffer"]     # + 12 scale cols


def test_kolibri_expert_intensity():
    # Fused gate+up and down-projection of one expert at 6,144 tokens (balanced EP8), BF16 in/out.
    assert round(gemm_ai(6144, 1024, 2560)) == 654
    assert round(gemm_ai(6144, 2560, 512)) == 399
    assert round(2560 * 512 / (2560 + 512)) == 427           # the M -> infinity ceiling NK/(N+K)


def test_split_k_trades_waves_for_traffic():
    base = gemm_model(1024, 1024, 16384, tile="256x256")
    split = gemm_model(1024, 1024, 16384, tile="256x256", splitk=4)
    assert base["tiles"] == 16 and split["tiles"] == 64
    assert split["eta_wave"] > base["eta_wave"] and split["t_red"] > 0
    assert split["t_total"] < base["t_total"]


def test_group_scheduler_covers_every_tile_once():
    m_sizes = [300, 0, 129, 7, 1024, 0, 0, 513]          # uneven experts, some empty
    N, BM, BN, ctas = 768, 128, 256, 5
    sched = static_schedule(m_sizes, N, BM, BN, ctas)
    seen = sorted(t for per_cta in sched for t in per_cta)
    want = sorted((g, mt, nt) for g, m in enumerate(m_sizes)
                  for mt in range(ceil(m / BM)) for nt in range(ceil(N / BN)))
    assert seen == want
    tiles = group_tiles(m_sizes, N, BM, BN)
    assert prefix_starts(tiles)[1] == sum(tiles) == len(want)


def test_dynamic_scheduling_beats_static_on_uneven_work():
    costs = [8.0] * 4 + [1.0] * 60          # e.g. weight-grad tiles whose K = tokens per expert
    assert makespan_dynamic(costs, 16) < makespan_static(costs, 16)
    assert makespan_dynamic([1.0] * 64, 16) == makespan_static([1.0] * 64, 16) == 4.0


def test_padding_waste():
    assert padding_waste([128, 256], 128) == 0.0
    assert isclose(padding_waste([1, 129], 128), (128 + 256 - 130) / 130)
