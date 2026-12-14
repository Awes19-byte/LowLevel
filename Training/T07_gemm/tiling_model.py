"""First-order model of one tiled GEMM on a B200 (the formulas behind Lesson 07's tiling explorer).

Every number here is derived from public constants (sources in Lesson 07 / research notes R07, R22):
  * 148 SMs; dense tensor-core rate 8,192 BF16 (16,384 FP8) FLOP per clock per SM;
  * shared memory (SMEM) feeds 128 bytes per clock per SM; 227 KiB SMEM per block; TMEM = 512 columns;
  * the spec peak 2.25 PFLOP/s implies a clock of 2.25e15 / (148 * 8192) = 1.856 GHz;
  * the throughput ceiling is the measured *sustained* max matmul at the 1 kW cap
    (Stas Bekman MSMF: 1,439 TFLOP/s BF16, 2,788 FP8);
  * HBM 8 TB/s, ~600 ns baseline HBM latency (SemiAnalysis via J. Huang).
Assumptions (labelled in the lesson): BK = 128 bytes of K per stage; the epilogue stages a (rows x 64) bf16 sub-tile in SMEM; the output tile
is written at a fair share of HBM bandwidth (8 TB/s / 148 SMs); MXFP8 scale factors take 4 + 8*BN/256 TMEM
columns (Colfax's 128x256 example: 4 + 8).  It is a teaching model, not a simulator.
"""
from math import ceil

SMS = 148
F_SM = {"bf16": 8192, "fp8": 16384, "mxfp8": 16384}          # FLOP / clk / SM
ELEM_BYTES = {"bf16": 2, "fp8": 1, "mxfp8": 1}
CEILING = {"bf16": 1.439e15, "fp8": 2.788e15, "mxfp8": 2.788e15}  # sustained FLOP/s (MSMF)
SMEM_BW = 128                     # bytes / clk / SM
SMEM_BLOCK = 227 * 1024           # bytes per block (opt-in max)
TMEM_COLS = 512
HBM_BW = 8e12                     # bytes / s
CLK = 2.25e15 / (SMS * 8192)      # 1.856e9 Hz
LAT_NS = 600.0                    # HBM latency used for Little's law
EPI_COLS = 64                     # epilogue SMEM staging = rows x 64 x bf16

# Tile presets that match tcgen05 instruction shapes: (BM, BN, CTAs that share one MMA)
TILES = {
    "128x128": (128, 128, 1),
    "128x256": (128, 256, 1),
    "256x256": (256, 256, 2),     # CTA pair: each SM computes 128 x 256, holds half of B
    "256x128": (256, 128, 2),
    "64x256": (64, 256, 1),       # M = 64 uses half the datapath (~50% of peak)
}


def gemm_model(M, N, K, tile="256x256", bk=None, stages=4, dtype="bf16", splitk=1, groups=1, persistent=True):
    bm, bn, cta = TILES[tile]
    b, F = ELEM_BYTES[dtype], F_SM[dtype]
    bk = bk or 128 // b             # one 128-byte swizzle row of K per stage: 64 (BF16) or 128 (FP8)
    eta_inst = 0.5 if (cta == 1 and bm == 64) else 1.0
    mc = bm // cta                 # output rows each SM computes
    ma = bm // cta                 # rows of A each SM holds per stage
    nb = bn // cta                 # columns of B each SM holds per stage (2-CTA: half each)
    stage = (ma + nb) * bk * b     # SMEM bytes per pipeline stage per SM
    epi = mc * EPI_COLS * 2
    smem = stages * stage + epi
    max_stages = (SMEM_BLOCK - epi) // stage
    t_mma = 2 * mc * bn * bk / (F * eta_inst)      # clocks of MMA per stage (M = 64 runs at half rate)
    t_smem = b * bk * (ma + nb) / SMEM_BW          # clocks to read that stage's operands from SMEM
    ratio = t_smem / t_mma                         # > 1: tensor core waits on SMEM
    ai_tile = 2 * mc * bn / (b * (ma + nb))        # FLOP per operand byte loaded into the SM
    lat = LAT_NS * 1e-9 * CLK                      # latency in clocks
    s_need = 1 + ceil(lat / t_mma)                 # Little's law
    eta_pipe = min(1.0, stages * t_mma / (lat + t_mma))
    eta_feed = min(1.0, 1.0 / ratio)
    scale_cols = (4 + 8 * bn / 256) if dtype == "mxfp8" else 0
    tmem_double = 2 * bn + scale_cols
    double_buffer = persistent and tmem_double <= TMEM_COLS
    tmem_used = tmem_double if double_buffer else bn + scale_cols
    units = SMS // cta                             # CTAs (1-CTA) or CTA pairs (2-CTA) per wave
    tiles_one = ceil(M / bm) * ceil(N / bn)
    tiles = tiles_one * groups * splitk
    waves = ceil(tiles / units)
    eta_wave = tiles / (waves * units)
    eta_tile = (M * N * K) / (ceil(M / bm) * bm * ceil(N / bn) * bn * ceil(K / bk) * bk)
    k_iters = ceil(ceil(K / bk) / splitk)
    t_main = k_iters * t_mma / CLK                 # seconds of MMA per tile
    out_bytes = 4 if splitk > 1 else 2             # split-K writes fp32 partials
    t_epi = mc * bn * out_bytes / (HBM_BW / SMS)   # seconds to drain + store one SM's tile
    eta_epi = t_main / max(t_main, t_epi) if double_buffer else t_main / (t_main + t_epi)
    flops = 2 * M * N * K * groups
    eta = eta_wave * eta_tile * eta_inst * eta_feed * eta_pipe * eta_epi
    t_red = ((2 * splitk * M * N * 4 + M * N * 2) * groups / HBM_BW) if splitk > 1 else 0.0   # write + read FP32 partials, write C
    t_hbm = groups * (b * (M * K + K * N) + 2 * M * N) / HBM_BW   # minimal HBM traffic (BF16 output)
    t_comp = flops / (CEILING[dtype] * eta)
    t_total = max(t_comp, t_hbm) + t_red
    feed_bw = CEILING[dtype] / ai_tile             # operand bytes/s the SMs pull at the ceiling
    return dict(stage=stage, epi=epi, smem=smem, max_stages=max_stages, smem_ok=smem <= SMEM_BLOCK,
                t_mma=t_mma, t_smem=t_smem, ratio=ratio, ai_tile=ai_tile, s_need=s_need,
                eta_pipe=eta_pipe, eta_feed=eta_feed, eta_inst=eta_inst, tmem_used=tmem_used,
                double_buffer=double_buffer, units=units, tiles=tiles, waves=waves, eta_wave=eta_wave,
                eta_tile=eta_tile, k_iters=k_iters, t_main=t_main, t_epi=t_epi, eta_epi=eta_epi,
                eta=eta, t_red=t_red, t_comp=t_comp, t_hbm=t_hbm, t_total=t_total,
                bound='HBM' if t_hbm > t_comp else 'compute', tflops=flops / t_total / 1e12, feed_bw=feed_bw,
                l2_hit_min=max(0.0, 1 - HBM_BW / feed_bw))


def wave_efficiency(tiles, units):
    waves = ceil(tiles / units)
    return tiles / (waves * units)


def gemm_ai(M, N, K, elem_bytes=2, out_bytes=2):
    """Arithmetic intensity with minimal HBM traffic: read A and B once, write C once."""
    return 2 * M * N * K / (elem_bytes * (M * K + K * N) + out_bytes * M * N)
