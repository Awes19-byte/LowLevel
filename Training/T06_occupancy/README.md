# T06 — Occupancy, latency hiding and launch overhead (hands-on)

Companion code for Lesson 06 of the Training track. Everything runs on the local RTX 4080 Laptop GPU
(Ada, CC 8.9, 58 SMs, 432 GB/s theoretical GDDR6). The Triton tensor-core probe also cross-compiles for
sm_90 (Hopper) and sm_100 (Blackwell) without those GPUs.

| File | What it shows |
|---|---|
| `occupancy.py` | Occupancy calculator that mirrors NVIDIA's `cuda_occupancy.h` (256-register warp granularity, 4 sub-partitions, 1 KiB smem reserve, 128 B smem granularity, launch-failure rule), plus Little's law and wave/Stream-K efficiency for Kolibri-1 GEMM shapes on B200. |
| `kernels.cu` + `run_cuda.py` | CUDA kernels and a runner: one-shot copies that put 4–64 B in flight per thread at forced occupancies (Little's law), grid-stride copies at different grid sizes and vector widths, a bf16 SwiGLU (scalar vs 16-byte + bf16x2 + exp2 + fast divide), three softmax variants (3, 2 and 1 DRAM passes), and one register-hungry kernel compiled three ways (free, `__launch_bounds__(256,6)`, `__maxnreg__(32)`). `check` mode verifies every kernel against a CPU reference; `occ` mode dumps `cudaOccupancyMaxActiveBlocksPerMultiprocessor` for the calculator test. |
| `bw_triton.py` | The same bandwidth story in Triton: BLOCK / num_warps sets bytes per thread, a persistent (grid-stride) copy with few programs shows Little's law, and a fused bf16 SwiGLU. |
| `snippets.cu` + `sass_probe.py` | Tiny kernels whose SASS answers interview questions: `LDG.E` vs `LDG.E.128`, IEEE `expf` vs folded `exp2f`, IEEE `/` (114 instructions with a `CALL`) vs `__fdividef`, packed `HFMA2.BF16_V2`, a double literal that adds `DMUL` + `F2F`, 5 `SHFL.BFLY` for a warp sum, local memory without "spills". Triton GEMM tiles compiled for sm_89/90/100 show `HMMA` → `HGMMA` → `UTCHMMA`, and that missing 16-byte alignment turns `LDGSTS.128` into 2-byte loads. |
| `launch_overhead.py` | 80 tiny eager kernels vs one CUDA graph vs one fused Triton kernel. |

## Run

```bash
cd /home/o-mahfoudhi/PycharmProjects/LowLevel
PY=/home/o-mahfoudhi/anaconda3/envs/Experiment/bin/python
$PY -m pytest Training/T06_occupancy -q          # 20 passed in ~15 s (GPU/nvcc tests skip without them)
cd Training/T06_occupancy
$PY occupancy.py          # worked occupancy examples, Little's law and Kolibri waves on B200
$PY run_cuda.py bench     # bandwidth / registers / softmax tables (~20 s)
$PY bw_triton.py          # Triton bandwidth sweep
$PY sass_probe.py         # SASS facts
$PY launch_overhead.py    # eager vs graph vs fused
```

Set `T06_SKIP_PERF=1` to skip the timing tests. They assert only ratios between kernels measured back to back
(for example "16 B per thread beats 4 B per thread by > 1.8x at 8 % occupancy"), never absolute GB/s, because the
GPU and CPU are shared with other jobs.

## Expected output (RTX 4080 Laptop, 2026-11-10; idle GPU, heavily loaded CPU)

Little's law (one-shot copy, 128-thread blocks, occupancy forced with unused dynamic shared memory):

| bytes in flight per thread | 8.3 % occ. | 16.7 % | 25 % | 33 % | 50 % | 100 % |
|---|---|---|---|---|---|---|
| 4 B (1 float) | 112 GB/s | 216 | 306 | 365 | 400 | 383 |
| 8 B | 221 | 370 | 403 | 381 | 382 | 381 |
| 16 B (float4) | 358 | 410 | 383 | 386 | 382 | 380 |
| 64 B (4 x float4) | 383 | 383 | 380 | 379 | 383 | 387 |

Other results:
- Grid-stride copy, grid = 1/8 of one wave of resident blocks: `float` 254 GB/s, `float4` 391 GB/s; with >= 1/2 wave both reach 384–393 GB/s (89–91 % of 432).
- SwiGLU bf16: scalar 387 GB/s, 16-byte + bf16x2 396 GB/s (92 %); Triton 392–404 GB/s.
- Triton persistent copy with 29 programs (half the SMs): 4 B/thread 83 GB/s, 32 B/thread 365 GB/s.
- Softmax at 16,384 columns (useful bytes = one read + one write): 3-pass 200 GB/s (46 %), 2-pass online 263 GB/s (61 %), 1-pass with the row in registers 383 GB/s (89 %). At 1,024 columns all three are ~390 GB/s because re-reads hit cache.
- Register budget: free 72 registers, 50 % occupancy, 0.178 ms; `__launch_bounds__(256,6)` 40 registers, 428 B spill stores, 100 % occupancy, 2.32 ms (13x slower); `__maxnreg__(32)` 2.70 ms.
- Launch overhead (80 kernels on 4,096 floats): eager 3.9–14.7 us per kernel (CPU-bound, swings with host load), CUDA graph 1.16 us per kernel (stable), one fused kernel 1.4–1.7 us of GPU time (but 16–58 us to launch from Python under load).
- Triton 128x128 GEMM tile registers per thread: sm_89 232, sm_90 160, sm_100 146 (Blackwell accumulates in Tensor Memory).

Numbers vary with clocks and load; the shapes of the curves are the lesson.
