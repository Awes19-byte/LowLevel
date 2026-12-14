# T07 · Tensor cores & fast GEMMs — hands-on

Companion code for Lesson 07 of the Training track. Everything runs on the local RTX 4080 Laptop GPU
(Ada, sm_89, 58 SMs). Ada has `mma.sync` tensor cores and `cp.async`, but no TMA, wgmma, tcgen05 or TMEM,
so the Hopper/Blackwell parts of the lesson are modelled in pure Python (`tiling_model.py`) instead of run.

| File | What it shows |
|---|---|
| `triton_matmul.py` | A tiled GEMM in Triton: one program = one output tile, a pipelined K loop (`num_stages`), `tl.dot` on tensor cores, GROUP_M (L2-friendly) tile order, masked edges, and `triton.autotune` over 5 configs that all fit 99 KiB of SMEM. |
| `bench.py` | Autotuned Triton vs `torch.matmul` (cuBLAS) on Kolibri-1-shaped GEMMs, incl. small-K expert shapes, and the cuBLAS kernel name for each. |
| `cublas_pick.py` | Which kernel cuBLAS picks and what changes the pick: shape, pointer alignment, the bf16-reduction flag (split-K). Uses the profiler and `CUBLASLT_LOG_LEVEL=2`. |
| `lt_heuristics.cu` | cuBLASLt C API: ask the heuristic for its top-N algorithms, time each, save the 64-byte `cublasLtMatmulAlgo_t` of the fastest, reload and validate it (pinning). |
| `grouped.py` | MoE grouped GEMM: a model of a persistent group tile scheduler (static vs dynamic), padding waste, and the hidden host sync of `.tolist()` / `torch.bincount` vs device-side offsets into `F.grouped_mm`. |
| `tiling_model.py` | First-order B200 model used by the lesson's tiling explorer: SMEM per stage, SMEM/MMA cycle ratio, Little's-law stages, TMEM double buffering, waves on 148 SMs, split-K. |

## Run

```bash
cd /home/o-mahfoudhi/PycharmProjects/LowLevel
PY=/home/o-mahfoudhi/anaconda3/envs/Experiment/bin/python
$PY -m pytest Training/T07_gemm -q          # 36 tests, ~20 s (GPU tests skip without a GPU)
cd Training/T07_gemm
$PY bench.py                                 # ~15 s
$PY cublas_pick.py                           # ~15 s
$PY grouped.py
/usr/local/cuda-12.4/bin/nvcc -O2 -arch=sm_89 lt_heuristics.cu -lcublasLt -o /tmp/lt && /tmp/lt 6144 2560 512 8 32
```

## Expected output (measured 2026-11-10, torch 2.13.0+cu130, cuBLAS 13.1, Triton 3.7.1)

`bench.py` (bf16, TFLOP/s, `do_bench` median with L2 flush; laptop clocks drift, so ±10% run to run):

```
shape                                 M x N x K        cuBLAS   Triton  Triton/cuBLAS  Triton config
square 4096^3                         4096x4096x4096    67.0     63.3    0.94x   128x64x64 s3 w4
Q projection, one 16k sequence        16384x6144x2560   63.8     67.0    1.05x   128x128x32 s4 w4
expert gate+up (6,144 tokens)         6144x1024x2560    65.4     65.3    1.00x   64x128x32 s4 w4
expert down-proj, K = 512             6144x2560x512     63.3     63.9    1.01x   128x128x32 s4 w4
thin expert (768 tokens), K = 512     768x2560x512      39.3     49.0    1.25x   64x64x64 s3 w4
expert weight-grad, K = tokens        512x2560x6144     63.4     61.4    0.97x   64x128x32 s4 w4
```

* Every cuBLAS kernel was `ampere_bf16_s1688gemm_bf16_128x128_ldg8_f2f_stages_32x1_nn` (an sm_80 kernel reused on
  sm_89); the weight-grad shape adds a `Memset` first (split-K output zeroing).
* The thin-expert shape is wave quantisation: 128x128 tiles give 6 x 20 = 120 tiles. This cuBLAS kernel fits
  2 CTAs per SM (cuBLASLt reports `wavesCount` 1.03, i.e. 116 slots), so 4 tiles run as a tail wave on a nearly
  idle GPU. Triton's autotuner picked 64x64 (480 tiles, many even waves) and won by 25%. `lt_heuristics 768 2560 512`
  shows the same thing inside cuBLASLt: heuristic rank 0 (128x128, 66.7 µs) loses to rank 3 (128x64, 58.7 µs).

`cublas_pick.py`:

```
4096x4096x4096 -> ampere_bf16_s1688gemm_bf16_128x128_ldg8_f2f_stages_32x1_nn
  64x2560x512  -> ampere_bf16_s16816gemm_bf16_64x64_ldg8_f2f_stages_64x5_nn
     1x4096x4096 -> internal::gemvx::kernel<...>                       (GEMV, not a GEMM)
A offset by 2 bytes -> cutlass_75_tensorop_bf16_s1688gemm_bf16_256x128_nn_align1
cuBLASLt 256x256x65536, bf16 reduction allowed -> 64x128 tile, numSplitsK 7, REDUCTION_SCHEME_OUTPUT_TYPE
cuBLASLt 256x256x65536, fp32 reduction forced  -> 64x64 tile,  numSplitsK 3, REDUCTION_SCHEME_COMPUTE_TYPE
```

`grouped.py` (48 local experts as in Kolibri-1 with EP8, 8,192 routed rows):

```
syncs  offsets on device         : 0
syncs  torch.bincount(minlength) : 2     <- not sync-free on CUDA: its output size depends on max(idx)
syncs  host loop (.tolist())     : 1
syncs  F.grouped_mm(offs=...)    : 1     <- sm_89 runs _grouped_mm_fallback; the native CUTLASS kernel is sm90/sm100
padding waste at ~6144 rows/expert: BM=128 1.0%, BM=256 2.1%
padding waste at ~768 rows/expert:  BM=128 8.5%, BM=256 17.8%
```

`lt_heuristics 6144 2560 512 8 32` (cuBLASLt 12.4 from the toolkit; the same list came back from cuBLASLt 13.1):
the heuristic returned 7 candidates (algoId 5 and 21; tiles 128x128, 256x128, 64x256, 64x64, 128x64). Rank 0
(128x128, 272–355 µs depending on clock state) was not the fastest; rank 5 (64x64, 6 stages, 258 µs) was. With
`WORKSPACE_MIB=0` the candidate list changes (algoId 6 appears), because the heuristic only returns algorithms that
fit the workspace you offer. Timings on a laptop GPU vary by up to 30% between runs, so always re-time.

Also measured: `torch.cuda.tunable` (TunableOp) on CUDA in torch 2.13 offers only the `Default` candidate for
GEMMs (verbose log: "out of 2 candidates", both `Default`), so it does not enumerate cuBLASLt algorithms here.
