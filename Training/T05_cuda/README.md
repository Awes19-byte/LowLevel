# Lesson 05 hands-on: the CUDA programming model

Thirteen small CUDA C++ programs. Each one checks its own results and prints machine-readable lines:

```
CHECK  <what> PASS|FAIL           correctness (exit code 1 if any check fails)
RESULT <key> <value> <unit> ...   measurements
SUMMARY PASS|FAIL
```

| File | Question | What it shows |
|---|---|---|
| `transpose.cu` | R13, B5 | Naive transpose (strided writes) vs a shared-memory tile `[32][32]` (32-way bank conflicts) vs `[32][33]` (padded) vs an XOR swizzle; all verified element by element |
| `banks.cu` | B5 | Bank conflicts when shared memory *is* the bottleneck: time vs stride for 4-byte and 16-byte loads (degree = gcd(stride, 32)) |
| `coalesce.cu` | B4 | Strided and misaligned reads, and 4/8/16-byte loads at full and at very low occupancy |
| `divergence.cu` | B3 | Warp-uniform vs lane-varying branches, a 4-way switch, and the same work sorted by type |
| `warp.cu` | B9 | Warp sums with `__shfl_down_sync` / `__shfl_xor_sync`, `cg::reduce`, `__reduce_add_sync`, ballot/any/all, warp-aggregated atomics |
| `reduce.cu` | R13, B9, B10 | Harris 2007 kernels 1 and 3 vs a modern float4 + shuffle reduction vs CUB; one atomic per block (order varies) vs a fixed-order second pass (bitwise reproducible) |
| `atomics.cu` | B10 | Atomic throughput vs contention; float atomics give different bits run to run, integer atomics do not |
| `scan.cu` + `t05_scan.cuh` | R13 | Warp scan (`__shfl_up_sync`) → block scan → device-wide reduce-then-scan vs CUB's single-pass decoupled look-back |
| `moe_offsets.cu` | R13, B10 | MoE expert offsets for one Kolibri-sized micro-batch (49,152 tokens × top-6 of 384): histogram → exclusive scan → scatter (atomic cursor vs stable radix sort) |
| `streams.cu` | B7 | Legacy default stream vs non-blocking streams vs per-thread default stream; H2D copy/compute overlap with pinned vs pageable memory; `cudaStreamWaitEvent` |
| `unified.cu` | B19 | Managed memory: on-demand page faults vs prefetch vs `cudaMalloc`, and a CPU that "peeks" every step |
| `gridsync.cu` | B8 | Cooperative launch (co-residency limit) and the cost of `grid.sync()` vs one kernel launch per iteration |
| `barriers.cu` | B8 | Named barriers (`bar.arrive` / `bar.sync` with an ID) for a producer→consumer warp handoff; `cuda::barrier` (an mbarrier) + `cuda::memcpy_async` double buffering |

## Run

```bash
cd /home/o-mahfoudhi/PycharmProjects/LowLevel
/home/o-mahfoudhi/anaconda3/envs/Experiment/bin/python -m pytest Training/T05_cuda -q      # 13 tests, ~30 s
/home/o-mahfoudhi/anaconda3/envs/Experiment/bin/python Training/T05_cuda/run_all.py        # print every CHECK/RESULT
/home/o-mahfoudhi/anaconda3/envs/Experiment/bin/python Training/T05_cuda/run_all.py scan streams   # just these
```

Each file also builds on its own: `/usr/local/cuda-12.4/bin/nvcc -O3 -arch=sm_89 -std=c++17 -I . transpose.cu -o transpose && ./transpose`.
Environment variables: `NVCC` (path to nvcc), `T05_ARCH` (default `sm_89`). The tests skip when there is no nvcc or GPU.

## Expected output (RTX 4080 Laptop, sm_89, 432 GB/s GDDR6, nvcc 12.4)

Timing varies by a few percent from run to run (and more when other jobs share the GPU); correctness checks are exact.

| Program | Key results |
|---|---|
| transpose (4096², fp32) | copy 376 GB/s · naive 145 · tile[32][32] 359 · tile[32][33] 375 · swizzle 373 |
| banks (time vs stride 1) | stride 2: 0.99× · 4: 1.96× · 8: 3.90× · 16: 7.78× · 32: 15.5× · 33: 1.00× ; float4 stride 2: 1.99×, 4: 3.98× |
| coalesce | stride 1: 417 GB/s · 2: 210 · 4: 105 · 8–32: ~52 · offset 1 word: 415 ; at 4 warps/SM: float 172, float2 298, float4 378 |
| divergence | warp-uniform 1.00× · lane-varying 1.91× · 4-way 3.75× · sorted by type 0.99× |
| reduce (128 MiB) | Harris #1 133 GB/s · #3 191 · modern 413 · CUB 410 ; one-atomic-per-block: 10 distinct sums in 20 runs, two-pass: 1 |
| atomics | 1 address 0.54 G add/s · 32 addresses 13.5 · 64k addresses 104 · block-aggregated 103 ; float: 10/10 distinct, int64: 1/10 |
| scan (16M ints) | reduce-then-scan 129 GB/s (0.52 ms) · CUB 190 GB/s (0.35 ms) ≈ device-to-device memcpy 189 GB/s |
| moe_offsets | histogram 9 µs · 384-entry scan 4.5 µs · atomic scatter 71 µs (order varies) · radix sort 40 µs (deterministic) |
| streams | legacy default stream serialises: 47.9 ms vs 20.6 ms non-blocking ; 8 × 16 MiB pipeline: pinned 14.2 → 9.5 ms with 4 streams, pageable 17.2 → 13.2 ms ; host blocked 22 ms inside a pageable `cudaMemcpyAsync` vs 0.008 ms pinned |
| unified (256 MiB) | device 0.88 ms · faulting 48.5 ms (55×) · after prefetch 0.87 ms ; CPU peeking every step: 99 ms vs 1.5 ms per step |
| gridsync | 348 co-resident blocks max · grid.sync ≈ 0.9 µs · persistent iteration 1.33 µs vs relaunch 2.23 µs |
| barriers | named-barrier handoff PASS · pipelined memcpy_async sum ≈ 407 GB/s |

Notes. A 2-way bank conflict costs nothing on Ada because scalar shared loads already run at half rate (≈64 B/clk/SM);
on A100/H100/B200 (≈128 B/clk/SM) expect the full 2×. Nothing here needs Hopper or Blackwell: clusters, TMA and
`tcgen05` are shown in the lesson as sketches only.
