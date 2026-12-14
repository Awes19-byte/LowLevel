# T10 — Writing custom kernels (hands-on)

Four Triton kernels that a pre-training stack really uses, each wired into PyTorch correctly, validated the
way Lesson 10 describes, and benchmarked with an honest harness. Everything runs on the local
RTX 4080 Laptop (Ada, sm_89). Nothing here needs Hopper or Blackwell; the Blackwell-only parts of the
lesson (TMEM, tcgen05, 2-CTA MMA, block-scaled MMA) are not exercised.

| File | What it shows |
|---|---|
| `t10_rmsnorm.py` | Fused residual-add + RMSNorm, forward **and** backward. One program per row, the whole row in registers, fp32 accumulation, masks for any width, dW reduced through per-program partial sums (no atomics, so bitwise deterministic). Wrapped twice: `torch.library.custom_op` + `register_fake` + `register_autograd` (opaque but traceable by `torch.compile`), and a classic `torch.autograd.Function` (shows `save_for_backward`, `mark_non_differentiable`, `set_materialize_grads(False)`, `once_differentiable`). The kernel is dtype-generic, so `gradcheck` runs on the real kernel in float64. |
| `t10_softmax.py` | Row softmax two ways: whole row in registers (fast up to ~16k columns) and a looped online softmax (running max and sum, then a write pass) for 128k-vocabulary rows. Matches `torch.softmax` NaN/-inf semantics. |
| `t10_swiglu.py` | SwiGLU `silu(g) * u` as a compiler-visible `torch.library.triton_op` (+ `wrap_triton`), autotuned forward, backward that recomputes `sigmoid(g)` and saves only `(g, u)`. |
| `t10_mxfp8.py` | MXFP8 quantiser: per 1x32 block amax, power-of-two E8M0 scale rounded **up** (exact ceil(log2(amax/448)) from the exponent and mantissa bits, no division), E4M3 round-to-nearest-even. Bit-exact PyTorch reference, documented NaN/inf rule, and the 128x4 "blocked" scale layout Blackwell's block-scaled MMA reads. |
| `t10_bench.py` | The harness: warmup, CUDA events, L2 flush before every call, optional queue lead (`lead_ms`: a GPU-side `torch.cuda._sleep` so the CPU enqueues every timed call first), many repeats, median and p10/p90, GB/s against the measured copy bandwidth. `python t10_bench.py` prints the comparison table and the pitfalls demo. |
| `test_t10_*.py` | 49 tests: fp64 references with dtype-aware tolerances, odd widths (masks), 0-row inputs ("empty expert"), gradcheck in float64, `opcheck`, `torch.compile(fullgraph=True)` parity, saved-tensor bytes, bitwise determinism, NaN/inf propagation, bit-exact quantisation. |

## Run

```bash
cd /home/o-mahfoudhi/PycharmProjects/LowLevel
/home/o-mahfoudhi/anaconda3/envs/Experiment/bin/python -m pytest Training/T10_kernels -q   # ~5-10 s
cd Training/T10_kernels && /home/o-mahfoudhi/anaconda3/envs/Experiment/bin/python t10_bench.py   # ~1-2 min
```

GPU tests skip automatically without CUDA. Memory stays well under 2 GB (the benchmark peaks near 1.5 GB).

## What to expect from `t10_bench.py` (one run, RTX 4080 Laptop, measured copy bandwidth 379 GB/s)

| Kernel (bf16) | eager | `torch.compile` | Triton (this folder) |
|---|---|---|---|
| residual + RMSNorm fwd+bwd, 16384 x 2560 | 15.45 ms (11% of copy BW) | 2.19 ms (81%) | 2.17 ms (82%) |
| softmax fwd, 4096 x 8192 | 0.366 ms (97%) | — | 0.355 ms (100%) |
| softmax fwd, 256 x 128000 | 0.359 ms (96%) | — | row-in-registers 1.74 ms (20%, register spills); online 0.512 ms (68%) |
| SwiGLU fwd+bwd, 131072 x 512 | 4.85 ms (58%) | 2.80 ms (101%) | 2.79 ms (102%) |
| MXFP8 quantise, 16384 x 2560 | 5.83 ms (6%) | 0.338 ms (99%, bit-exact with ours) | 0.353–0.36 ms (93–95%) |

Pitfalls on the same RMSNorm forward (re-measured 2026-11-10 on a busy host, load average ~40, so the host
launch cost of the custom op varied between 85 and 215 us): CUDA events say 888-900 us; a CPU clock without
`synchronize` says 187-215 us (only the launch); a CPU clock with a sync at both ends says about 1,050 us. For a
1024-row (5 MB) input there are three different answers: L2 flushed 63-66 us (315-336 GB/s, DRAM speed); no
flush, GPU starved 105-165 us (the events time the CPU's launch, the GPU sits idle between calls); no flush with
the queue fed (`lead_ms=100`) 12.3-13.3 us = 1.6-1.7 TB/s, four times the 432 GB/s DRAM peak, because the data
sits in the 48 MB L2. The first call of a new shape took 69 ms with a cold Triton cache and 9.7 ms with a warm
on-disk cache, versus 229 us in steady state. A tile-size sweep of the MXFP8 kernel ranged from 33 to 360 GB/s.

The lesson's point in one line: hand kernels match `torch.compile` on standalone memory-bound ops, so the
real reasons to write one are fusion across boundaries the compiler cannot cross (GEMM epilogues, library or
communication kernels), control over what is saved for backward, exact numerics contracts, layouts such as
blocked MXFP8 scales, and hardware features the compiler does not expose.
