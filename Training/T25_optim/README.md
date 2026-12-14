# T25 — Optimizers at scale (hands-on)

Companion code for Lesson 25 of the Training track ("Optimizers at scale: AdamW, Muon and the training loop").
Everything runs on a laptop: the distributed parts use 2–4 CPU processes with the `gloo` backend, and the
benchmark needs any CUDA GPU (tests skip it otherwise).

| File | What it shows |
|---|---|
| `muon.py` | Newton–Schulz (quintic, coefficients 3.4445, −4.7750, 2.0315) for one matrix or a batch; `sigma_map` (what NS does to one singular value); `ns_flops`; the three per-shape LR conventions; `KolibriMuon` = Nesterov momentum 0.95 → NS5 → spectral scale √(d_out/d_in), with weight decay applied **independently of the LR** (Kolibri-1: W ← W·(1 − 2⁻¹²)) or coupled to it (PyTorch convention). 3-D `[E, out, in]` parameters are treated as E matrices (batched NS). |
| `grad_norm.py` | The global gradient norm for clipping when gradients are sharded: square local shards, SUM-all-reduce over the group that *partitions* each parameter group, never over a replicate dimension. Two 4-rank gloo layouts (Kolibri-style: EP borrows the FSDP ranks; Megatron-style: dense replicated across EP) and a one-process simulation of Kolibri's real 768-rank mesh (DP6 × FSDP16 × EP8, TorchTitan rank order). |
| `loss_norm.py` | Loss normalisation with masking + GA + DP: dividing by the **global** target-token count vs the per-micro-batch mean (the 2024 Hugging Face Trainer bug), and the 1/DP scale bug that AdamW cannot see. |
| `dist_muon.py` | Distributed Muon on FSDP-style dim-0 row shards (4 gloo processes): owner ranks gather the rows of a matrix, run NS on the whole matrix and send each rank its rows of the result. Two variants: per-matrix gather/scatter (2 collectives per matrix) and one all-to-all each way with batched NS per shape (Dion-style megabatch). Both are checked bit-exact against NS on the full matrix. `assign_owners()` compares index round-robin with LPT balancing on Kolibri-1's 350 dense Muon matrices. |
| `bench_optim.py` | GPU micro-benchmarks: AdamW for-loop vs foreach vs fused; Newton–Schulz looped vs batched for many small matrices. |

## Run

From the project root, with the `Experiment` env:

```
/home/o-mahfoudhi/anaconda3/envs/Experiment/bin/python -m pytest Training/T25_optim -q      # 24 tests, ~20 s
cd Training/T25_optim
/home/o-mahfoudhi/anaconda3/envs/Experiment/bin/python muon.py
/home/o-mahfoudhi/anaconda3/envs/Experiment/bin/python grad_norm.py
/home/o-mahfoudhi/anaconda3/envs/Experiment/bin/python loss_norm.py
/home/o-mahfoudhi/anaconda3/envs/Experiment/bin/python dist_muon.py
/home/o-mahfoudhi/anaconda3/envs/Experiment/bin/python bench_optim.py
```

## Expected output (measured 2026-11-10, torch 2.13.0+cu130, RTX 4080 Laptop GPU)

`muon.py`
```
input  sigma range: 1.0e-03 .. 1.0e+00  (condition number 1000)
NS5 bf16 sigma range: 0.109 .. 1.203  median 0.761
sigma_map, 5 steps: [0.471, 0.699, 0.712, 0.765, 0.696]
NS5 FLOPs for one 512x2560 expert matrix: 1.476e+10
```
The tiniest directions (σ ≈ 1.6·10⁻⁴ of the Frobenius norm) only reach 0.11: five steps can amplify a
singular value by at most 3.4445⁵ ≈ 485×. "Approximately orthogonal" is the honest description.

`grad_norm.py`
```
kolibri   reference 32.894531 | grouped {32.894531} | naive world sum {46.519894}     # sqrt(2) x
megatron  reference 32.894531 | grouped {32.894531} | naive world sum {43.53109}      # dense counted twice
Kolibri mesh (768 ranks): correct/ref = 1.0000, world-sum/ref = 2.4495 (sqrt(6)), rail-only/ref 0.324..0.372
```

`loss_norm.py` (DP = 2 × GA = 2, sequences with 8, 1, 5 and 2 valid targets)
```
global_tokens      max rel. grad error vs reference 1.07e-07   grad-norm ratio 1.000
mean_of_means      max rel. grad error vs reference 1.28e+00   grad-norm ratio 1.310
global_tokens_avg  max rel. grad error vs reference 5.00e-01   grad-norm ratio 0.500   (AdamW update identical)
```

`dist_muon.py` (4 gloo ranks, 8 small matrices)
```
rank 0: gather_scatter: exact=True collectives=16 sent=27264 B  all_to_all: exact=True collectives=2 sent=27264 B
...
Kolibri dense Muon matrices (350) on 128 owners, index: makespan 1.961e+12 FLOP, mean 7.891e+11, max/mean 2.49
Kolibri dense Muon matrices (350) on 128 owners, lpt  : makespan 9.731e+11 FLOP, mean 7.891e+11, max/mean 1.23
```
Same bytes, 2 collectives instead of 2 per matrix. With LPT the makespan equals one 6144x2560 Q (or O) matrix:
100 big matrices on 128 owners cannot be split further.

`bench_optim.py` (medians of 50 CUDA-event timings; they vary by ~10-20% run to run on a laptop)
```
AdamW 300 small tensors x 16k  forloop   10.11 ms | foreach  1.83 ms | fused 0.85 ms
AdamW 4 big tensors x 16.8M    forloop   13.81 ms | foreach 13.69 ms | fused 4.85 ms   (28 B/param at 388 GB/s)
NS5 bf16, 96 x [512, 2560]   looped 41.3 ms | batched 43.8 ms   (~34 TFLOP/s: each GEMM already fills 58 SMs)
NS5 bf16, 450 x [128, 640]   looped 113.1 ms | batched 9.5 ms   (launch-bound when looped)
```

## What is *not* here

`dist_muon.py` shows the communication pattern on CPU with plain tensors. Production versions (Dion, TorchTitan
DistMuon, MatrixFSDP) work on FSDP2 `DTensor` shards, overlap the all-to-alls with compute and pad uneven shards;
they need multiple GPUs, and the lesson labels such code as a sketch.
