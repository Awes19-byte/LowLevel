# T09 — Fusion, kernel by kernel (hands-on)

Small, tested code for Lesson 09 of the Training track (interview questions R9, C10, C9, M6).

| File | What it shows |
|---|---|
| `fused_linear_ce.py` | LM head + cross-entropy that never materialises the `[T, V]` logits. `LinearCrossEntropy` is a custom `torch.autograd.Function`: the forward walks token chunks and vocabulary blocks with an **online log-sum-exp** (running max `m`, running sum `s`) and saves only `h`, `W`, labels and one fp32 LSE per token; the **custom backward recomputes** each logit block, forms `softmax - onehot`, and accumulates `dh` and an fp32 `dW` (Cut-Cross-Entropy style, 4 GEMMs). `LinearCrossEntropyGradInForward` is the Liger-FLCE style (gradients computed in the forward, 3 GEMMs). Both support `ignore_index=-100`, mean over valid tokens, and an optional z-loss (`z * LSE^2`). No host syncs. |
| `bench_flce.py` | Peak memory and time on the GPU: naive vs the chunked variants. |
| `kolibri_ledger.py` | The kernel ledger of one Kolibri-1 block (forward, one micro-step, one GPU): FLOPs, HBM bytes and kernel launches per op, eager vs fused, roofline time on a B200. The lesson's widget mirrors these formulas. |
| `qk_norm_rope.py` | Kolibri-shaped per-head QK-RMSNorm + RoPE (48 q heads, 4 kv heads, d_head 128), written the HF way (eager: ~10 kernels each for norm and RoPE) vs `torch.compile(fullgraph=True)` (one fused kernel). Benchmark only (M6). |
| `test_t09_flce.py` | 18 tests: loss and both gradients vs naive in fp32 (6 chunkings incl. non-dividing ones), z-loss, float64 `gradcheck`, `grad_output` scaling, all-ignored batch (0, not NaN), "nothing of size T x V is saved" (via `saved_tensors_hooks`), large-logit stability, Liger's chunk rule, bf16 on GPU, no host sync on GPU, and the peak-memory comparison. |
| `test_t09_ledger.py` | 5 tests pinning the numbers the lesson prints (12.6 GB logits, 64.1 → 20.9 GB per layer, 84 → 16 kernels, ...). |

## Run

```bash
cd /home/o-mahfoudhi/PycharmProjects/LowLevel
/home/o-mahfoudhi/anaconda3/envs/Experiment/bin/python -m pytest Training/T09_fusion -q    # 23 passed, ~10 s
cd Training/T09_fusion
/home/o-mahfoudhi/anaconda3/envs/Experiment/bin/python fused_linear_ce.py   # CPU demo: matches naive
/home/o-mahfoudhi/anaconda3/envs/Experiment/bin/python bench_flce.py        # GPU: memory + time
/home/o-mahfoudhi/anaconda3/envs/Experiment/bin/python kolibri_ledger.py    # the Kolibri block ledger
```
GPU tests skip without CUDA and stay below ~1.7 GB of GPU memory.

## Expected output (PyTorch 2.13.0+cu130, RTX 4080 Laptop)

```
T=4096 tokens, H=1024, V=32768, bf16 inputs; bf16 logits would be 256 MiB, fp32 512 MiB; fp32 dW alone 128 MiB
naive (full logits)                          peak +   1544 MiB    24.58 ms  loss 10.89598
chunked, recompute (1024 tok, full rows)     peak +    524 MiB    43.96 ms  loss 10.89598
chunked, recompute (1024 tok x 8192 vocab)   peak +    252 MiB    29.57 ms  loss 10.89598
chunked, grads in forward (Liger style)      peak +    520 MiB    40.44 ms  loss 10.89598
```

```
$ python qk_norm_rope.py
T=8192: q+k = 54.5 M elements, minimum traffic 218 MB
eager     7.625 ms  (   29 GB/s of useful traffic)
compiled  0.655 ms  (  333 GB/s)   speed-up 11.6x   max|diff| 0.0625
```

What to notice:

1. **Naive holds about 12 bytes per logit at its peak** (1,544 MiB = 6.0 x the 256 MiB bf16 logits): the bf16
   logits, their fp32 copy, the fp32 gradient and the bf16 gradient. At Kolibri's 49,152 x 128,000 that would be
   ~75 GB.
2. **Blocked recompute peaks at 252 MiB, 6.1x less.** Most of what is left is the LM-head weight gradient (128 MiB
   fp32 accumulator + its 64 MiB bf16 result), which no algorithm can avoid. Shrink the blocks further and the peak
   tends to that floor.
3. **QK-norm + RoPE: 11.6x from fusion alone.** The eager time implies ~3 GB of traffic at ~400 GB/s, i.e. about
   56 bytes per q/k element (36 for the fp32-upcast norm, 20 for RoPE's slice/neg/cat/mul/add), which is exactly the
   ledger's eager count; the fused kernel moves 4 bytes per element. (`max|diff|` is bf16 rounding: eager rounds
   after every op, the fused kernel keeps fp32 in registers.)
4. **For the chunked loss, time is not the win.** These are Python loops of cuBLAS calls plus elementwise passes, and the recompute
   adds a fourth GEMM. Smaller vocabulary blocks were *faster* than full rows because each 32 MiB block stays in the
   48 MB L2. That is the step towards Cut Cross-Entropy, which keeps each block in SRAM and so also removes the
   traffic. Timings vary ±2x on this shared laptop GPU; the memory numbers are exact and repeatable.

## What this code is not

It is not a fused GPU kernel: each block is still written to and read from memory by separate cuBLAS and
elementwise launches. A production kernel (Liger's FLCE in Triton, Apple's CCE, Megatron/TE fused CE) does the
softmax and gradient inside the matmul's epilogue and, in CCE's case, skips gradient blocks whose softmax values are
all below 2^-12. Under tensor parallelism the vocabulary is sharded and the LSE needs an all-reduce of the per-rank
max and sum (vocab-parallel cross-entropy).
