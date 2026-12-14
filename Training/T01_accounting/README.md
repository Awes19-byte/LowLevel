# T01 — The training step, accounted (hands-on)

Two small programs that back every number in Lesson 01 of the Training track.

| File | What it shows |
|---|---|
| `flops.py` | A FLOP/parameter accountant for dense and MoE decoder-only transformers (GQA, SwiGLU, sliding-window + global layers, untied/tied heads). `python flops.py` re-derives Kolibri-1's numbers from its model card: exact parameter counts, tokens/s/GPU, step time, micro-batch, FLOPs/token under three conventions, MFU four ways, and the LM-head share. It also recomputes Llama 3.1 405B, DeepSeek-V3 and PaLM MFUs from their published inputs. |
| `recompute_hfu.py` | MFU vs HFU, measured. Counts executed FLOPs with `torch.utils.flop_counter.FlopCounterMode` for a stack of MLP blocks with and without activation checkpointing, and (on a GPU) times them against a measured bf16 matmul ceiling. |
| `test_t01_accounting.py` | 10 tests (one needs CUDA): Kolibri totals and throughput, MFU values, the "6" in 6ND, the 4/3 (or 7/6) recompute factor, and how the FLOP counter treats causal attention. |

## Run

```bash
cd /home/o-mahfoudhi/PycharmProjects/LowLevel
/home/o-mahfoudhi/anaconda3/envs/Experiment/bin/python Training/T01_accounting/flops.py
/home/o-mahfoudhi/anaconda3/envs/Experiment/bin/python Training/T01_accounting/recompute_hfu.py
/home/o-mahfoudhi/anaconda3/envs/Experiment/bin/python -m pytest Training/T01_accounting -q   # 10 passed, ~2 s
```

## Expected output

`flops.py` (pure Python, deterministic):

```
Kolibri-1  total 78,103,074,560  active 3,457,573,120  (N for 6ND: 3,457,024,000)
tokens/step 75,497,472  total 1.9988e+13  micro-batch 3 seqs = 49,152 tokens per GPU per micro-step
wall-clock   14,164 tok/s/GPU  6.95 s/step
running      16,549 tok/s/GPU  5.94 s/step
FLOPs/token  6N 2.074e+10 | causal 2.827e+10 | TorchTitan 3.433e+10 | executed (HFU) 3.189e+10
LM head: 10.5% of backbone, 9.5% of linear, 7.0% of total | attention 26.6% (global layers carry 80% of it)
own count 5.651e+23 FLOPs vs reported 6.4e23
MFU vs 2.25 PF: official 20.2% | causal wall 17.8% / running 20.8% | TorchTitan wall 21.6% / running 25.3% | HFU running 23.5%
```

`recompute_hfu.py` on an RTX 4080 Laptop GPU (PyTorch 2.13, bf16, 8 blocks of d = 1024, f = 4096, 4,096 tokens):

```
no checkpointing                   executed FLOPs / (N x tokens) = 6.000
checkpoint, early stop (default)   executed FLOPs / (N x tokens) = 7.000
checkpoint, early stop off         executed FLOPs / (N x tokens) = 8.000
measured bf16 matmul ceiling on NVIDIA GeForce RTX 4080 Laptop GPU: 68.5 TFLOP/s
no checkpointing                    29.12 ms    140,642 tok/s  model  56.6 TF/s ( 83% 'MFU')  executed  56.6 TF/s ( 83% 'HFU')
checkpoint, early stop (default)    34.57 ms    118,487 tok/s  model  47.7 TF/s ( 70% 'MFU')  executed  55.7 TF/s ( 81% 'HFU')
checkpoint, early stop off          39.25 ms    104,365 tok/s  model  42.0 TF/s ( 61% 'MFU')  executed  56.0 TF/s ( 82% 'HFU')
```

Timings vary by a few percent between runs. "MFU"/"HFU" here are fractions of the *measured* matmul ceiling of
this laptop GPU, not of a datasheet peak, so they are much higher than real multi-GPU numbers.

## What to notice

- The FLOP counter proves the 6: forward 2 + dgrad 2 + wgrad 2 per weight per token. If the input does not
  require a gradient, the first layer's dgrad disappears (5.0 for a two-layer MLP).
- Recompute adds executed FLOPs but no model FLOPs: MFU falls with the step time, HFU stays flat.
- PyTorch's non-reentrant `checkpoint` stops recomputing as soon as every tensor backward needs is back
  (`set_checkpoint_early_stop`, on by default), so a trailing matmul whose output only feeds a residual add is
  not re-run: 7N instead of the textbook 8N. Measure; don't assume.
- On CUDA, `FlopCounterMode` counts `scaled_dot_product_attention` as a full square even with `is_causal=True`,
  and its flash backward as 2.5x the forward (it includes FlashAttention's recompute of QK^T). It is an
  upper bound on executed attention FLOPs, not an MFU numerator. On CPU (torch 2.13) it counts SDPA as 0 FLOPs,
  so never read attention FLOPs off a CPU run.
