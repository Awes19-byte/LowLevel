# T08 — FlashAttention end to end (hands-on)

Small, tested modules for Lesson 08 of the Training track.

| File | What it shows | Interview question |
|---|---|---|
| `blockwise_attention.py` | FlashAttention's algorithm in plain PyTorch: query tiles outer, KV tiles inner, online softmax (running max `m`, running sum `l`, unnormalised `O`), tile classification (skip / full / partial) for causal, sliding-window and document masks, FA4-style lazy rescaling (`tau=8`, log2 units), saving only `O` and `LSE`, and the FA2 backward (`dS = P * (dP - rowsum(dO * O))`, dQ accumulated across KV tiles where the GPU kernel uses atomics). | C4, C5, C6, C7, R7 |
| `gqa_attention.py` | A Kolibri-1-style attention block: GQA (48 q / 4 kv heads, d_head 128 by default), per-head QK-RMSNorm **before** RoPE, RoPE (theta 1e4) **only** in sliding-window layers (window = 512 preceding tokens + current), NoPE global layers, optional packed-document mask. Three interchangeable paths: naive explicit mask, `F.scaled_dot_product_attention(enable_gqa=True)`, FlexAttention with a `BlockMask`; plus a profiler helper that reports which SDPA backend actually ran. | R1, E16, C8 |
| `lesson_snippets.py` | The exact code blocks displayed in the lesson (forward, backward, varlen + FlexAttention masks, SDPA backend probe), executed by `test_t08_snippets.py`. | C5, R7, C6, C8, E16 |
| `test_t08_blockwise.py`, `test_t08_gqa.py`, `test_t08_snippets.py` | 36 tests: fp32/bf16 equality with naive attention, LSE, lazy rescaling, large-logit stability, backward vs autograd, float64 `gradcheck`, the `dS` identity, tile counts (Kolibri SWA: 5 KV tiles per query tile), packing with/without document masks, RoPE position resets, varlen windows, FlexAttention, backend selection (including the cuDNN-first and deterministic-mode routing of a dense band mask with GQA). | |

## Run

```bash
cd /home/o-mahfoudhi/PycharmProjects/LowLevel
/home/o-mahfoudhi/anaconda3/envs/Experiment/bin/python -m pytest Training/T08_attention -q   # ~5-10 s, 36 passed
/home/o-mahfoudhi/anaconda3/envs/Experiment/bin/python Training/T08_attention/blockwise_attention.py
/home/o-mahfoudhi/anaconda3/envs/Experiment/bin/python Training/T08_attention/gqa_attention.py
```
GPU tests skip without CUDA; set `T08_SKIP_FLEX=1` to skip the FlexAttention compile. GPU memory stays well below 1 GB.

## Expected output (PyTorch 2.13.0+cu130, RTX 4080 Laptop, sm_89)

```
online softmax: m=5, l=1.0748  (direct: 1.0748)
SWA block-wise vs naive: max |diff| = 5.36e-07; tiles computed 30 (full 18, partial 12), skipped 34
16k SWA, 128-tiles: KV tiles per query tile (interior) = 5; computed 630 of 16384 tiles (3.8%)
rescaled row-tiles: always 4938/16640, FA4 tau=8 2000/16640; max |diff| 2.09e-07

global   layer: max |sdpa - naive| = 3.906e-03  backend ops: ['aten::_scaled_dot_product_flash_attention', ...]
sliding  layer: max |sdpa - naive| = 1.953e-03  backend ops: ['aten::_scaled_dot_product_attention_math', ...]
```

Two things to notice:

1. **Lazy rescaling.** With `tau=8` only the first KV tile of each row sets the max (2,000 = 1,000 rows x 2 heads);
   every later rescale is skipped, and the output is identical to always rescaling.
2. **A silent fallback.** The global layer (`is_causal=True`, no mask tensor) runs the Flash kernel. The
   sliding-window layer passes a dense boolean band mask together with `enable_gqa=True`: Flash takes no mask,
   memory-efficient attention needs equal head counts, so on the RTX 4080 (where math is tried before cuDNN) SDPA
   silently runs the **math** backend, which materialises the full score matrix. On H100/B200 cuDNN is tried first
   and takes the call, but `torch.use_deterministic_algorithms(True)` refuses cuDNN and the call drops to math
   again (`test_band_mask_gqa_cudnn_first_then_deterministic_math` emulates both with a cuDNN-first priority list). Forcing `sdpa_kernel([SDPBackend.FLASH_ATTENTION])` turns this into a
   `RuntimeError: No available kernel`. Use a kernel with a native window instead: `varlen_attn(...,
   window_size=(512, 0))`, FlexAttention with a sliding-window `BlockMask`, or FlashAttention's `window_size`.

## What this code is not

It is not fast: Python loops replace thread blocks and every "on-chip" tile is an ordinary tensor. The Blackwell
techniques (TMEM-resident S/P/O, tcgen05, 2-CTA backward, software exp2) need an sm_100 GPU and are described,
not executed, in the lesson.
