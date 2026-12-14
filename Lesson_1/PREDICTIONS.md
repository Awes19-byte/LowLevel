# Rung 1 — prediction sheet

Fill the "predicted" column **before** you write a line of `cost_model.py`.
Pencil and paper. Order-of-magnitude is fine on the first pass; the point is
to find out where your intuition is wrong, and you can only find that out if
you commit to a number first.

Target model: **Llama-3.2-1B** (`d_model=2048, layers=16, heads=32,
kv_heads=8, d_head=64, d_ff=8192, vocab=128256`, SwiGLU, tied embeddings).

---

## Part A — parameters

| # | Quantity | Predicted | Actual | Gap | Why |
|---|---|---|---|---|---|
| 1 | Total params | | | | |
| 2 | Fraction of params in the embedding table | | | | |
| 3 | Attention params per layer | | | | |
| 4 | MLP params per layer | | | | |
| 5 | Ratio MLP : attention params per layer | | | | |

Question 2 is the one that catches people. Guess it before computing it.

## Part B — memory

| # | Quantity | Predicted | Actual | Gap | Why |
|---|---|---|---|---|---|
| 6 | KV bytes per token, bf16, all layers | | | | |
| 7 | KV bytes for one 8192-token sequence | | | | |
| 8 | Weight bytes, bf16 | | | | |
| 9 | Batch size at which total KV (at seq 2048) equals weight bytes | | | | |
| 10 | Max concurrent 2048-token seqs on your GPU | | | | |

Number 9 is the hinge of the whole rung. Above that batch, your decode step
is dominated by KV traffic, not weights — which means every batching
intuition you have from training is inverted.

## Part C — compute

| # | Quantity | Predicted | Actual | Gap | Why |
|---|---|---|---|---|---|
| 11 | Prefill FLOPs, batch 1, seq 2048 | | | | |
| 12 | Decode FLOPs per token, kv_len 2048 | | | | |
| 13 | Seq length at which the quadratic attention term reaches 10% of prefill FLOPs | | | | |
| 14 | Decode arithmetic intensity at batch 1, kv_len 2048 | | | | |
| 15 | Your GPU's ridge point (FLOP/byte) | | | | |
| 16 | Ratio 15 : 14 — how far from compute bound you are | | | | |

## Part D — latency

| # | Quantity | Predicted | Actual | Gap | Why |
|---|---|---|---|---|---|
| 17 | Roofline-bound ms per decode step, batch 1, kv_len 2048 | | | | |
| 18 | Measured ms per decode step (`measure_decode.py`) | | | | |
| 19 | Batch at which decode becomes compute bound at kv_len 2048 | | | | |
| 20 | Same, but at kv_len 32768 | | | | |

**Pass bar for the rung:** #17 within 30% of #18, *or* #17 well below #18 and
you can articulate exactly which unmodeled cost accounts for the gap. Both are
passes. Being within 30% by luck, with no account of the error, is not.

## Part E — MoE (paper only)

Mixtral 8x7B: `d_model=4096, layers=32, heads=32, kv_heads=8, d_head=128,
d_ff=14336, experts=8, top_k=2, vocab=32000`.

| # | Quantity | Predicted | Actual | Gap | Why |
|---|---|---|---|---|---|
| 21 | Total params | | | | |
| 22 | Active params per token | | | | |
| 23 | Weight bytes read during one decode step at batch 1 | | | | |
| 24 | Same at batch 8 | | | | |
| 25 | Same at batch 64 | | | | |
| 26 | Batch at which you are effectively reading every expert every step | | | | |

For 23–25: with independent top-k routing, the number of *distinct* experts
touched per layer is a random variable. Write its expectation as a function of
batch, experts, and top_k. That single expression explains why MoE is a
throughput architecture and a poor latency architecture, and it will come back
in rung 8.

---

## The log

Keep this table appended to for every rung. One row per prediction, forever.
The residual column is the thing you are actually training.

| Date | Rung | Quantity | Predicted | Measured | Error | One-line explanation |
|---|---|---|---|---|---|---|
| | 1 | | | | | |
