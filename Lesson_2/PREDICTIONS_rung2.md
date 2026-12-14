# Rung 2 — prediction sheet

Same rule. Every number in the "predicted" column before you run anything.

You are allowed to look up your GPU's spec-sheet bandwidth and peak FLOPs for
Part A — that is the point of Part A. You are not allowed to look up anyone
else's benchmark results.

---

## Part A — what the spec sheet claims, and what you'll actually get

| # | Quantity | Predicted | Actual | Gap | Why |
|---|---|---|---|---|---|
| 1 | Spec-sheet HBM bandwidth (GB/s) | | | | |
| 2 | Fraction of it you'll achieve on a large read+write kernel | | | | |
| 3 | Fraction on a read-only (reduction) kernel | | | | |
| 4 | Spec-sheet peak bf16 tensor-core FLOP/s | | | | |
| 5 | Fraction of it you'll achieve at 8192³ matmul | | | | |
| 6 | Your ridge point, from measured values | | | | |

Predict 2 and 3 separately, and predict which is higher, before running. If
you get the ordering wrong, the reason is worth ten minutes of thought.

## Part B — the L2 cliff

| # | Quantity | Predicted | Actual | Gap | Why |
|---|---|---|---|---|---|
| 7 | Your GPU's L2 cache size | | | | |
| 8 | Working-set size at which measured bandwidth drops | | | | |
| 9 | Ratio of in-L2 to out-of-L2 bandwidth | | | | |
| 10 | Batch size at which Llama-3.2-1B's KV cache (kv_len 2048) exceeds L2 | | | | |

Number 10 is the one people never think about. Below it, part of your KV
traffic is served from cache and your decode is faster than the HBM roofline
predicts. Above it, the cliff. This will show up again as an unexplained kink
in rung 6's throughput curve if you don't account for it now.

## Part C — the shape that actually matters

| # | Quantity | Predicted | Actual | Gap | Why |
|---|---|---|---|---|---|
| 11 | TFLOP/s at a (1, 2048) @ (2048, 2048) matmul | | | | |
| 12 | That as a percentage of your 8192³ number | | | | |
| 13 | Batch at which decode-shaped matmul reaches 50% of peak FLOP/s | | | | |
| 14 | Measured bandwidth achieved by the (1, 2048) @ (2048, 2048) matmul | | | | |

Predict 11 as an absolute number first, then compute 12. If your 12 has two
significant figures and neither is a zero, you have not yet internalised rung 1.

Number 14 is the sanity check on the whole rung: a batch-1 projection should
be running at close to your measured *bandwidth* peak, because it is a memory
operation wearing a matmul costume.

## Part D — placing the workload

| # | Quantity | Predicted | Actual | Gap | Why |
|---|---|---|---|---|---|
| 15 | Prefill AI at seq 2048 — above or below ridge? By how much? | | | | |
| 16 | Decode AI at batch 1, kv_len 2048 | | | | |
| 17 | Ratio of 15 to 16 | | | | |
| 18 | Decode AI at batch 64, kv_len 2048 | | | | |
| 19 | Decode AI at batch 1024, kv_len 2048 | | | | |
| 20 | The limit of decode AI as batch goes to infinity, kv_len 2048 | | | | |

Do 20 by hand, symbolically, before computing 18 and 19. It is two lines of
algebra and it is the most important result in this rung.

## Part E — the consequence

| # | Quantity | Predicted | Actual | Gap | Why |
|---|---|---|---|---|---|
| 21 | Is decode at kv_len 2048 compute bound at *any* batch size? | | | | |
| 22 | Same question at kv_len 512 | | | | |
| 23 | Same question at kv_len 32768 | | | | |
| 24 | Context length at which the AI ceiling crosses your ridge point | | | | |
| 25 | Same as 24, but for a hypothetical MHA version (kv_heads = 32) | | | | |
| 26 | Max achievable decode tokens/sec at kv_len 2048, any batch | | | | |

Number 24 is your architecture's real operating boundary. Number 25 tells you
what GQA actually bought — express the answer as a ratio and you will
understand why every serving-oriented model since 2023 uses it.

Number 26 is a hard ceiling from bandwidth alone: KV bytes per token times
your measured bandwidth. No kernel, no compiler, no batching strategy in rungs
3 through 8 can exceed it. Write it on something you'll see again.

---

## Pass bar

Three things, all required:

1. Predicted ridge point within 25% of measured.
2. Predicted decode-shape efficiency (#12) within a factor of 2 of measured.
3. You derived #20 symbolically and can state, in one sentence and without
   notes, what it implies about how much of the remaining ladder is about
   compute at all.

## The trap

The specific failure this rung exists to prevent: building a roofline from
spec-sheet numbers, concluding decode needs "more FLOPs" or a bigger batch,
and then spending rungs 5 through 8 optimizing arithmetic that was never the
bottleneck. If #21 comes out the way I expect it to, essentially every
remaining rung is about moving fewer bytes — and you should be suspicious of
any optimization pitched to you in units of FLOPs.
