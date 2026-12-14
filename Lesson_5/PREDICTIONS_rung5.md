# Rung 5 — prediction sheet

This rung has an unusual pass condition: **you are allowed to lose.** Two of
the three kernels here may not beat XLA, and predicting *which* ones and *by
how much* is worth more than winning.

Develop with `--interpret` on CPU until correctness passes. Only then move to
GPU and time anything.

---

## Part A — the warmup you should lose

Kernel 1 (rmsnorm) is written for you. Before running it:

| # | Quantity | Predicted | Actual | Gap | Why |
|---|---|---|---|---|---|
| 1 | Speedup of `rmsnorm_pallas` over `rmsnorm_ref` under jit | | | | |
| 2 | Minimum bytes for a fused rmsnorm on (4096, 2048) bf16 | | | | |
| 3 | Achieved bandwidth of your Pallas version, as % of rung 2 peak | | | | |
| 4 | Achieved bandwidth of XLA's fused version, same measure | | | | |

Predict #1 to two significant figures and commit to whether it is above or
below 1.0. Then reconcile with rung 4: you already counted the fusions XLA
emits for this exact computation. If you predicted a win here, go back and
explain what work you think XLA left undone.

## Part B — flash decode attention, the honest comparison

There are two baselines and they matter differently. `attn_ref_naive` uses
`jnp.repeat`, which rung 4 showed you materialises an expanded K and V.
`attn_ref_good` uses the reshape form and does not. Beating the naive baseline
proves nothing you did not already know.

At B=1, H=32, Hk=8, D=64, S=8192, bf16, per layer:

| # | Quantity | Predicted | Actual | Gap | Why |
|---|---|---|---|---|---|
| 5 | `bytes_min` — the floor | | | | |
| 6 | `bytes_ref_naive` | | | | |
| 7 | `bytes_ref_good` | | | | |
| 8 | Ratio 6 : 5 | | | | |
| 9 | Ratio 7 : 5 | | | | |
| 10 | Speedup of flash over naive | | | | |
| 11 | Speedup of flash over good | | | | |
| 12 | Flash achieved bandwidth as % of rung 2 peak | | | | |

Derive 5 through 7 by hand before writing the functions. Then predict 10 and
11 *from those ratios*, not independently — if your byte model is right, the
timing ratios should follow from it, and any discrepancy is either a kernel
inefficiency or an error in the accounting.

Number 11 is the number that matters. I will say plainly what I expect: it is
a lot closer to 1 than the internet's flash-attention folklore suggests, at
these shapes. Predict it anyway, then find out.

Number 12 is your actual grade. A kernel that is 1.15x faster than XLA while
hitting 85% of peak bandwidth is a good kernel. A kernel that is 3x faster
while hitting 30% of peak means your baseline was bad, not your kernel good.

## Part C — where kernels stop mattering

The attention kernel is one term in a decode step. Use rung 1's model.

| # | Quantity | Predicted | Actual | Gap | Why |
|---|---|---|---|---|---|
| 13 | KV bytes for all 16 layers, B=1, S=8192 | | | | |
| 14 | That as a fraction of total decode bytes/step | | | | |
| 15 | End-to-end speedup if attention became free, B=1, S=8192 | | | | |
| 16 | Same at B=32, S=8192 | | | | |
| 17 | Same at B=1, S=32768 | | | | |
| 18 | (batch, context) at which attention exceeds half of decode bytes | | | | |

Number 15 is the one that should recalibrate you. Compute it before you spend
a weekend on the kernel. Number 18 tells you the regime where this rung's work
actually pays, and it is not the regime you have been benchmarking in.

## Part D — the sweep

Run `--sweep`. Predict the whole 3x3 grid of "flash vs good" speedups first.

| batch \ kv_len | 2048 | 8192 | 32768 |
|---|---|---|---|
| 1 | | | |
| 8 | | | |
| 32 | | | |

Predict the *shape* of this table, not just the entries: which direction does
the speedup grow in, and why. One of the two axes should matter much more than
the other. Say which before you run it.

| # | Quantity | Predicted | Actual |
|---|---|---|---|
| 19 | Which axis dominates the speedup trend | | |
| 20 | Best `block_k` at S=8192 | | |
| 21 | Whether best `block_k` changes with S | | |

## Part E — paged attention

Kernel 3 is the one XLA genuinely cannot write, because the addresses are data
dependent. Before implementing:

| # | Quantity | Predicted | Actual | Gap | Why |
|---|---|---|---|---|---|
| 22 | Slowdown of paged vs contiguous flash, same total tokens, page 16 | | | | |
| 23 | Same at page size 128 | | | | |
| 24 | Page size at which the indirection cost disappears | | | | |
| 25 | Wasted bytes from partial last pages, B=32, page 16, random lengths | | | | |
| 26 | Same at page 128 | | | | |

Numbers 22 through 26 are a trade you will have to make explicitly in rung 6:
small pages waste less memory but cost more indirection, large pages the
reverse. Predicting the crossover now means arriving at rung 6 with a
hypothesis instead of a knob to twiddle.

---

## Pass bar

1. All three kernels correct under `--interpret` against `attn_ref_good`.
2. Your byte-accounting functions (5, 6, 7) derived by hand and correct.
3. Predicted speedups 10 and 11 within a factor of 1.5 of measured — and if
   flash loses to `attn_ref_good` at some shape, you predicted that it would.
4. Number 12 above 60% of your rung 2 measured peak, or a written account of
   which stage of the kernel is leaving the bandwidth unused.
5. Number 15 computed and internalised.

## The trap

Benchmarking your kernel against `attn_ref_naive`, getting a 4x number, and
believing it. That comparison measures a mistake you already know how to fix
in one line of Python. Every published kernel speedup you will ever read has
some version of this question hanging over it, and the habit of asking "what
was the baseline actually doing?" is more valuable than any kernel you write
in this rung.
