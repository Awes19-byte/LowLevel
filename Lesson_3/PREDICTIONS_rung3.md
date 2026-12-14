# Rung 3 — prediction sheet

Everything predicted before you open a trace. This rung has a specific failure
mode: traces are so information-dense that whatever you were already expecting
to find, you will find. Committing first is the only defence.

Target: `decode_step.py`, Llama-3.2-1B shapes, batch 1, bf16, cache mode
`donated` unless stated.

---

## Part A — the two gaps

| # | Quantity | Predicted | Actual | Gap | Why |
|---|---|---|---|---|---|
| 1 | Host wall ms per step at kv_len 8192 | | | | |
| 2 | Device module time as a fraction of #1 | | | | |
| 3 | Host gap (dispatch, sync, Python) in µs | | | | |
| 4 | Sum of op durations as a fraction of module time | | | | |
| 5 | Intra-module gap in µs | | | | |
| 6 | Which of #3 and #5 is larger | | | | |

These two gaps have completely different fixes and it matters that you can
tell them apart. One is solved by dispatching asynchronously or batching more
work per call; the other by fusing, by CUDA graphs, or by having fewer, bigger
kernels. Predicting #6 wrong is the most instructive outcome available here.

## Part B — kernel inventory

| # | Quantity | Predicted | Actual | Gap | Why |
|---|---|---|---|---|---|
| 7 | Kernels launched per decode step | | | | |
| 8 | Kernels per transformer layer | | | | |
| 9 | Mean kernel duration in µs | | | | |
| 10 | Fraction of op time in matmuls | | | | |
| 11 | Fraction in fusions (elementwise) | | | | |
| 12 | Fraction in copy / layout ops | | | | |
| 13 | Single largest op by total time, and what it is | | | | |

Do #8 by hand: walk one layer of `_layer()` and count the kernels you think
XLA will emit after fusion. Then multiply. If your #7 is within 30% of actual
you understand fusion better than you think; if you are off by 3x you have
found the exact thing rung 4 exists to fix.

Predict #13 before looking. Most people say a projection matmul. Check whether
they are right at batch 1.

## Part C — the cache-mode experiment

Run `--sweep`. Predict the whole 4x3 table first.

| # | Quantity | Predicted | Actual | Gap | Why |
|---|---|---|---|---|---|
| 14 | ms/step, donated, kv_len 2048 | | | | |
| 15 | ms/step, scatter, kv_len 2048 | | | | |
| 16 | Ratio 15 : 14 | | | | |
| 17 | Ratio scatter : donated at kv_len 32768 | | | | |
| 18 | Ratio concat : donated at kv_len 32768 | | | | |
| 19 | Context length at which the non-donated penalty exceeds 25% | | | | |
| 20 | Extra bytes/step that non-donation costs, as a formula | | | | |

Derive #20 symbolically first, then use it to predict 16, 17, and 19. If your
formula is right, all three fall out of it and you should not need to guess any
of them independently.

This is the rung's punchline: a single missing `donate_argnums` is worth more
than most of the kernel work in rung 5, and it is invisible in wall-clock
benchmarking unless you know to look at long context.

## Part D — reconciliation with rungs 1 and 2

| # | Quantity | Predicted | Actual | Gap | Why |
|---|---|---|---|---|---|
| 21 | Rung 1's predicted bytes/step at kv_len 8192 | | | | |
| 22 | Implied bandwidth from wall time (bytes ÷ step time) | | | | |
| 23 | Implied bandwidth from op time only | | | | |
| 24 | #23 as a fraction of rung 2's measured peak | | | | |
| 25 | Fraction of rung 1's roofline bound that the wall time represents | | | | |

Number 24 is the honest measure of how good your kernels are. Number 25 is the
honest measure of how good your whole step is. The distance between them is
exactly the gap budget from Part A, and if those three numbers do not
reconcile, one of your three rungs has an error in it — find it before moving
on.

## Part E — the ranked fix list

Write this before you know the answer. Rank these by expected ms saved at
kv_len 8192, batch 1, and give your estimate for each:

| Rank | Intervention | Estimated ms saved | Actual |
|---|---|---|---|
| | Turn on donation (if off) | | |
| | Fuse QKV into one projection | | |
| | Eliminate the GQA `repeat` on K and V | | |
| | Batch 1 -> batch 8 | | |
| | A hand-written fused attention kernel | | |
| | Remove all host-side Python from the loop | | |

The `repeat` one deserves thought. Look at what `jnp.repeat(k, rep, axis=2)`
must do to a 268 MB cache before the einsum can run, and ask whether XLA is
smart enough to avoid materialising it. Then check the trace instead of
guessing. This is a preview of rung 5.

---

## Pass bar

1. Your Part A numbers account for 100% of wall time with nothing unexplained.
2. You predicted #6 (which gap dominates) correctly, or can explain in one
   sentence why your model of the system said otherwise.
3. Formula #20 is correct and predicts 16, 17, and 19 without further fitting.
4. Numbers 22 through 25 reconcile with rungs 1 and 2 to within your stated
   error bars.

## The trap

Optimizing something you found in the trace before you finished the
accounting. The trace will show you a 40 µs op that looks wasteful and you
will want to fix it. If your host gap is 900 µs, that op is noise. Finish the
table, then act on the ranking, not on whatever caught your eye first.
