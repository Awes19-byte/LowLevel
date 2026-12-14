# Rung 9 — capstone prediction sheet

Different from the eight below it. Those rungs asked you to predict a number
and check it. This one asks you to predict a number, state how confident you
are, and be scored on whether your confidence was honest — because a model
that is right on average and wrong about its own error bars is worse than
useless in a capacity-planning conversation.

Use `validate.py` for every prediction in Parts C, D and E. It will refuse to
score a prediction filed after its measurement.

---

## Part A — the floor

Before anything else, the bound nothing beats.

| # | Quantity | Predicted | Actual | Gap | Why |
|---|---|---|---|---|---|
| 1 | Max decode tokens/sec, bandwidth-bound, kv_len 2048 | | | | |
| 2 | Max decode tokens/sec, memory-capacity-bound, same | | | | |
| 3 | Which of 1 and 2 binds on your card | | | | |
| 4 | Your hourly rate for this hardware, and the date you quoted it | | | | |
| 5 | Cost floor in $/M tokens | | | | |
| 6 | Same at kv_len 32768 | | | | |
| 7 | Ratio 6 : 5 | | | | |

Number 5 is the number the ladder was built to produce. Everything else in
this rung is measured as a multiple of it.

Number 7 is the one to quote at people. Context length is not a feature flag;
it is a line item, and the ratio tells you what a 16x context window costs per
token when nothing else changes.

## Part B — what the SLO costs

Sweep the inter-token-latency target and record cost at each.

| # | Quantity | Predicted | Actual | Gap | Why |
|---|---|---|---|---|---|
| 8 | $/M tokens at a 200 ms ITL target | | | | |
| 9 | At 40 ms | | | | |
| 10 | At 20 ms | | | | |
| 11 | At 10 ms | | | | |
| 12 | Tightest ITL target achievable at any cost | | | | |
| 13 | Shape of the cost curve as the target approaches #12 | | | | |

Predict #13 qualitatively before computing: linear, convex, or asymptotic, and
why. The mechanism is in rung 6 — a tighter ITL target caps batch size, and
cost per token is roughly inverse in batch until the weight term stops
amortising.

Number 12 has a floor set by rung 1 at batch 1 and rung 3's fixed overhead. No
scheduler reaches below it. Compute it exactly.

## Part C — quantization, and the mistake everyone makes

File these through `validate.py` before measuring.

| # | Quantity | Predicted | Actual | Gap | Why |
|---|---|---|---|---|---|
| 14 | Decode speedup from int8 weights, batch 1, kv 2048 | | | | |
| 15 | Same at batch 128 | | | | |
| 16 | Decode speedup from int8 KV, batch 1, kv 2048 | | | | |
| 17 | Same at batch 128 | | | | |
| 18 | Increase in max concurrent sequences from int8 KV | | | | |
| 19 | $/M tokens improvement from int8 weights | | | | |
| 20 | $/M tokens improvement from int8 KV | | | | |
| 21 | Which of 19 and 20 is larger, and at what batch they cross | | | | |

Predict 14 through 17 as four separate numbers before computing any of them,
then check whether the pattern you find matches the one you expected. Weight
quantization and KV quantization act on different terms of the byte model and
those terms dominate in different regimes. One of them barely moves cost per
token at the batch sizes serving systems actually run at, and it is the one
that gets all the attention.

Number 18 is the second-order effect that usually beats the first-order one:
halving KV bytes does not just make each step faster, it doubles how many
sequences fit, and rung 6 showed you which constraint was binding.

## Part D — the frontier

| # | Quantity | Predicted | Actual | Gap | Why |
|---|---|---|---|---|---|
| 22 | Best configuration at a 40 ms ITL target | | | | |
| 23 | Its cost as a multiple of the floor (#5) | | | | |
| 24 | Best configuration at a 200 ms target | | | | |
| 25 | Number of distinct configs on the Pareto frontier | | | | |
| 26 | Does speculation appear anywhere on the frontier? | | | | |
| 27 | If so, at which end, and why | | | | |
| 28 | Does the best config change if the hourly rate doubles? | | | | |

Number 26 is a real test of rung 7. Speculation improves latency and worsens
throughput; whether it survives a cost-per-token objective depends entirely on
whether the SLO is binding. Predict the answer and the reason before sweeping.

Number 28 is a sanity check on your objective. If doubling the hardware cost
changes the optimal configuration, explain the mechanism; if it does not,
explain why not. Both are defensible and only one is true for your setup.

## Part E — the held-out test

Run `validate.py holdout`. Pick at least six, file sealed predictions with
error bars, then measure.

| # | Quantity | Target |
|---|---|---|
| 29 | Number of held-out configs predicted before measuring | >= 6 |
| 30 | Coverage: fraction inside your stated error bars | 60-95% |
| 31 | Largest single relative error | |
| 32 | Mean absolute relative error | |
| 33 | Whether the misses share a cause | |

Coverage above 95% is not a good result. It means your bars are too wide to be
falsifiable. Coverage below 60% means a term is missing, and the fix is to find
the term, not to widen the bars.

Number 33 is the one that teaches. Misses that scatter randomly are noise;
misses that all sit at one corner of the grid are a missing term, and the
corner tells you which.

## Part F — the write-up

Not optional, and not a formality. One page, and it must contain:

1. The cost floor and which constraint sets it.
2. The recommended configuration at your SLO, with its cost as a multiple of
   the floor.
3. Every parameter in the model, with the rung and measurement it came from.
   Anything you tuned rather than measured, flagged as tuned.
4. The three largest sources of uncertainty, ranked, with what you would
   measure next to reduce each.
5. What the model cannot predict. At minimum: interconnect contention, thermal
   throttling, the workload's real length distribution, and anything you
   extrapolated from a single GPU to a multi-device deployment.
6. One falsifiable prediction about a configuration you have not run and
   cannot run on your hardware — a larger model, more devices, a different
   accelerator — with error bars.

Item 6 is the actual capstone. Everything before it is bookkeeping on
measurements you already have. A model earns the name only when it says
something about a system that does not exist yet, in a form that can be shown
wrong.

---

## Pass bar

1. Cost floor computed and its binding constraint identified.
2. Every sign in Part C predicted correctly, and #21's crossover within a
   factor of 2.
3. At least six held-out configs sealed before measurement.
4. Coverage between 60% and 95%.
5. Write-up complete, including item 6.

## The trap

Two, and the second is the one that gets people who cleared the first eight
rungs.

The first is tuning a parameter to make a prediction fit. You now know this
system well enough to nudge `kernel_efficiency` until the numbers line up, and
it will feel like refinement. The provenance table in `cost_model_v2.py` exists
to make that visible. Every parameter has a rung; a parameter without one is a
free variable and a model with free variables is a fit.

The second is quoting the final number without its conditions. The cost per
million tokens you produce is true for one model, one context distribution, one
SLO, one hourly rate, on one accelerator, on one date. Strip any of those and
it becomes a number that sounds authoritative and means nothing. The discipline
of always attaching the conditions is, more than any kernel or scheduler in
this ladder, the thing that makes the work usable by anyone other than you.
