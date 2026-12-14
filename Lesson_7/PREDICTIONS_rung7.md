# Rung 7 — prediction sheet

Do Part A entirely on paper. `spec_model.py --check` verifies your formulas
against limits you can reason about without a GPU, so you can be confident the
algebra is right before any measurement exists to hide behind.

Baseline case unless stated: Llama-3.2-1B target, bf16, kv_len 2048, batch 1,
acceptance rate 0.7, draft cost ratio 0.06.

---

## Part A — the closed form

| # | Quantity | Predicted | Actual | Gap | Why |
|---|---|---|---|---|---|
| 1 | E[tokens per iteration] at alpha 0.7, gamma 5 | | | | |
| 2 | The limit of E[tokens] as gamma goes to infinity, alpha 0.7 | | | | |
| 3 | Gamma at which E[tokens] reaches 90% of that limit | | | | |
| 4 | Speedup at alpha 0.7, gamma 5, cost ratio 0.06 | | | | |
| 5 | Optimal gamma at alpha 0.7, cost ratio 0.06 | | | | |
| 6 | Optimal gamma at alpha 0.9, same cost ratio | | | | |
| 7 | Optimal gamma at alpha 0.5, same cost ratio | | | | |
| 8 | Break-even alpha at gamma 5, cost ratio 0.06 | | | | |

Number 2 is the one to derive first. It is a geometric series and its limit is
embarrassingly simple, and once you have it you know the ceiling on
speculation for a given draft model no matter how much lookahead you buy.

Numbers 5 through 7 ask for the shape of the relationship. Predict the
direction before the values: as acceptance improves, does optimal lookahead go
up or down? As the draft gets more expensive? One of those is obvious. Say
which, and check you are right about which.

## Part B — the cost ratio is not the parameter ratio

| # | Quantity | Predicted | Actual | Gap | Why |
|---|---|---|---|---|---|
| 9 | Parameter ratio, 0.5B draft to 3B target | | | | |
| 10 | Byte ratio at kv_len 2048, batch 1 | | | | |
| 11 | Byte ratio at kv_len 32768, batch 1 | | | | |
| 12 | Byte ratio at kv_len 2048, batch 64 | | | | |
| 13 | Which of 10 to 12 differs most from 9, and why | | | | |

The draft model's KV cache does not scale with the target's. Predict whether
long context makes the draft relatively cheaper or relatively more expensive,
then work out what that does to optimal gamma. Most write-ups quote the
parameter ratio and stop.

## Part C — where the arbitrage runs out

This is the part of the rung that transfers.

| # | Quantity | Predicted | Actual | Gap | Why |
|---|---|---|---|---|---|
| 14 | Condition for the verification pass to stay memory bound (symbolic) | | | | |
| 15 | Largest gamma that is free at ANY batch, kv_len 2048 | | | | |
| 16 | Batch at which speculation dies, gamma 4, kv_len 2048 | | | | |
| 17 | Same at gamma 7 | | | | |
| 18 | Same at gamma 4, kv_len 8192 | | | | |
| 19 | Does the death batch rise or fall with context length? | | | | |
| 20 | Max feasible batch from rung 6's memory capacity, kv_len 2048 | | | | |
| 21 | Is #16 above or below #20? | | | | |

Derive #14 symbolically from rung 2's ridge point and rung 1's byte model.
Then #15 through #18 are substitutions.

Number 19 is where casual intuition tends to be wrong. Predict it before
computing. The received wisdom is that speculation dies at high batch, which is
true; the question is what long context does to that boundary, and the answer
follows directly from which term in the byte model is growing.

Number 21 decides whether any of this matters on your hardware. If the death
batch sits above the batch your memory can hold, speculation never dies in
practice on this model, and the interesting regime is somewhere else.

## Part D — the measurement

Run `measure_accept.py`. Predict before you do:

| # | Quantity | Predicted | Actual | Gap | Why |
|---|---|---|---|---|---|
| 22 | Mean acceptance rate, 0.5B draft / 3B target, greedy | | | | |
| 23 | Same at temperature 1.0 | | | | |
| 24 | Acceptance at draft position 0 | | | | |
| 25 | Acceptance at draft position 4 | | | | |
| 26 | Ratio 25 : 24 | | | | |
| 27 | P(0 tokens accepted) at gamma 5 | | | | |
| 28 | Same, predicted by your i.i.d. pmf using #24 as alpha | | | | |
| 29 | Spread of per-prompt acceptance across the ten prompts | | | | |

Numbers 24 through 26 test the i.i.d. assumption directly. If acceptance
degrades with position, your closed form is biased — predict the *sign* of the
bias before computing it, and be careful: the answer involves both the
conditional structure and the convexity of E[tokens] in alpha, and those two
effects push in opposite directions.

Number 29 matters more than it looks. If acceptance varies a lot by prompt,
then a single fixed gamma is leaving speedup on the table for some requests and
wasting draft compute on others, which is the argument for adaptive lookahead.
Decide from your own numbers whether that argument holds here.

## Part E — the throughput question

Speculation buys latency with FLOPs. Under load, those FLOPs are not free.
Wire your model into rung 6's simulator.

| # | Quantity | Predicted | Actual | Gap | Why |
|---|---|---|---|---|---|
| 30 | p50 inter-token latency with and without speculation, low load | | | | |
| 31 | Same at 80% of saturation | | | | |
| 32 | Peak throughput with and without speculation | | | | |
| 33 | Sign of #32, and why | | | | |
| 34 | Arrival rate at which speculation becomes a net loss | | | | |
| 35 | Extra KV memory for the draft model, as % of the pool | | | | |
| 36 | Reduction in max concurrent sequences caused by #35 | | | | |

Predict the sign of #32 before running. Then predict whether an adaptive
policy — speculate at low load, disable at high load — recovers the best of
both, or whether the switching cost eats it.

Numbers 35 and 36 are the ones people forget. The draft model's weights and KV
come out of the same pool that rung 6 showed you was the binding constraint.

---

## Pass bar

1. `spec_model.py --check` passes on your implementations.
2. Number 2 derived symbolically, not read off a plot.
3. Condition #14 derived from rungs 1 and 2, and #19 predicted correctly.
4. Prediction #22 within 0.15 of measured, and the sign of the position
   effect (#26) predicted correctly.
5. Sign of #32 predicted correctly, with a one-sentence mechanism.

## The trap

Quoting a speedup without stating the batch size, the context length, and the
workload's acceptance distribution. Every one of those changes the answer by
more than a factor, and a speculative decoding result without all three is not
a result. The specific failure to avoid: measuring at batch 1 on short prompts
with a same-family draft, reporting 2.5x, and then deploying into a serving
system where the batch is 64 and half the requests are 8k-token documents.
