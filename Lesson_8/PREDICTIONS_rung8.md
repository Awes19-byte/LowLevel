# Rung 8 — prediction sheet

Two halves. The MoE half is measurable on your GPU with a toy model. The
sharding half is semantics on a fake mesh plus arithmetic on paper, and you
should be explicit in your write-up that the collective *inventory* is exact
while the collective *timing* is a published-numbers estimate.

Reference model throughout: Mixtral 8x7B — `d_model=4096, layers=32, heads=32,
kv_heads=8, d_head=128, d_ff=14336, experts=8, top_k=2, vocab=32000`, bf16.

---

## Part A — the distinct-experts curve

| # | Quantity | Predicted | Actual | Gap | Why |
|---|---|---|---|---|---|
| 1 | E[distinct experts touched] at 1 token | | | | |
| 2 | At 4 tokens | | | | |
| 3 | At 16 tokens | | | | |
| 4 | Smallest batch at which you read essentially all 8 experts | | | | |
| 5 | The formula, symbolically | | | | |
| 6 | Same formula with 64 experts, top_k 8 — batch for "essentially all" | | | | |

Derive #5 before computing anything. It is one line via the probability an
expert is missed by every token.

Number 6 is worth doing because it tells you how the answer moves for the
larger, sparser MoEs that have become standard — and whether the intuition you
build on 8 experts survives.

## Part B — the non-monotonic part

Expert weight bytes per token, versus a dense model with the same active
parameters.

| # | Quantity | Predicted | Actual | Gap | Why |
|---|---|---|---|---|---|
| 7 | Total expert weight bytes, all layers | | | | |
| 8 | Expert bytes read per token at batch 1 | | | | |
| 9 | At batch 8 | | | | |
| 10 | At batch 32 | | | | |
| 11 | At batch 512 | | | | |
| 12 | Dense-13B equivalent bytes per token at batch 1 | | | | |
| 13 | Ratio of #8 to #12 | | | | |
| 14 | Same ratio at batch 32 | | | | |
| 15 | The limit of that ratio as batch grows | | | | |

Predict the *shape* of the ratio in 13 through 15 before computing: is MoE
relatively better or worse than its dense-active-parameter twin at batch 1?
Most people assume one answer for all batch sizes. Plot it and find out
whether the ratio is monotone.

Number 15 has a clean closed form in terms of total and active parameters.
Write it down; it is the sentence-length summary of MoE serving economics.

## Part C — what dispatch costs

Run `moe.py --bench` on your GPU.

| # | Quantity | Predicted | Actual | Gap | Why |
|---|---|---|---|---|---|
| 16 | Dispatch overhead vs dense at 1 token | | | | |
| 17 | At 64 tokens | | | | |
| 18 | At 4096 tokens | | | | |
| 19 | Extra bytes the permutation moves, per MoE layer, symbolically | | | | |
| 20 | `moe_masked` slowdown vs `moe_dispatched` at 4096 tokens | | | | |
| 21 | Routing imbalance (max load / mean) at 64 tokens, uniform routing | | | | |
| 22 | Same at 4096 tokens | | | | |
| 23 | Capacity factor needed to drop under 1% of tokens at 64 tokens | | | | |

Numbers 21 and 22 matter because under expert parallelism every device waits
for the slowest expert. Predict whether imbalance gets better or worse with
batch, and remember that a trained router is more imbalanced than uniform
random, not less — so treat your measurement as a lower bound.

## Part D — the collective inventory

Run the fake-mesh experiments. Predict first.

| # | Quantity | Predicted | Actual | Gap | Why |
|---|---|---|---|---|---|
| 24 | All-reduces per transformer layer under TP | | | | |
| 25 | Payload shape of each, batch B | | | | |
| 26 | Total all-reduce payload per decode step, 32 layers, batch 1 | | | | |
| 27 | Which collective XLA emits for the EP dispatch | | | | |
| 28 | Payload shape of that collective | | | | |
| 29 | Is #27 the collective you would have written by hand? | | | | |

Number 27 is the one to sit with. The dispatch is a data-dependent permutation
across devices, which is exactly the pattern an all-to-all exists for. Predict
what XLA does with it, then look. If it falls back to something that moves more
data than necessary, you have just discovered why every production MoE
implementation writes its dispatch by hand — and you have a concrete rung 5
follow-up.

## Part E — TP versus EP on paper

State your assumed interconnect and stick to it. Do the whole comparison twice
if you like — once at NVLink bandwidth, once at PCIe — because the conclusion
flips and that flip is the finding.

| # | Quantity | Predicted | Actual | Gap | Why |
|---|---|---|---|---|---|
| 30 | Per-device weight bytes, TP=8 | | | | |
| 31 | Per-device weight bytes, EP=8 | | | | |
| 32 | Ratio 31 : 30, and why it is not 1 | | | | |
| 33 | Ring all-reduce byte factor (the coefficient you derived) | | | | |
| 34 | Collective seconds per decode step, TP=8, batch 1, NVLink | | | | |
| 35 | Same, EP=8 | | | | |
| 36 | Same two, at batch 256 | | | | |
| 37 | Whether latency or bandwidth dominates at batch 1 | | | | |
| 38 | Batch at which the bandwidth term overtakes the latency term | | | | |
| 39 | Collective time as a fraction of total step time, TP=8, batch 1 | | | | |

Number 32 catches people: expert parallelism shards the experts and replicates
everything else, so for a model that is 96% experts the two are close and for
one that is not, they are not. Compute the actual split for Mixtral first.

Number 37 is the one that reframes multi-device serving. A single all-reduce of
`(1, 4096)` in bf16 is 8 kB. Predict whether 8 kB across eight devices is a
bandwidth problem, then check your answer against #33 and the latency figure
you assumed.

Number 39 tells you whether sharding is even the right lever at your scale, or
whether you are still in the regime where rung 6's memory capacity is binding.

---

## Pass bar

1. Formula #5 correct and matching the toy measurement.
2. Ratio #13 through #15 computed, and you predicted correctly whether the
   ratio is monotone in batch.
3. #24 and #27 predicted correctly, before running the fake mesh.
4. Coefficient #33 correct — not 1, not n_devices.
5. #37 predicted correctly with a one-sentence justification, and your
   assumed interconnect stated explicitly wherever you quote a number.

## The trap

Two of them, and they compound.

The first is treating MoE cost as active parameters. Part B exists to break
that: active parameters govern FLOPs, and decode is not FLOP bound, so active
parameters are the wrong currency for exactly the regime you care about.

The second is quoting a collective cost without saying which interconnect. The
same TP=8 configuration is a rounding error over NVLink and a disaster over
PCIe, and a write-up that omits the assumption is not wrong so much as
meaningless. Say what you assumed, every time.
