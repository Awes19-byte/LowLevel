# Rung 6 — prediction sheet

The simulator is the prediction. `--validate` is the measurement. That means
this rung has a stricter standard than the others: a simulator that produces a
plausible-looking curve is worthless, and only agreement with measured step
times at several points makes any of its conclusions mean anything.

Assume Llama-3.2-1B, bf16, 12 GB of HBM left for KV after weights and
activations, unless stated otherwise.

---

## Part A — capacity, before any scheduling

| # | Quantity | Predicted | Actual | Gap | Why |
|---|---|---|---|---|---|
| 1 | KV bytes per token (recall from rung 1) | | | | |
| 2 | Total KV token capacity in 12 GB | | | | |
| 3 | Pages in the pool at page_size 16 | | | | |
| 4 | Bytes per page | | | | |
| 5 | Concurrent sequences at mean kv_len 1024 | | | | |
| 6 | Concurrent sequences at mean kv_len 8192 | | | | |

Number 5 versus number 6 is the entire reason serving cost is quoted per token
and not per request.

## Part B — the two kinds of waste

| # | Quantity | Predicted | Actual | Gap | Why |
|---|---|---|---|---|---|
| 7 | Expected internal fragmentation at page_size 16, as a formula | | | | |
| 8 | That fraction with 178 live sequences | | | | |
| 9 | Same at page_size 128 | | | | |
| 10 | Same at page_size 512 | | | | |
| 11 | `overprovision_waste(max_seq_len=8192)` with mean length 1024 | | | | |
| 12 | Ratio 11 : 8 | | | | |

Derive 7 analytically before implementing `internal_fragmentation`. Then note
which of the two waste numbers is measured in percent and which in factors.
People argue about page size; the factor of 8 sitting in number 12 is the
thing that actually pays for the whole paging apparatus.

Number 12 is also your rung 5 tie-in: you predicted the indirection cost of
small pages in questions 22 through 26 there. Multiply that cost by this
benefit and decide whether page_size 16 was the right default.

## Part C — the throughput ceiling, from rungs 1 and 2

Before running any scheduler:

| # | Quantity | Predicted | Actual | Gap | Why |
|---|---|---|---|---|---|
| 13 | Decode tokens/sec as batch -> infinity at kv_len 2048 (formula) | | | | |
| 14 | That number on your measured bandwidth | | | | |
| 15 | Batch at which memory capacity binds before that asymptote | | | | |
| 16 | Achievable tokens/sec at that batch | | | | |
| 17 | #16 as a fraction of #14 | | | | |

Number 13 falls straight out of rung 2's arithmetic-intensity ceiling — it is
the same algebra with the units rearranged. If you have to think hard about it,
go back to rung 2 question 20.

Number 17 tells you whether your serving system is limited by bandwidth or by
capacity. The answer changes which of the remaining rungs is worth your time.

## Part D — the knee

Run `--sweep` across arrival rates. Predict the shape of each curve first.

| # | Quantity | Predicted | Actual | Gap | Why |
|---|---|---|---|---|---|
| 18 | Arrival rate at which static batching saturates | | | | |
| 19 | Arrival rate at which continuous batching saturates | | | | |
| 20 | Ratio 19 : 18 | | | | |
| 21 | Peak throughput, static | | | | |
| 22 | Peak throughput, continuous | | | | |
| 23 | p99 TTFT at 80% of saturation, static | | | | |
| 24 | Same, continuous | | | | |
| 25 | Mean pool utilisation at saturation, static | | | | |
| 26 | Same, continuous | | | | |

Predict #20 and #25 together, because they have the same cause. Static
batching holds a whole batch's KV until the slowest member finishes; with a
lognormal output-length distribution, ask yourself what fraction of a batch's
lifetime is spent at a small effective batch size while still holding all of
its memory.

## Part E — chunked prefill

| # | Quantity | Predicted | Actual | Gap | Why |
|---|---|---|---|---|---|
| 27 | p99 ITL under continuous batching, 5% long prompts | | | | |
| 28 | Same with chunked prefill, chunk 512 | | | | |
| 29 | p50 TTFT, continuous vs chunked | | | | |
| 30 | p99 TTFT, continuous vs chunked | | | | |
| 31 | Throughput change, chunked vs continuous | | | | |
| 32 | Sign of #31, and why | | | | |

Predict the *sign* of every one of 27 through 31 before running. Chunked
prefill is not free and it does not improve everything; if your predictions
are all "better", you have not understood what it trades.

Then: is there a chunk size that is worst-of-both? Predict whether the ITL and
TTFT curves cross as chunk varies from 128 to 4096, and where.

## Part F — validation

Nothing above counts until the simulator matches reality.

| # | Quantity | Predicted | Actual | Gap | Why |
|---|---|---|---|---|---|
| 33 | Simulated vs measured step time, batch 1, kv 2048 | | | | |
| 34 | Same, batch 32, kv 2048 | | | | |
| 35 | Same, batch 32, kv 8192 | | | | |
| 36 | Same, mixed batch: 8 decodes + one 512-token prefill chunk | | | | |
| 37 | Largest relative error across the four | | | | |

Use rung 3's `decode_step.py` for 33 through 35. Number 36 is the one that
will expose a bad cost model, because a mixed batch is neither the pure-decode
nor the pure-prefill regime and a model that interpolates naively between them
gets it wrong.

---

## Pass bar

1. Formula #7 correct and matching the simulation to within sampling noise.
2. #13 derived, not fitted, and consistent with rung 2 question 20.
3. Ratio #20 predicted within 50%.
4. Every sign in Part E predicted correctly. Signs, not magnitudes.
5. #37 under 20%. If the simulator cannot predict a real step time to 20%,
   nothing it says about the knee is admissible.

## The trap

Building the simulator first, getting a beautiful throughput-latency curve,
and never validating it. It will produce a knee. The knee will be in the wrong
place, because your cost model omitted the fixed per-step overhead from rung 3,
and at small batch that overhead is a large fraction of step time — which is
exactly the regime the left half of the curve lives in. Do Part F before you
believe anything in Parts D and E.
