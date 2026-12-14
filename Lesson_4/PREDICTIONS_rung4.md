# Rung 4 — prediction sheet

This is the rung where you stop reasoning about what the compiler probably did.
Every question below has an answer you can read directly out of the optimized
HLO, which means every wrong prediction here is a belief you have been carrying
into rungs 1 through 3 without knowing it.

Run everything on GPU. CPU HLO is a different program — no cuBLAS custom
calls, different fusion policy, and the donation experiment gives actively
misleading results because the CPU backend can alias without being asked.

---

## Part A — orientation

| # | Quantity | Predicted | Actual | Gap | Why |
|---|---|---|---|---|---|
| 1 | Instructions in `.lower().as_text()` for the rung 3 decode step | | | | |
| 2 | Instructions in `.lower().compile().as_text()`, entry only | | | | |
| 3 | Ratio 2 : 1 | | | | |
| 4 | Entry instructions per transformer layer | | | | |
| 5 | `dot` (or gemm custom-call) instructions per layer | | | | |
| 6 | Fusions per layer | | | | |
| 7 | Median ops swallowed per fusion | | | | |

Number 5 you should be able to get exactly right by reading `_layer()` and
counting matrix products. If you can't, that is the first thing to fix.

Number 3 is the one that reframes things. Predict whether the optimized program
is bigger or smaller than the unoptimized one, and by how much, before looking.

## Part B — the six experiments

For each, predict how many *distinct programs* the variants collapse into,
then predict the specific opcode delta between the groups.

| Experiment | Variants | Predicted distinct | Actual | Predicted opcode delta | Actual |
|---|---|---|---|---|---|
| `rmsnorm` | 3 | | | | |
| `qkv` | 3 | | | | |
| `gqa` | 3 | | | | |
| `donate` | 2 | | | | |
| `accum` | 3 | | | | |
| `kvwrite` | 2 | | | | |

Two of these matter far more than the others.

**`qkv`.** Merging Q, K, and V into one weight matrix is the most frequently
recommended "obvious" inference optimization on the internet. Predict whether
XLA already does it. Then predict, separately, whether variant 3 — which
concatenates the weights *inside* the traced function — hoists that concatenate
out or pays for it on every call. Those are different questions with different
answers and the second one is where people actually lose performance.

**`gqa`.** Predict three numbers for `jnp.repeat` versus the reshape form:
flops ratio, bytes-accessed ratio, temp-bytes ratio.

| # | Quantity | Predicted | Actual |
|---|---|---|---|
| 8 | flops ratio, repeat : reshape | | |
| 9 | bytes-accessed ratio | | |
| 10 | temp-bytes ratio | | |
| 11 | Does `jnp.repeat` materialise an expanded K? | | |

If 8 comes out at 1.00 and 9 and 10 do not, you have just watched arithmetic
intensity get destroyed by a line of code that does no arithmetic. That is the
single most transferable observation in this rung, and it is the answer to the
question rung 3 Part E made you rank blind.

## Part C — the real decode step

Run `inspect_decode.py --compare-modes` at kv_len 8192.

| # | Quantity | Predicted | Actual | Gap | Why |
|---|---|---|---|---|---|
| 12 | Which argument indices appear in `input_output_alias` under `donated` | | | | |
| 13 | `copy` instruction count: donated vs scatter | | | | |
| 14 | Temp bytes: donated vs scatter | | | | |
| 15 | Temp bytes: concat vs donated | | | | |
| 16 | Peak live memory implied by argument + temp + output | | | | |
| 17 | Fusions that swallowed only one op (i.e. failed to fuse) | | | | |
| 18 | `transpose` and `copy` instructions per layer | | | | |

Numbers 13 through 15 should follow directly from your rung 3 formula #20. If
they don't, the formula was wrong and the rung 3 sweep agreed with it by
coincidence.

Number 18 is the layout tax. Every transpose is bytes moved for zero
arithmetic. Predict it, then find where in `_layer()` it comes from.

## Part D — the two accountings

You now have two independent estimates of the same physical quantity: your
hand-derived model from rung 1, and XLA's own `cost_analysis`.

| # | Quantity | Predicted | Actual | Gap | Why |
|---|---|---|---|---|---|
| 19 | `cost_model.decode_flops` at batch 1, kv 8192 | | | | |
| 20 | XLA's reported flops for the same program | | | | |
| 21 | Ratio 20 : 19 | | | | |
| 22 | `cost_model.decode_bytes_moved`, same config | | | | |
| 23 | XLA's reported bytes accessed | | | | |
| 24 | Ratio 23 : 22 | | | | |

**Predict the sign of both discrepancies before computing them.** They differ
for different reasons and the reasons are the content of this part:

- XLA's flops count includes things your model ignores (norms, softmax, rope,
  the elementwise work) and may count a fused multiply-add differently than you
  did.
- XLA's bytes-accessed is summed per instruction. It counts every read and
  write of every intermediate, including ones that live and die in registers or
  L2 and never touch HBM. So it is an upper bound on HBM traffic, not an
  estimate of it — which means it will disagree with your rung 2 roofline in a
  specific and predictable direction.

Ratio 24 is arguably the most useful single number in this rung: it tells you
how much of XLA's reported traffic is real. Carry it forward, because in rung 5
you will be trying to reduce exactly the part that is real.

## Part E — one intervention

Pick the single change your Parts A through D justify, predict its effect in
ms on the rung 3 wall-clock number, make it, and measure.

| # | Quantity | Predicted | Actual |
|---|---|---|---|
| 25 | The change | | |
| 26 | Predicted ms saved at kv 8192, batch 1 | | |
| 27 | Predicted change in XLA bytes accessed | | |
| 28 | Measured ms saved | | |

One change. Not three. If you make three you learn nothing about which one
worked.

---

## Pass bar

1. Number 5 exactly right, from reading the source.
2. At least four of the six experiments in Part B predicted correctly for
   distinct-program count.
3. You predicted the *sign* of both Part D discrepancies correctly and can
   explain each in one sentence.
4. Your Part E prediction (#26) within 40% of measured, or a written account of
   why it missed that does not amount to "the compiler is unpredictable".

## The trap

Reading `.lower().as_text()` and thinking you have read HLO. That text is a
transcription of your Python before any XLA pass has run. It will show you
exactly the structure you wrote, which is why it feels reassuring and why it is
worthless for this rung. If your instruction counts look suspiciously like your
source code, check which text you are reading.
