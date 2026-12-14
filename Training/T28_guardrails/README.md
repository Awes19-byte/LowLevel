# T28 — Correctness guardrails (hands-on)

Tests that prove a performance change did not change the math, and tests of performance itself.
Everything distributed runs on CPU processes with the gloo backend; GPU tests skip without a GPU.

| File | What it shows |
|---|---|
| `harness.py` | `spawn()` (gloo, free port), `fsdp_sum_grads()` (the non-recursive divide-factor trap), `rel_err`, FlashAttention's "≤ 2× naive error" rule, `first_divergent_layer()` (forward hooks, for BF16-vs-FP8 or eager-vs-compiled bisection) |
| `test_t28_equivalence.py` | 2-rank TP MLP vs 1 process (fp32 at `assert_close` defaults; bf16 under the 2× rule), FSDP2 + GA=2 with **global-token** normalisation vs 1 process, plus two negative controls (per-micro-batch mean: 113 % gradient error; root-only divide factor: exactly 0.5× gradients), and a global grad norm on a 2×2 (dp × tp) mesh vs 1 process (naive sum over all ranks: 1.09× too large) |
| `perf.py` | interleaved A/B timing, median + IQR/median noise gate (NOISY → never pass/fail), relative threshold, `samples_per_arm()` = 2·cv²·(z₀.₉₇₅ + z₀.₈)²/δ² |
| `test_t28_perf.py` | sample sizes (63 steps per arm for 2 % noise / 1 % effect), the noise gate on synthetic data, "never pass an 8× regression", fused RMSNorm correctness-then-speed on GPU, `first_divergent_layer` finds a planted lossy layer |
| `buggy_train_loop.py` | a DDP + gradient-accumulation loop with **10 planted bugs** (the lesson's spot-the-bug widget). Do not launch it: one bug hangs. |
| `fixed_train_loop.py` | the same loop with every bug fixed (`FIX n` comments); runs on CPU (gloo) or GPUs (NCCL) |
| `test_t28_bugs.py` | a guard for each testable bug (bug 2 needs two GPUs; bug 4 is in the equivalence tests) that fails on the buggy pattern: sync-debug mode catches `.item()`, `set_epoch`, unsynced timers, swapped/rank-0-only collectives (silent mixing vs `TORCH_DISTRIBUTED_DEBUG=DETAIL`), fp32-by-accident, all-reduce count under GA, recompiles; plus a 2-rank smoke run of the fixed loop |

Run (from the project root):

```
/home/o-mahfoudhi/anaconda3/envs/Experiment/bin/python -m pytest Training/T28_guardrails -q
```

Expected: `21 passed` in about 60 s on a loaded 32-core host (most of it process start-up).

Measured on the RTX 4080 Laptop, torch 2.13 (2026-11-13):
- unsynced host timer around 20 bf16 4096² matmuls: 0.33 ms; synchronised: 57.2 ms (≈170× under-reported);
- eager RMSNorm (4096 × 8192 bf16) 3.60 ms vs `F.rms_norm` 0.35 ms, IQR/median 0.7 %;
- pad-to-longest with `dynamic=False`: 7 compiled graphs for 12 batches (limit 8, then eager); fixed length: 1;
- swapped same-shape all-reduces: no error, values silently mixed (rank 0's `a` = 1 + 20 = 21); with
  `TORCH_DISTRIBUTED_DEBUG=DETAIL` set before launch, a shape mismatch raises
  "Detected mismatch between collectives on ranks" immediately; without it gloo aborts on a size check
  (NCCL would hang until the watchdog timeout).

To run the fixed loop by hand: `torchrun --nproc_per_node=2 Training/T28_guardrails/fixed_train_loop.py`.
