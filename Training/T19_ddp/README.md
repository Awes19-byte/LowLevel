# T19 — a minimal DDP from scratch (Lesson 19: Data parallelism & DDP)

`mini_ddp.py` rebuilds the core of `torch.nn.parallel.DistributedDataParallel` in about 200 lines of Python:

| DDP mechanism | Where in `mini_ddp.py` |
|---|---|
| rank 0 broadcasts parameters and buffers | `MiniDDP.__init__` |
| flat buckets, **reverse** parameter order, close when a bucket reaches its cap, small first bucket | `assign_buckets` |
| one autograd hook per parameter (DDP: C++ post-hook on `AccumulateGrad`; here `register_post_accumulate_grad_hook`) | `_make_hook` |
| async all-reduce of a full bucket **while backward continues**, strictly in bucket-index order | `_mark_ready`, `_launch` |
| end-of-backward callback: wait, divide by world size, write back to `.grad` | `_finalize` (queued with `queue_callback`) |
| `no_sync()` for gradient accumulation (decided at **forward** time, like DDP) | `no_sync`, `forward` |
| `gradient_as_bucket_view`: `.grad` aliases the bucket, no second copy | `_make_hook`, `_finalize` |
| `find_unused_parameters`: walk the autograd graph after forward + used-bitmap all-reduce | `used_params`, `forward`, `_finalize` |
| `static_graph`: walk once, reuse | `forward` |
| a bf16 "compression hook" | `_launch` (`compress="bf16"`) |

`noise_scale.py` estimates the gradient noise scale (≈ critical batch) from the norm of each rank's gradient
before the all-reduce and the norm of the averaged gradient after it (McCandlish et al. 2018, App. A).

## Run

```bash
cd /home/o-mahfoudhi/PycharmProjects/LowLevel
/home/o-mahfoudhi/anaconda3/envs/Experiment/bin/python -m pytest Training/T19_ddp -q   # 9 passed, ~40 s
/home/o-mahfoudhi/anaconda3/envs/Experiment/bin/python Training/T19_ddp/bench_buckets.py # optional, ~1 min
```

Everything runs on CPU with the `gloo` backend (2–4 processes, free port chosen automatically).

## What the tests prove

1. **Correctness.** MiniDDP gradients equal (a) one process training on the whole global batch and (b) torch
   DDP, for 3 SGD steps, at world sizes 2 and 4, with and without `gradient_as_bucket_view` (then `.grad`
   shares storage with the bucket).
2. **What torch 2.13 DDP really does** (12 × `Linear(256, 256)`, 263,168 B per layer, comm hook records buckets):
   - default (`find_unused_parameters=False`): iteration 0 uses **one bucket of 3,158,016 B** (no overlap at
     all), then DDP rebuilds the buckets in the observed gradient order: **[1,052,672 B, 2,105,344 B]** — the 1 MiB
     first bucket holds the *last* four layers. `assign_buckets(params, 25 MiB, 1 MiB)` reproduces this exactly.
   - `find_unused_parameters=True`: buckets are never rebuilt; they are packed in forward order and reversed, so
     the small bucket ends up **last**: [2,106,368 B, 1,051,648 B].
3. **Overlap.** Bucket 0's all-reduce is launched before the last gradient is produced; launches are in bucket
   order 0, 1, 2, …
4. **Gradient accumulation.** Two micro-steps with `no_sync` on the first equal the big-batch gradient when the
   loss is the *summed* token loss × world / global token count (uneven token counts per micro-batch). One sync
   per optimizer step. The trap: run forward outside `no_sync` and only backward inside, and both MiniDDP and torch
   DDP still all-reduce.
5. **Unused parameters.** Without `find_unused_parameters` the reduction never completes (MiniDDP raises; torch
   DDP raises at the next forward). With it, results match the reference and torch DDP, including a parameter used
   only on odd ranks; a parameter unused everywhere keeps `.grad = None`. With `static_graph=True` the walk runs once.
6. **bf16 on the wire** stays within 2% of the fp32 all-reduce for this model.
7. **Noise scale.** On synthetic per-example gradients with known covariance, the DP estimator recovers
   B_simple = tr(Σ)/|G|² within 15%.

## Benchmark output (local, illustrative)

Measured on a shared 32-core host with load average ≈ 35 (other jobs running), torch 2.13, 1 thread per rank.
Timings swing by 2–3× between runs; only the orders of magnitude are meaningful.

```
# run of 2026-11-13 (torch 2.13.0+cu130):
1) 16 MiB all-reduce, world 4, split into k buckets (all launched async):
      1 buckets of    16384 KiB:    56.1 ms
     16 buckets of     1024 KiB:    98.4 ms
    256 buckets of       64 KiB:  1695.2 ms
   1024 buckets of       16 KiB:  6535.4 ms
# an earlier run:
      1 buckets of    16384 KiB:    16.5 ms     (41.6 ms in another run)
   1024 buckets of       16 KiB:  5260.1 ms     (3217.0 ms in another run)
2) find_unused_parameters, world 2, 300 x Linear(16, 16):
  MiniDDP find_unused         : graph walk visited 21600 nodes in 18 walks   (1,200 per iteration)
  MiniDDP find_unused+static  : graph walk visited 1200 nodes in 1 walks
```

Many tiny collectives are latency-bound (gloo pays milliseconds per collective here; NCCL pays microseconds,
but the same shape holds). The graph walk is proportional to the autograd graph size every iteration; static
graphs pay it once.

Torch's own find_unused_parameters timings are within noise on this host; it prints a warning that the flag
"results in an extra traversal of the autograd graph every iteration" when nothing is unused.

Not modelled: bucket rebuild, multiple dtypes/devices per bucket, `join()` for uneven inputs, CUDA streams.
