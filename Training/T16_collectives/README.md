# T16 — Collectives from scratch (ring all-reduce / all-gather, deadlocks, precision, busbw)

Companion code for Training lesson 16, "Collectives and their cost". It covers interview questions F17, R5, F2, F4 and F14.
Everything runs on CPU with the `gloo` backend, using 2–4 processes started by `torch.multiprocessing`.

| File | What it shows |
|---|---|
| `ring_common.py` | `launch()` starts N gloo processes. It picks a free `MASTER_PORT` by binding to port 0. `ring_exchange()` sends right and receives left in one `batch_isend_irecv`, so it cannot deadlock. |
| `ring_allreduce.py` | `ring_all_reduce_()` is a ring **reduce-scatter** (N−1 steps) followed by a ring **all-gather** (N−1 steps). It handles odd sizes through `torch.tensor_split` and returns the bytes it sent, which equal 2(N−1)/N·S. `ring_reduce_scatter_()` runs the first half alone and returns the shard this rank owns, which is what FSDP keeps. |
| `ring_allgather.py` | `ring_all_gather_()` is the **in-place** ring all-gather, following NCCL's convention that the send buffer sits at offset `rank*count` of the receive buffer. `ring_all_gather()` is the out-of-place version, which needs one extra copy. |
| `deadlock_demo.py` | A naive blocking `send` then `recv` on every rank **deadlocks**, because a gloo `send` waits for the matching `recv`. It is fixed with even/odd ordering or with `batch_isend_irecv`. |
| `precision.py` | Error of a ring reduction when partial sums are rounded to bf16 at every hop, compared with fp32 and with "bf16 on the wire, fp32 accumulation". |
| `bench_collectives.py` | Time, **algbw** and **busbw** (nccl-tests definitions) of our rings vs `dist.all_reduce` / `dist.all_gather`, across message sizes. |
| `test_t16_collectives.py` | Covers world sizes 2/3/4 and odd sizes (1, 7, 1001, 4099). It checks the results against `torch.distributed`, the byte counts, the deadlock and its fixes, error growth and the busbw factors. |

## Run

```bash
cd /home/o-mahfoudhi/PycharmProjects/LowLevel
/home/o-mahfoudhi/anaconda3/envs/Experiment/bin/python -m pytest Training/T16_collectives -q   # 10 passed, ~17 s

cd Training/T16_collectives
PY=/home/o-mahfoudhi/anaconda3/envs/Experiment/bin/python
$PY precision.py          # < 1 s
$PY deadlock_demo.py      # ~5 s (the naive version waits for its 3 s timeout)
$PY bench_collectives.py --world 4   # ~10 s
```

## Expected output (measured on the course laptop, torch 2.13.0, gloo on CPU)

`precision.py` (16,384 bf16 gradient values per rank; relative L2 error vs an exact float64 sum):

```
 ranks   fp32 ring   bf16 ring  bf16 wire+fp32 acc
     2    0.00e+00    1.83e-03            0.00e+00
     8    0.00e+00    3.64e-03            0.00e+00
    16    1.02e-09    5.01e-03            1.02e-09
    64    3.56e-09    9.76e-03            3.56e-09
   128    5.83e-09    1.37e-02            5.83e-09
   768    2.08e-08    3.24e-02            2.08e-08
```

The bf16 error grows roughly like 0.3·u·√N, with u = 2⁻⁸. Rounding the running sum to bf16 at every hop is what hurts. Sending the raw bf16 contributions and summing them in fp32 costs the same bytes and adds no measurable error.

`deadlock_demo.py`:

```
[naive   ] rank 0: timed out after 3.0 s (deadlock)
[even_odd] rank 1: received from rank 0 in 0.001 s
[batched ] rank 0: received from rank 2 in 0.000 s
```

`bench_collectives.py --world 4` (excerpt; CPU numbers, only the *shape* matters):

```
all_reduce  ring (ours)          0.004 MiB     8.703 ms algbw   0.00 GB/s  busbw   0.00 GB/s
all_reduce  ring (ours)          0.250 MiB     1.292 ms algbw   0.20 GB/s  busbw   0.30 GB/s
all_reduce  ring (ours)          4.000 MiB     4.774 ms algbw   0.88 GB/s  busbw   1.32 GB/s
all_reduce  ring (ours)         64.000 MiB    49.358 ms algbw   1.36 GB/s  busbw   2.04 GB/s
all_reduce  dist.all_reduce     64.000 MiB    44.025 ms algbw   1.52 GB/s  busbw   2.29 GB/s
```

busbw ramps with message size because the fixed per-step latency (α) dominates small messages. On GPUs with NCCL the same ramp appears with the knee at megabytes, not kilobytes.

## On GPUs (not run here: needs ≥ 2 GPUs)

The ring functions are backend-agnostic. Under `torchrun --nproc-per-node 8`, call
`torch.cuda.set_device(local_rank)`, then `dist.init_process_group("nccl", device_id=torch.device("cuda", local_rank))`,
and move the tensors to `cuda`. `batch_isend_irecv` then becomes one `ncclGroupStart/ncclGroupEnd` group.
For real numbers, use NVIDIA's `nccl-tests` (`all_reduce_perf -b 8 -e 8G -f 2 -g 8`) rather than a Python loop.
