# T29 - Profiling distributed training (hands-on)

Small, runnable versions of the tools Lesson 29 talks about. Everything runs on one local GPU
(RTX 4080 Laptop, PyTorch 2.13, CUDA 13); the analyzer tests also run on CPU.

| File | What it shows |
|---|---|
| `capture_trace.py` | `torch.profiler` with a `schedule` (skip_first=2, wait=1, warmup=1, active=3) on a 2-block bf16 transformer; exports a Chrome/Kineto trace per cycle from `on_trace_ready`. `--sync-every 1` adds a `loss.item()` per step, `--stall-ms 5` a fake data-loader stall. |
| `analyze_trace.py` | The D19 coding answer: top-10 kernels by total time, % of the window in NCCL kernels, exposed (non-overlapped) communication, compute-stream idle time, host syncs, per-step GPU time, and a straggler hint across rank files. |
| `sync_hunt.py` | `torch.cuda.set_sync_debug_mode("error")` over common syncing ops, including MoE token-count patterns and their sync-free fixes. |
| `rank_timer.py` | Always-on per-section GPU timing with double-buffered CUDA events (read step k-1 during step k), the straggler-detection pattern in Kolibri-1's tech report. Never synchronises. |
| `bench.py` | Wall clock without sync vs wall clock + sync vs CUDA events (median and IQR). |

## Run
```bash
cd /home/o-mahfoudhi/PycharmProjects/LowLevel
PY=/home/o-mahfoudhi/anaconda3/envs/Experiment/bin/python
$PY -m pytest Training/T29_profiling -q           # 11 tests, about 3-5 s on the RTX 4080 Laptop
cd Training/T29_profiling
$PY capture_trace.py --out-dir traces              # prints a key_averages table, writes traces/rank0_step7.json
$PY analyze_trace.py traces/*.json
$PY capture_trace.py --out-dir traces_sync --sync-every 1 && $PY analyze_trace.py traces_sync/*.json
$PY sync_hunt.py ; $PY bench.py
```
Open any trace at https://ui.perfetto.dev (turn on flow events to see CPU launch -> kernel arrows).

## Expected output (measured on the RTX 4080 Laptop, 2026-11-07)
- Clean run: 3 recorded steps, GPU window 10.1 ms (3.37 ms per step), compute-stream idle 3.3%.
  The CPU-side `ProfilerStep#N` spans are only 2.0-2.2 ms: the CPU runs ahead of the GPU, so a CPU
  span is not the step time.
- `--sync-every 1`: 3 `cudaStreamSynchronize` calls (3.8 ms of CPU waiting) and 3 DtoH copies; the CPU
  step spans grow to 3.45 ms (they now wait for the GPU) and compute-stream idle rises to 5.5%.
- `--stall-ms 3`: window 14.1 ms, compute-stream idle 4.3 ms (30%): about 1.9 ms of GPU idle per step.
- `sync_hunt.py`: `.item()`, `if t:`, boolean-mask indexing, `nonzero`, 1-argument `where`, list
  indexing, `torch.tensor(list, device="cuda")`, pageable `.to("cuda")`, `.tolist()`, `bincount`
  (even with `minlength`) and `repeat_interleave` without `output_size` all synchronise.
  3-argument `where`, CUDA index tensors, `scatter_add_` into a preallocated count vector,
  `repeat_interleave(..., output_size=n)` and pinned `non_blocking` copies do not.
- `bench.py` (8 bf16 4096^3 matmuls): wall clock without sync 0.14 ms (launch only), CUDA-event median
  16.7 ms (IQR 0.06 ms), about 66 TFLOP/s.

## Same scripts on a loaded host (re-measured 2026-11-10, load average ~32 on 32 cores from other jobs)
A free GPU but a busy CPU turns the toy loop launch-bound - a live "noisy neighbour" example:
- Clean run: CPU `ProfilerStep#N` spans grow from 2.0-2.2 ms to 4.0-4.1 ms, now as long as the GPU work
  (4.0-4.2 ms per step), and compute-stream idle rises from 3.3% to 20%. Kernel time is unchanged (9.8 ms busy).
- `--stall-ms 3`: the 3 ms sleep costs ~13 ms per step (the thread loses its core), idle 79%.
- `bench.py`: launch-only wall clock 0.57 ms, wall clock + sync 22.9 ms (34% too high), CUDA events still
  17.0 ms (IQR 0.03 ms). Events are robust to host noise; wall clocks are not.
- Before benchmarking, check `uptime` (host load) and `nvidia-smi --query-compute-apps=pid,name --format=csv`
  (another process on the same GPU time-slices it, which shows up as gaps on your stream with no CPU cause).

## Trace schema PyTorch 2.13 writes (verified on these traces)
Top level: `schemaVersion`, `deviceProperties`, `distributedInfo` (backend, rank, world_size, pg_config,
nccl_version), `traceEvents`, plus CUDA/CUPTI versions. In `traceEvents`:

| `ph` / `cat` | What it is | Key fields |
|---|---|---|
| `X` / `cpu_op` | ATen operators (`aten::mm`, `c10d::allreduce_`) | pid/tid = process/thread, `args["External id"]`, `Sequence number` |
| `X` / `user_annotation` | `record_function` ranges, `ProfilerStep#N`, `nccl:all_reduce` | on the CPU thread |
| `X` / `cuda_runtime`, `cuda_driver` | `cudaLaunchKernel`, `cudaMemcpyAsync`, `cudaStreamSynchronize`; Triton/Inductor launch via `cuLaunchKernel` | `args.correlation` |
| `X` / `kernel`, `gpu_memcpy`, `gpu_memset` | GPU work | pid = device, tid = stream, `args.stream`, `args.correlation`, grid, block, registers, occupancy |
| `X` / `gpu_user_annotation` | annotation ranges projected onto the GPU | unreliable for steps: backward kernels are launched from the autograd thread |
| `s`, `f` / `ac2g` | flow arrow CPU launch -> GPU kernel | `id` = correlation |
| `s`, `f` / `fwdbwd` | flow arrow forward op -> its backward op | |

## Notes and limits
- A 1-rank NCCL all-reduce launches no GPU kernel (only the `c10d::allreduce_` CPU op), and one GPU
  cannot host two NCCL ranks. So the NCCL metrics are tested on synthetic traces that copy the real
  field layout and use NCCL's `ncclDevKernel_*` kernel names.
- MoE dispatch kernels (DeepEP and similar) do not start with `nccl`: pass `--comm-regex` to count them.
- Cross-check with Holistic Trace Analysis 0.5.0 on the same traces: the analysed window matches HTA's
  `kernel_time` to within 1 us when the same steps are selected (`--drop-last` mimics HTA's default of
  ignoring the last step). HTA's idle time comes out 100-200 us higher, partly because it stores
  timestamps as integer microseconds, which turns sub-microsecond gaps between back-to-back kernels into
  whole-microsecond gaps (exact 174 us vs 291 us with integer rounding vs HTA 384 us on the clean trace).
- Nsight Systems 2026.1 on the same loop with `.item()` every step: `nsys analyze -r cuda_api_sync`
  lists one `cudaStreamSynchronize` per step (1.1-1.8 ms each); `nsys stats --report cuda_api_sum`
  shows `cudaLaunchKernel` at a 2.2 us median over 296 calls; the `gpu_gaps` rule found nothing because
  its threshold is a whole number of milliseconds (`gpu_gaps:gap=<ms>`, default 500).
