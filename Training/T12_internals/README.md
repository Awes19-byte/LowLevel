# T12 - PyTorch runtime internals (hands-on)

Small demos for Lesson 12. Each one prints what it measures and has a pytest that checks invariants,
not timings (the local GPU is shared). Measured with PyTorch 2.13 (CUDA 13) on an RTX 4080 Laptop GPU.

| File | What it shows |
|---|---|
| `hook_order.py` | The firing order of every hook: module forward pre/post, saved-tensor pack/unpack, Node pre/post, tensor hooks, post-accumulate-grad hooks, module full-backward hooks, `queue_callback`. CUDA backward runs on the engine's per-device worker thread, CPU backward on the caller's thread. `MiniReducer` = DDP's bucketing idea on post-accumulate-grad hooks. |
| `sync_router.py` | `torch.cuda.set_sync_debug_mode("warn")` counts the syncs in an MoE router: `bincount` + `.tolist()` + `.item()` = 4 syncs per call, the `scatter_add_` / `cumsum` / `argsort` version = 0. Plus a "find the sync" table. |
| `stream_race.py` | Use-after-free through the caching allocator when a side stream still reads a freed buffer (fixes: `record_stream`, keepalive + `wait_event`); read-before-write without `wait_stream`; CPU run-ahead: `record_stream` used 6 buffers for 6 layers, keepalive exactly 2. |
| `alloc_stats.py` | Allocator rules (512 B rounding, 2 MiB / 20 MiB / own segments), allocation-order fragmentation (256 vs 128 MiB), wobbling shapes with and without `expandable_segments:True`, OOM under a 400 MiB cap, and what `empty_cache` does. Each config runs in a fresh subprocess. |
| `meta_init.py` | Kolibri-1-shaped skeleton on the meta device (78,103,074,560 params, 0 bytes); meta -> `to_empty` -> `init_weights` equals eager init; FSDP2 `fully_shard` on meta with gloo (each rank materialises half), the CPU DTensor RNG pitfall and a per-parameter seeded fix. |
| `gc_demo.py` | A full GC over ~2M tracked objects vs after `gc.freeze()`; the probability that some of 768 ranks pauses. |

## Run
```bash
cd /home/o-mahfoudhi/PycharmProjects/LowLevel
PY=/home/o-mahfoudhi/anaconda3/envs/Experiment/bin/python
$PY -m pytest Training/T12_internals -q        # 23 tests, ~15 s (GPU tests skip without CUDA)
cd Training/T12_internals
$PY hook_order.py --cuda ; $PY sync_router.py ; $PY stream_race.py
$PY alloc_stats.py ; $PY meta_init.py ; $PY gc_demo.py
```

## Expected output (RTX 4080 Laptop, 2026-11-10, host load average ~30)
- `sync_router.py`: naive 4 syncs, sync_free 0. `bincount` alone = 2 sync events (it reads the max index
  on the host to size its output); `histc`, `scatter_add_`, `argsort`, three-argument `where`: none.
- `stream_race.py`: no fix -> the comm summed 7,340,032 instead of 1,048,576 (it read the next layer's 7s);
  both fixes correct; `record_stream` 6 distinct buffers for 6 layers, keepalive 2.
- `alloc_stats.py` (default -> expandable): 8x16 then 4x32 MiB reserves 256 -> 140 MiB; wobbling shapes:
  peak allocated 333 MiB, peak reserved 464 -> 340 MiB, inactive split 213 -> 0 MiB; under a 400 MiB cap
  the default config OOMs after 1 retry with ~125 MiB reserved-but-unallocated, expandable fits.
  `empty_cache`: reserved 128 -> 64 MiB (live tensors stay), 1 device-wide sync, next alloc calls cudaMalloc.
- `meta_init.py`: skeleton in ~0.03 s, 312.4 GB if fp32, 0.61B params per GPU at 128-way sharding.
- `gc_demo.py`: ~260 ms full collection over ~2M objects; ~0 ms after freeze; 53.6% / 99.96% of steps
  have a paused rank at 0.1% / 1% per-rank probability.
