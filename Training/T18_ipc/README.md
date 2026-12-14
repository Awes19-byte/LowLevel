# T18 — CUDA IPC, symmetric memory and a toy NVSHMEM

Companion code for Training lesson 18, "NVSHMEM, IPC & symmetric memory" (interview questions B22, F9, F10, F15, H7).
One local GPU is enough: real multi-GPU NVSHMEM / SymmetricMemory code appears only as a clearly marked sketch.

| File | What it shows | Needs |
|---|---|---|
| `ipc_demo.py` | Two processes share **one CUDA allocation with zero copies**. Route A unpacks what `torch.multiprocessing` sends for a CUDA tensor: a 66-byte handle (2 header bytes + the 64-byte `cudaIpcMemHandle` of the *whole* caching-allocator segment), the tensor's byte offset inside that segment, an IPC event handle for ordering, and a shared-memory ref-count slot. Route B does the same with the raw driver API through `ctypes` (`cuMemGetAddressRange`, `cuIpcGetMemHandle`, `cuIpcOpenMemHandle`), and wraps the foreign pointer with `__cuda_array_interface__`. | 1 GPU |
| `symm_mem_demo.py` | `run_world1()` **runs** PyTorch SymmetricMemory at world size 1 (CUDA backend): `symm_mem.empty` → `rendezvous` → handle fields (`buffer_ptrs`, signal pad) → `one_shot_all_reduce` → `fused_all_gather_matmul`. `multi_gpu_sketch()` is a **sketch, not run**: it needs ≥ 2 NVLink GPUs (NVSHMEM's backend refuses a 1-rank group). | 1 GPU |
| `toy_shmem.py` | A **toy NVSHMEM on the CPU**: one shared-memory heap per process ("PE"), symmetric `malloc` (same offset everywhere, then a barrier), one-sided `put`, `signal`, `wait_until`. Then MoE dispatch two ways, like DeepEP's two kernel families: *counts* (notify round with the count matrix, then exact-offset puts, dedup per destination PE) and *slots* (fixed per-(expert, sender) regions, one round, one copy per (token, expert), memory sized for the worst case). | CPU |
| `host_sync_cost.py` | The GPU idle gap a host round trip (`counts.tolist()` between two kernels, as in a host-launched MoE dispatch) opens, measured with CUDA events, plus the CPU cost of one eager launch. | 1 GPU |
| `test_t18_ipc.py` | 9 tests: zero-copy + in-place visibility, handle = header + raw handle, one handle per segment, raw driver round trip, SymmetricMemory at world size 1, both toy layouts vs a communication-free reference, "no signal, no data", the host-sync gap. GPU tests skip without CUDA. | — |

## Run

```bash
cd /home/o-mahfoudhi/PycharmProjects/LowLevel
/home/o-mahfoudhi/anaconda3/envs/Experiment/bin/python -m pytest Training/T18_ipc -q   # 9 passed, ~15 s

cd Training/T18_ipc
PY=/home/o-mahfoudhi/anaconda3/envs/Experiment/bin/python
$PY ipc_demo.py        # ~10 s (spawns 4 child processes)
$PY symm_mem_demo.py   # ~3 s
$PY toy_shmem.py       # < 1 s
$PY host_sync_cost.py  # ~2 s
```

## Expected output (RTX 4080 Laptop, torch 2.13.0+cu130; addresses and times vary)

```
[A] torch.multiprocessing (unpacked)
  handle: 66 bytes = 2-byte header b'\x03c' + 64-byte cudaIpcMemHandle
  64-byte part equals the raw cuIpcGetMemHandle of the segment: True
  segment 2 MiB, tensor at byte offset 4096 (driver says 4096); event handle 64 bytes, event_sync_required=True
  parent VA 0x709cd6801000  child VA 0x7fa3c8601000  (same physical memory)
  child saw sum 2147450880 (expected 2147450880); child allocated 0 new bytes; parent sees x2: True

[B] raw driver API
  cuIpcOpenMemHandle took 0.26 ms; child saw sum 3145728; parent now sees 4.0 everywhere: True

[C] cost of opening a handle vs copying the data
       1 MiB: rebuild (IPC open)   0.30 ms, a device-to-device copy instead   0.04 ms
     256 MiB: rebuild (IPC open)   0.32 ms, a device-to-device copy instead   1.56 ms
```

```
4 PEs x 32 tokens, top-4 of 16 experts (4 per PE)
symmetric offsets identical on every PE: True
  PE0: counts layout  97 rows (dedup per PE) ok=True | slots layout 137 copies (per expert) ok=True
  ...
receive memory on PE0: exact 3104 B (counts layout) vs 16384 B reserved (slots: 4 experts x 4 senders x 32 slots)
sync rounds before data can land: counts layout 2 (counts, then data); slots layout 1
```

```
GPU idle gap between two kernels, nothing in between :    1.0 us
GPU idle gap with counts.tolist() in between         :   15.7 us     (16-35 us over 3 runs on a busy laptop host)
CPU cost of one eager kernel launch (back to back)   :    2.7 us     (2.7-13 us, host-load dependent)
```

## What to notice

* **The handle names a segment, not a tensor.** The caching allocator carves many tensors out of one `cudaMalloc`
  segment (2 MiB for small tensors), and CUDA can only share whole allocations. So PyTorch sends the segment's handle
  plus the tensor's offset, and the receiver must never resize the storage.
* **Opening costs ~0.3 ms whatever the size**; copying grows with the bytes. Open handles once (at start-up or at a
  `rendezvous`), never per step.
* **Lifetime and ordering are your problem.** The producer must keep the tensor alive while any consumer uses it
  (PyTorch keeps a ref-count in a shared-memory file and warns "Producer process has been terminated before all shared
  CUDA tensors released"). PyTorch orders the consumer after the producer's pending kernels with an IPC event; the raw
  route has no event, so the producer synchronises before sending the handle.
* **Symmetric allocation needs a barrier.** In an early version of `toy_shmem.py`, `malloc` zero-filled the new
  object. A fast peer had already written its signal there, and the zeroing erased it: a deadlock. `nvshmem_malloc`
  is collective and ends with a barrier for exactly this reason.
* **The two dispatch layouts trade rounds for memory**, as DeepEP's normal and low-latency kernels do. Scale the
  slots layout to Kolibri-sized training batches (48 local experts × 8 senders × 49,152 slots × 2,560 × 2 B) and it
  would need about 97 GB per GPU. That is why low-latency kernels are only for decode-sized batches.

Gotchas met while writing this: a `ctypes` `c_char` array field stops at the first NUL byte (use `string_at`), and
spawned children under pytest crashed on an MKL/libgomp clash until `numpy` was imported before `torch`.
