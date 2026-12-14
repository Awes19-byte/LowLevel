# T26 — Activation memory & recompute (hands-on)

Backs Lesson 26 of the Training track: activation-checkpointing policies, offload, memory snapshots and OOM forensics.

| File | What it shows |
|---|---|
| `sac_model.py` | A Kolibri-shaped toy (GQA attention through SDPA/FlashAttention, top-k MoE with thin SwiGLU experts, fixed balanced routing so there are no host syncs). Policies on `torch.utils.checkpoint` (non-reentrant): none, full AC, AC on every second block, op-level SAC that saves GEMM and attention outputs, Kolibri-style SAC that recomputes the whole MoE FFN including dispatch, a `MUST_CPU_OFFLOAD` SAC policy, `save_on_cpu`, and `AsyncOffload` (saved-tensor hooks copying on a side stream with events, no prefetch). For each one it measures what is still allocated when backward starts, the fwd+bwd peak (`torch.cuda.max_memory_allocated`), the step time (CUDA events), and the FLOPs actually executed (`FlopCounterMode`, the HFU numerator). It also measures pinned host-device copy bandwidth. |
| `memory_snapshot.py` | `_record_memory_history` + `_dump_snapshot` for two steps, then a text "memory_viz" that replays the trace, finds the peak and lists the tensors alive at the peak by source line. Also: the fragmentation devlog example with and without `expandable_segments`, three logging "leaks", and a real OOM message produced inside a per-process memory cap. |
| `test_t26_activation.py` | 14 tests (8 CPU, 6 GPU). |

## Run

```bash
cd /home/o-mahfoudhi/PycharmProjects/LowLevel
PY=/home/o-mahfoudhi/anaconda3/envs/Experiment/bin/python
$PY Training/T26_activation/sac_model.py
$PY Training/T26_activation/memory_snapshot.py      # writes t26_snapshot.pickle: drag it into pytorch.org/memory_viz
$PY -m pytest Training/T26_activation -q            # 14 passed in ~18 s
```

## Expected output (RTX 4080 Laptop, PyTorch 2.13, bf16; times vary ±10% on a shared host)

`sac_model.py`, 4 blocks, d = 512, 8 experts, top-4, expert width 256, 4 × 2,048 = 8,192 tokens:

```
policy            held at bwd start   peak fwd+bwd      step  exec FLOPs
none                     978 MiB  1.00x     1042 MiB   28.09 ms     1.000x
full                      40 MiB  0.04x      341 MiB   34.95 ms     1.308x
full_every2              513 MiB  0.52x      577 MiB   31.00 ms     1.154x
sac_gemm                 410 MiB  0.42x      618 MiB   30.57 ms     1.000x
sac_moe                  154 MiB  0.16x      426 MiB   32.06 ms     1.112x
save_on_cpu               16 MiB  0.02x      152 MiB  193.68 ms     1.000x
offload_async             18 MiB  0.02x      155 MiB  183.47 ms     1.000x
pinned copies: device->host 14.2 GB/s, host->device 15.1 GB/s
```

The memory and FLOP columns repeat exactly on every run. The times are medians of 8 steps on a host whose load
average was ~40 (other jobs); single runs occasionally show a policy 2x slower, so rerun before trusting one number.

What to notice:
- **Held is not the peak.** Full AC holds 40 MiB, but the peak is 341 MiB: one block is rebuilt during its backward.
  `sac_gemm` holds less than `full_every2` yet peaks higher, because its recomputed pointwise tensors appear in backward.
- **The MoE internals dominate.** Recomputing only the MoE FFN plus dispatch (`sac_moe`) keeps 16% of the bytes for
  +11% executed FLOPs. That is Kolibri's choice.
- **Full AC executes exactly one extra forward: 1.308×, not 4/3.** The gap is bookkeeping, not savings:
  `FlopCounterMode` books FlashAttention's backward at 2.5× its forward (its own recompute), so the no-recompute
  baseline is 3.24 forwards, not 3. Early stop (`early_stop=True`, the default) changes nothing in this block,
  because the block ends in a combine (`index_add`) and a residual add, not a matmul; on CPU, where SDPA is not
  counted, full AC is exactly 4/3 with early stop on or off. In a block that ends in a matmul
  (`x + down(gelu(up(x)))`) early stop skips that matmul: 7N instead of 8N (Lesson 01). A test checks
  "early stop off = none + one forward".
- **Offloading everything is 6–7× slower** at ~15 GB/s of pinned copies, async or not. ~1 GB leaves and comes
  back each step: ≈ 70 ms per direction against a 28 ms step. A side stream cannot hide copies that are longer
  than the compute. This matches the PyTorch tutorial's warning (ResNet-152: 48 → 5 GB at a 6× slowdown).
- **SAC has a CPU cost.** At 2,048 tokens per step (`Cfg()` default) two runs gave none 8.8 ms, full AC 12.1–16.4 ms,
  `sac_gemm` 24.8 ms (host load average ~40). SAC executes no extra FLOPs here but runs a Python `TorchDispatchMode` on every op, so it is
  slower than full AC when kernels are small. At 8,192 tokens the GPU work hides it. This overhead is one reason
  torch_remat (region-based, no dispatch mode) replaced op-level SAC in TorchTitan.
- **`MUST_CPU_OFFLOAD` does nothing in eager 2.13.** The eager SAC dispatch mode caches only `*_SAVE` outputs and
  treats every other policy as recompute. The offload is implemented in the `torch.compile` path (not tested here). A test pins this behaviour.

`memory_snapshot.py`:

```
peak live bytes from the trace 309 MiB vs max_memory_allocated 312 MiB
tensors alive at the peak, by source line:
      64.0 MiB  line 115: y = torch.bmm(F.silu(g) * u, self.w2).view(-1, c.d)
      32.1 MiB  line 116: y = y * gates.flatten()[order].unsqueeze(1)
      32.1 MiB  line  66: return (xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + ...
      32.0 MiB  line 112: xd = x.index_select(0, tok)          # dispatch
      32.0 MiB  line 113: h = torch.bmm(xd.view(c.n_exp, -1, c.d), self.w13)
      ...
8x16 MiB, free, 4x32 MiB, expandable_segments=False: allocated 128 MiB, reserved 256 MiB
8x16 MiB, free, 4x32 MiB, expandable_segments=True: allocated 128 MiB, reserved 140 MiB
leak demo  clean: allocated after each step (MiB) [78, 78, 78]
leak demo detach: allocated after each step (MiB) [80, 82, 84]
leak demo  graph: allocated after each step (MiB) [324, 567, 811]
capped OOM message:
  CUDA out of memory. Tried to allocate 64.00 MiB. GPU 0 has a total capacity of 11.60 GiB of which 10.63 GiB is
  free. Including non-PyTorch memory, this process has 472.00 MiB memory in use. ... 237.48 MiB allowed; Of the
  allocated memory 208.25 MiB is allocated by PyTorch, and 23.75 MiB is reserved by PyTorch but unallocated. If
  reserved but unallocated memory is large try setting PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True ...
```

- The 256 vs 140 MiB result reproduces the PyTorch allocator devlog (2026-06-01) exactly: 7 × 20 MiB pages.
- `out.detach()` shares storage, so "logging a detached tensor" leaks the whole tensor (2 MiB per step here).
  Running an eval forward without `torch.no_grad()` and keeping its result keeps all its saved activations (~243 MiB per step).
- The OOM message also lists other processes on the GPU. Here those were other jobs sharing the laptop GPU.

## Tests

- Bitwise-identical gradients for every recompute policy (CPU, fp32).
- Dropout under checkpoint needs `preserve_rng_state=True` (the default).
- Executed FLOPs: `sac_gemm` = none exactly; `sac_moe` − none = one forward of the expert GEMMs exactly;
  the `MUST_CPU_OFFLOAD` policy = `sac_moe` in eager. Full AC with early stop off = none + one forward exactly.
- GPU: full AC holds exactly (L−1) bf16 block inputs plus the fp32 loss input (±1 MiB); ordering
  full < sac_moe < sac_gemm < none; sac_moe/none < 0.3; peak ≫ held for full AC.
- GPU: async-offload gradients agree with the reference to within the reference's own run-to-run noise
  (the dispatch backward is an atomic `index_add` in bf16, so two plain runs already differ by ~0.7% max relative).
- GPU: the snapshot replay peak is within 3% of `max_memory_allocated`; fragmentation 128/256 MiB, smaller with
  expandable segments; leak growth equals the logged tensor's bytes; the capped OOM message names the reserved-but-unallocated gap.
