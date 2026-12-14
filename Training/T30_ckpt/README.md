# T30 — Reliability & checkpointing (hands-on)

Everything runs on CPU with the `gloo` backend (2–4 processes), so it works on a laptop. Two tests also use
the local GPU if there is one (async staging with `DefaultStager`, and sync-free metrics).

| File | What it shows |
|---|---|
| `ckpt_lib.py` | A tiny MoE language model with dropout and an EQB-style router bias (a buffer updated from global token counts, like Kolibri's `moe.router.expert_bias`); a step-indexed data loader whose whole state is two integers; `AppState`, a DCP `Stateful` that holds everything an exact resume needs; a launcher that spawns fresh gloo processes. |
| `experiments.py` | (1) save on 2 FSDP2 ranks, load on 4 ranks as FSDP-4 and as HSDP 2x2 (resharding on load); (2) `dcp.async_save` on its own gloo group: blocked time vs total write time, and a snapshot that stays intact while training continues; the PyTorch 2.9+ `DefaultStager` path on a GPU; (3) bitwise resume across a real process restart, with negative controls; (4) the SDC tripwire on HSDP 2x2 with one 1-ulp flip. |
| `goodput.py` | The lesson's arithmetic: job MTBF, Young/Daly interval, waste model, Meta's ETTR formula, Kolibri's official recovery numbers and what they imply, straggler-eviction break-even, P99 spare-pool size. |
| `sdc.py` | Cross-replica fingerprints: a position-weighted 64-bit hash of every local shard's raw bytes, all-gathered over the *replicate* mesh dimension; the odd one out is the suspect GPU (any single flipped bit changes the hash). |
| `metrics.py` | `AsyncMetrics`: device-side running sums + non-blocking copy to pinned memory + CUDA event, so logging never forces a host sync; one-line JSON events. |
| `test_t30_*.py` | 21 tests that assert all of the above. |

## Run

```bash
cd /home/o-mahfoudhi/PycharmProjects/LowLevel
/home/o-mahfoudhi/anaconda3/envs/Experiment/bin/python -m pytest Training/T30_ckpt -q     # 20-50 s depending on host load, 21 passed
/home/o-mahfoudhi/anaconda3/envs/Experiment/bin/python Training/T30_ckpt/experiments.py    # short report
/home/o-mahfoudhi/anaconda3/envs/Experiment/bin/python Training/T30_ckpt/goodput.py        # Kolibri numbers
```

## Expected output (`experiments.py`, timings vary)

```
reshard 2 -> fsdp4    placements=(Shard(dim=0),)              rows/rank=2  params bitwise equal: True
reshard 2 -> hsdp2x2  placements=(Replicate(), Shard(dim=0))  rows/rank=4  params bitwise equal: True
async_save: snapshot intact while training continued: True; 32 MiB/rank blocked 11.3 ms of 78.3 ms
bitwise resume (full state): True
  forget sched  -> bitwise equal: False   (must be False)
  forget loader -> bitwise equal: False   (must be False)
  forget rng    -> bitwise equal: False   (must be False)
  forget bias   -> bitwise equal: False   (must be False)
SDC tripwire (HSDP 2x2, 1 ulp flipped on rank 3): clean=[] suspects in replicate group [1, 3]: [1]
```

On the RTX 4080 Laptop the `DefaultStager` test returned from `async_save` in ~7 ms, finished staging at
~44 ms and the upload at ~144 ms, and the checkpoint still held the pre-`optimizer.step()` weights.

## Things these tests taught us (also in the lesson)

- `dcp.load` copies values **in place into the tensors your `state_dict()` returned**, before
  `load_state_dict()` runs. To "not save" something, leave it out of `state_dict()` (that is what
  `register_buffer(..., persistent=False)` does), don't try to undo it afterwards.
- A resharded load (2 -> 4 ranks, or FSDP -> HSDP) is bitwise for the *stored* state, but training on the new
  layout matches the old one only to rounding (different batch split and reduction tree). Test resharded
  resumes with tolerances; test same-layout resumes bitwise.
- RNG states are per rank. Here they are gathered into one replicated list (DCP writes one copy); with a
  different world size they no longer apply, so the resharding test deliberately does not restore them.
- Hash the raw bytes of a *flattened* view (`reshape(-1).view(torch.uint8)`): viewing a 3-D expert tensor as bytes keeps
  its shape, and the position weights must never be 0 mod the modulus, or a flip at that byte goes unseen.
- `torch.cuda.set_sync_debug_mode("error")` is a prototype: a good tripwire for hidden syncs, not a proof.
