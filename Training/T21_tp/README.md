# T21 — Tensor, sequence & context parallelism: hands-on

Everything runs on CPU: the TP files start 2 or 4 processes with the `gloo` backend, and the CP file is a
single-process simulation. No GPU is needed. Tested with PyTorch 2.13.

| File | What it shows |
|---|---|
| `tp_layers.py` | **The R3 coding drill.** Megatron's conjugate operators as `torch.autograd.Function`s: `CopyToTP` (f: identity forward, all-reduce backward), `ReduceFromTP` (g: all-reduce forward, identity backward), and their sequence-parallel forms `GatherFromSP` (all-gather / reduce-scatter) and `ScatterToSP` (reduce-scatter / all-gather). Built on them: `ColumnParallelLinear`, `RowParallelLinear`, `ParallelSwiGLU`, and `allreduce_replicated_grads` for the SP gradient trap. |
| `tp_demo.py` | Checks all of the above against plain `nn.Linear` (outputs, input grads, weight grads) at TP = 2 and 4, and counts collectives. |
| `dtensor_tp.py` | The same with DTensor: a TorchTitan-shaped plan (`SequenceParallel`, `PrepareModuleInput`, `ColwiseParallel`, `RowwiseParallel(output_layouts=Shard(1))`, a vocab-parallel embedding and output) plus `loss_parallel()`. `CommDebugMode` counts what DTensor emits. |
| `cp_sim.py` | Context parallelism in one process: contiguous vs zigzag sharding, ring attention with log-sum-exp merging, the window-aware halo for sliding-window layers, Ulysses all-to-all with KV-head replication, RoPE with global position ids, documents as position restarts / `cu_seqlens`. |
| `cost_model.py` | The lesson's back-of-envelope formulas (TP traffic and comm/compute ratio; CP bytes per layer for ring, all-gather, Ulysses and halo). The tests pin the numbers quoted in the lesson. |
| `test_t21_*.py` | 42 tests, about 10 s. |

## Run

```bash
cd /home/o-mahfoudhi/PycharmProjects/LowLevel
/home/o-mahfoudhi/anaconda3/envs/Experiment/bin/python -m pytest Training/T21_tp -q      # 42 passed, ~10 s
cd Training/T21_tp
/home/o-mahfoudhi/anaconda3/envs/Experiment/bin/python tp_demo.py       # 2 then 4 processes
/home/o-mahfoudhi/anaconda3/envs/Experiment/bin/python dtensor_tp.py    # 2 then 4 processes
/home/o-mahfoudhi/anaconda3/envs/Experiment/bin/python cp_sim.py
/home/o-mahfoudhi/anaconda3/envs/Experiment/bin/python cost_model.py
```

## Expected output (PyTorch 2.13, CPU)

`tp_demo.py` (errors abbreviated): every error is below 1e-6 except `sp_bias_partial`, which is the point.
```
world=4 max|err|: {'col_out': '2.4e-07', ..., 'sp_dw2': '2.4e-07', 'sp_bias_partial': '5.2e+00', 'sp_bias_synced': '4.8e-07'}
  TP MLP collectives  fwd {'all_reduce': 1, 'all_gather': 0, 'reduce_scatter': 0}  bwd {'all_reduce': 1, ...}
  SP MLP collectives  fwd {'all_reduce': 0, 'all_gather': 1, 'reduce_scatter': 1}  bwd {'all_reduce': 0, 'all_gather': 1, 'reduce_scatter': 1}
```

`dtensor_tp.py`:
```
world=2: |loss - ref| = 0.0e+00, max |grad - ref| = 1.5e-08
  w1 (Shard(dim=0),) local (16, 16), w2 (Shard(dim=1),), logits (Shard(dim=2),)
  forward comms {'reduce_scatter_tensor': 3, 'all_gather_into_tensor': 3}
  loss_parallel cross-entropy comms {'all_reduce': 3}
  backward comms {'reduce_scatter_tensor': 3, 'all_gather_into_tensor': 3}; RMSNorm weight grad (Partial(sum),)
  redistribute comms {'all_gather_into_tensor': 2}
```
Notes: the norm weight's gradient stays `Partial(sum)`. DTensor runs its TP all-reduce lazily, the first
time something reads it (optimizer, gradient clipping, `full_tensor()`). The `Shard(0) -> Shard(1)`
redistribute is an all-to-all on NCCL. The CPU gloo group logs "does not support alltoall yet, falling back
with allgather + chunk", which is why it shows up as a second all-gather here.

`cp_sim.py`:
```
ring contiguous max|err| 7.8e-16  work per rank [136, 392, 648, 904]  max/min 6.65
ring zigzag     max|err| 1.6e-15  work per rank [520, 520, 520, 520]  max/min 1.00
SWA halo        max|err| 4.4e-16  halo tokens per rank [0, 8, 8, 8] (vs 48 for a full ring)
Ulysses GQA     max|err| 2.8e-16  (2 KV heads replicated x2 for P = 4)
RoPE offsets    global ids max|err| 8.9e-16   per-rank arange max|err| 2.2e+00
cu_seqlens [0, 10, 40, 64]; dense mask at 262,144 tokens = 68.7 GB (bool) vs 16 bytes
```

`cost_model.py`:
```
Kolibri TP all-reduce message: 251.7 MB; per layer per GPU at TP4: 1.51 GB
Kolibri training FLOPs per token per layer (16k, causal): 5.260e+08
  TP2: ratio at 40% MFU over NVLink 5 = 0.08
  TP4: ratio at 40% MFU over NVLink 5 = 0.23
  TP8: ratio at 40% MFU over NVLink 5 = 0.55
Kolibri K/V projection intensity cap at TP1/2/4/8 (FLOP/B; B200 ridge 281): [427, 233, 122, 122]
Llama 3 405B TP8 on H100: NVLink 0.091, IB 0.817
Kolibri 262k, CP8, per rank per layer: halo 1.00 MiB, ring 470 MB, Ulysses 763-822 MB
  global-layer forward FLOPs per rank 1.056e+14; SWA 4.123e+11
  ring hides its transfer above 204 tokens/rank on NVLink, 3667 on IB
```

## On a real cluster

The same `tp_layers.py` runs on GPUs with NCCL: use `torch.cuda.set_device(local_rank)`,
`init_process_group("nccl")`, and tensors on `cuda`. Production code reduces in place (no `.clone()`), keeps
only the token shard of the SP input and re-gathers it in backward, and overlaps the collectives with the
GEMMs (async TP: `torch.ops.symm_mem.fused_all_gather_matmul` / `fused_matmul_reduce_scatter`, which need
NVLink peers). The Kolibri numbers in `cost_model.py` take the official shapes; every time and ratio it
prints is a derived estimate.
