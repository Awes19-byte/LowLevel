# T20 — FSDP2 & ZeRO: hands-on

Two small programs that run on CPU processes with the `gloo` backend (no GPU needed), plus tests.

| File | What it shows |
|---|---|
| `minimal_fsdp.py` | The R4 coding drill: a ~150-line FSDP (ZeRO-3) built from hooks. One flat, padded buffer per unit (FSDP1's FlatParameter design); all-gather in a forward pre-hook; free after forward; re-gather in a pre-backward tensor hook into the same storage autograd saved; reduce-scatter in the backward of a custom `autograd.Function`; AdamW on the local shards only. Also `reshard_after_forward=False` (ZeRO-2-like), `no_sync`-style gradient accumulation, and `flat_shard_layout()`, which shows flat shards cutting matrices mid-row. |
| `fsdp2_cpu_example.py` | The real API, `torch.distributed.fsdp.fully_shard`: DTensor placements on a 1-D mesh (FSDP) and a 2-D mesh (HSDP), what `MixedPrecisionPolicy(param_dtype=bf16, reduce_dtype=fp32)` does to dtypes, and three gradient-accumulation recipes (`sync`, Kolibri's `set_requires_all_reduce` + `set_reshard_after_backward`, and `set_requires_gradient_sync`). |
| `test_t20_minimal_fsdp.py` | Minimal FSDP equals single-process training (world 2 and world 3, which needs padding). ZeRO-3 issues 2·blocks + 1 all-gathers per step against blocks + 1 for ZeRO-2, so traffic is about 1.5×. Peak unsharded memory is one unit for ZeRO-3 and every unit for ZeRO-2. `no_sync` halves the reduce-scatters at GA = 2 but holds unsharded gradients. |
| `test_t20_fsdp2.py` | `(Shard(dim=0),)` and `(Replicate(), Shard(dim=0))` placements, bf16 compute with fp32 shards and grads, and every GA recipe equal to the reference. |

## Run

```bash
cd /home/o-mahfoudhi/PycharmProjects/LowLevel
/home/o-mahfoudhi/anaconda3/envs/Experiment/bin/python -m pytest Training/T20_fsdp -q      # 15 passed, ~10 s
cd Training/T20_fsdp
/home/o-mahfoudhi/anaconda3/envs/Experiment/bin/python minimal_fsdp.py                      # demo, 2 processes
/home/o-mahfoudhi/anaconda3/envs/Experiment/bin/python fsdp2_cpu_example.py                 # demo, 4 processes
```

## Expected output (torch 2.13, CPU)

`minimal_fsdp.py`:
```
FSDP1-style flat layout of one Block over 3 ranks (matrices are cut mid-row):
  rank 0: norm.weight[0:12], norm.bias[0:12], up.weight[0:155]
  rank 1: up.weight[155:240], up.bias[0:20], down.weight[0:74]
  rank 2: down.weight[74:240], down.bias[0:12]

[zero3] losses ['1.41440', '1.32386', '1.20544', '1.00833']
        reference ['1.41440', '1.32386', '1.20544', '1.00833']   max |param diff| = 3.17e-08
        per step: 7 all-gathers (3282 elems), 4 reduce-scatters (1674 elems); peak unsharded = 2144 B
[zero2] ... per step: 4 all-gathers (1674 elems), 4 reduce-scatters (1674 elems); peak unsharded = 6696 B

Unsharded bytes alive during step 1 (zero3, rank 0):
  all-gather (forward)     block0  ->   2144 B
  free after forward       block0  ->      0 B
  ...
  re-gather (backward)     block0  ->   2144 B
  free after backward      block0  ->      0 B
```

`fsdp2_cpu_example.py`:
```
dtypes under MixedPrecisionPolicy(bf16, fp32): {'unsharded': torch.bfloat16, 'inp': torch.bfloat16,
  'out': torch.bfloat16, 'sharded': torch.float32, 'grad': torch.float32, 'placements': '(Shard(dim=0),)',
  'local': (5, 12), 'full': (20, 12)}
HSDP placements of a weight: (Replicate(), Shard(dim=0))
fsdp          max |param - reference| after 3 steps x 2 micro-steps = 1.08e-07
hsdp_sync     ... 1.01e-07
hsdp_kolibri  ... 1.15e-07
hsdp_nosync   ... 1.27e-07
```

## How the minimal version maps to FSDP2

| minimal_fsdp.py | FSDP2 (`torch/distributed/fsdp/_fully_shard/`) |
|---|---|
| `FlatShardUnit(module)` | `fully_shard(module)`: one communication group per call, applied bottom-up |
| one padded flat buffer, rank keeps a contiguous chunk | each parameter is a DTensor `Shard(0)`; copy-in to a flat buffer just for the collective, copy-out after |
| `_pre_forward`: `_AllGather.apply` | forward pre-hook → `unshard()` on the all-gather stream (async; implicit prefetch of the next unit) |
| `_post_forward`: `resize_(0)` | forward hook → `reshard()` (frees with `untyped_storage().resize_(0)`) |
| `_pre_backward` tensor hook on the output | `t.register_hook(self._pre_backward)` on outputs, which re-gathers and prefetches the next unit in reverse order |
| `_AllGather.backward` → reduce-scatter | `RegisterPostBackwardFunction` on the inputs → `post_backward()`: copy grads into a `reduce_dtype` buffer and reduce-scatter on the reduce-scatter stream |
| `reshard_after_forward=False` | same flag (ZeRO-2-like); an `int` reshards to a smaller group (hpZ-like) |
| `sync_grads = False` | `set_requires_gradient_sync(False)` (FSDP1 `no_sync`) |

What the minimal version leaves out: asynchronous streams and prefetch, bf16 casting (`MixedPrecisionPolicy`),
HSDP's replica all-reduce, meta-device initialisation, and state-dict handling.
