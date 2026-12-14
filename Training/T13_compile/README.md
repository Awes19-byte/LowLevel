# T13 - torch.compile and CUDA graphs (hands-on)

Small, runnable versions of what Lesson 13 teaches. One local GPU (RTX 4080 Laptop, PyTorch 2.13, CUDA 13,
Triton 3.7.1); the Dynamo, partitioner and custom-op parts also run on CPU.

| File | What it shows |
|---|---|
| `t13_graph_breaks.py` | A `.item()` + Python `if` that breaks the graph (2 graphs, 1 break) and the `torch.where` fix (1 graph). Recompile triggers counted with a counting backend: LR as a Python float (2 compiles), as a 0-d tensor (1), an int module attribute that changes 4 times (4), 4 sequence lengths (2 with automatic dynamic, 1 with `mark_dynamic`), and `set_stance("fail_on_recompile")`. Prints the real `TORCH_LOGS=graph_breaks,recompiles` output. |
| `t13_partition.py` | AOTAutograd on a SwiGLU MLP with the two partitioners. Eager-like `default_partition` saves g, u, silu(g) and h; the min-cut partitioner (what `torch.compile` uses for training) saves g, u and h and **recomputes silu(g) inside the backward**. |
| `t13_regional.py` | A small Llama-style model (8 blocks). Whole-model compile traces one graph with every block; regional `block.compile(fullgraph=True)` traces one block and reuses it. Shows the `requires_grad` guard that costs one extra graph when block 0's input has no grad. Times cold compiles (caches off). |
| `t13_cudagraph.py` | Forward + backward + `AdamW(capturable=True)` captured as one CUDA graph: bitwise-equal to eager. Three failures on purpose: capturing before the optimizer state exists (every replay re-zeroes Adam's state), `param.grad = None` after capture (the optimizer silently skips), and `.item()` inside capture (`cudaErrorStreamCaptureInvalidated`). Times eager vs replay. |
| `t13_custom_op.py` | A data-dependent "gather the rows routed to one expert" op. As untraceable code it is a graph break (and `fullgraph=True` refuses it); as `torch.library.custom_op` + `register_fake` (with `new_dynamic_size`) + `register_autograd` it is one node in one graph, passes `opcheck`, and matches eager values and gradients. |

## Run
```bash
cd /home/o-mahfoudhi/PycharmProjects/LowLevel
PY=/home/o-mahfoudhi/anaconda3/envs/Experiment/bin/python
$PY -m pytest Training/T13_compile -q          # 18 tests, ~35 s (GPU tests skip without CUDA)
cd Training/T13_compile
TORCH_LOGS=graph_breaks,recompiles $PY t13_graph_breaks.py
$PY t13_partition.py ; $PY t13_custom_op.py
$PY t13_regional.py                             # ~45 s: cold Inductor compiles at 4, 8, 16 blocks
$PY t13_cudagraph.py
# full per-rank compile report (needs `pip install tlparse`):
TORCH_TRACE=/tmp/t13_trace $PY t13_regional.py && tlparse /tmp/t13_trace --latest
```

## Expected output (RTX 4080 Laptop, 2026-11-10, shared host at load average 18-35)
Timings on this host are noisy because other jobs share the CPU; the tests check only invariants
(regional compile is faster than whole-model compile, graph replay is faster than eager).
- `t13_graph_breaks.py`: `clip_bad (2, 1)`, `clip_good (1, 0)`; compiles 2 / 1 / 4 / 2 / 1; the recompile log reads
  `triggered by the following guard failure(s): - 0/0: lr == 0.1` and `- 0/0: self.k == 1`.
- `t13_partition.py`: default saves `['mm', 'mm_1', 'silu', 'mul']` (32,768 elements); min-cut saves
  `['mm', 'mm_1', 't']` (24,576; `t` is h transposed) and the backward graph contains `aten.silu.default`.
- `t13_regional.py`: whole model `(1 graph, 171 ops)`, regional `(1, 21)`, regional with a no-grad block-0 input `(2, 42)`.
  Cold compile (first forward+backward): 4 blocks 5.3 s vs 1.5 s; 8 blocks 8.3 s vs 1.3 s; 16 blocks 15.2 s vs 1.3 s.
- `t13_cudagraph.py`: bitwise-equal parameters after 20 steps; no-warm-up capture differs by 0.025 and Adam's `step`
  stays at 1; grads vanish `(True, True)`; `.item()` in capture fails; 349 kernels per eager step;
  eager vs replay 2.80 vs 0.38 ms (4 layers), 10.8 vs 1.07 ms (16 layers), 29.2 vs 3.3 ms (64 layers).
- `t13_custom_op.py`: untraceable `(2, 1)`, fullgraph refused; custom op `(2, 1)` with the flag off ("Dynamic shape
  operator"), `(1, 0)` with `capture_dynamic_output_shape_ops`, fullgraph OK; opcheck passes.
