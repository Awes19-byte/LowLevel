# T22 — Pipeline parallelism (Lesson 22)

Hands-on code for the pipeline-parallelism lesson: a schedule simulator (drill R12, question A14), a real 1F1B
pipeline over `torch.distributed` point-to-point (drill F18), and the zero-bubble backward split.
Everything runs on CPU. No GPU is needed.

| File | What it shows |
|---|---|
| `pp_sim.py` | Event-driven simulator for seven schedules: `gpipe`, `1f1b`, `interleaved` (v chunks per GPU), `bfs` (looped breadth-first), `zbh1` (zero bubble, backward split into I = input-grad and W = weight-grad), `zbv` (zero-bubble V) and `dualpipev`. Each GPU runs its op list in order, and an op starts when the GPU is free and its inputs exist. It prints an ASCII Gantt chart, the bubble (as a share of ideal compute and of total time) and the peak in-flight activations per GPU. The interleaved, ZB-V and DualPipeV orders are ports of `torch.distributed.pipelining` (torch 2.13), and a test checks them action by action. |
| `p2p_pipeline.py` | p gloo processes each own one stage of a small MLP and run the 1F1B loop with Megatron-style `send_forward_recv_backward` / `send_backward_recv_forward`. It has three exchange modes: `naive` (blocking send, then blocking recv: **deadlocks**, caught by a 3 s timeout), `evenodd` (Megatron's even/odd posting order: works) and `batched` (`dist.batch_isend_irecv`: works). Gradients are checked against a one-process reference. |
| `r12_minimal.py` | The 45-line answer to the R12 coding drill: build 1F1B's per-GPU op lists, run them event by event, return the bubble. A test checks it against `pp_sim.py`. |
| `bw_split.py` | One linear layer's backward split into B (dx = dy·W, needed now by the previous stage) and W (dW = dyᵀ·x, needed only by the optimizer), with `torch.autograd.grad`. |

## Run

```bash
cd /home/o-mahfoudhi/PycharmProjects/LowLevel
PY=/home/o-mahfoudhi/anaconda3/envs/Experiment/bin/python
$PY -m pytest Training/T22_pipeline -q            # 55 passed in 15-25 s (the gloo tests dominate)

cd Training/T22_pipeline
$PY pp_sim.py --sched 1f1b --p 4 --m 8           # ASCII schedule
$PY pp_sim.py --compare --p 8 --m 32 --v 4       # A14 numbers, every schedule
$PY pp_sim.py --compare --p 4 --m 16 --v 2 --a2a 1.0   # MoE all-to-all = forward compute
$PY p2p_pipeline.py --p 3 --m 6 --mode batched
$PY p2p_pipeline.py --p 2 --m 4 --mode naive     # hangs for 3 s, then reports the deadlock
$PY bw_split.py
$PY r12_minimal.py                               # 0.2188
```

## Expected output

`pp_sim.py --sched 1f1b --p 4 --m 8` (t_F = 1, t_B = 2; digits = forward of that micro-batch, B = backward, `.` = idle):

```
1F1B: p=4 m=8
GPU0 |00112233............0BBB441BBB552BBB663BBB774BBB..5BBB..6BBB..7BBB|
GPU1 |..001122........0BBB331BBB442BBB553BBB664BBB775BBB..6BBB..7BBB....|
GPU2 |....0011....0BBB221BBB332BBB443BBB554BBB665BBB776BBB..7BBB........|
GPU3 |......000BBB111BBB222BBB333BBB444BBB555BBB666BBB777BBB............|
  makespan 33.00  bubble/ideal 37.50%  bubble/total 27.27%  closed form 37.50%
  peak in-flight activations per GPU (stage-equivalents): [4.0, 3.0, 2.0, 1.0]
```

`pp_sim.py --compare --p 8 --m 32 --v 4` (the A14 case; peak = activations of one micro-batch through L/p layers):

```
schedule                   bubble/ideal  closed form  peak (GPU 0)  peak (max)  step vs compute
GPipe                            21.88%       21.88%         32.00       32.00           +21.9%
1F1B                             21.88%       21.88%          8.00        8.00           +21.9%
Interleaved 1F1B (v=4)            5.47%        5.47%          9.75        9.75            +5.5%
Looped BFS (v=4)                  5.47%        5.47%         32.00       32.00            +5.5%
ZB-H1                             7.29%        7.29%          8.00        8.00            +7.3%
ZB-V                              3.65%            -          8.00        8.00            +3.6%
DualPipeV                         7.29%            -          8.50        8.50            +7.3%
```

The ZB-V row is only the start-up skew, (p−1)·t_F/2. Every GPU is busy without a gap from its first op to its
last. With `--a2a 1.0` (an MoE all-to-all as long as the forward compute, DeepSeek's ≈ 1:1), only DualPipeV hides
the communication: +28% step time against +73% for ZB-V and +98% for 1F1B at p = 4, m = 16.

`p2p_pipeline.py --mode naive` prints `stuck, timed out after 3 s` on every rank. `batched` and `evenodd` print
`max |grad - reference|` between about 1e-9 and 6e-9 on every rank (fp32 summation order differs from the one-process reference).

## What the tests pin

- GPipe and 1F1B: bubble = (p−1)/m of ideal compute, (p−1)/(m+p−1) of total time, makespan (m+p−1)(t_F+t_B).
- Interleaved and looped BFS: (p−1)/(v·m). A14: 21.88% vs 5.47%, and 17.95% of wall-clock for 1F1B.
- Peak activations: GPipe m; 1F1B p−d on GPU d; interleaved p + (p−1)/v on GPU 0; ZB-H1 and ZB-V p; DualPipeV p + ½.
- ZB-H1 bubble = (p−1)(T_F + T_I − T_W) (the ZB paper writes T_B for the input-grad time); DualPipeV matches the
  DualPipe README formula (PP/2 − 1)(F&B + B − 3W).
- The schedule builders reproduce `torch.distributed.pipelining._schedule_visualizer.get_schedule_ops` exactly.
- A dependency-violating order is reported as a deadlock. The naive blocking P2P order really hangs.
