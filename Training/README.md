# Training track — hands-on code

Runnable reference implementations and tests for the coding drills of the Training track
(open `llm-inference-course.html`, switch to **Training**). Each folder has a README with what it shows and the
expected output.

Run everything with the `Experiment` environment (PyTorch 2.13 + CUDA 13, Triton 3.7):

```bash
cd /home/o-mahfoudhi/PycharmProjects/LowLevel
/home/o-mahfoudhi/anaconda3/envs/Experiment/bin/python -m pytest Training -q
```

GPU tests run on the local RTX 4080 Laptop (sm_89) and are skipped without a GPU. Distributed examples use
`torch.multiprocessing` with the `gloo` backend on CPU, so they run on one machine. Code that needs Hopper/Blackwell
features (TMA, wgmma, tcgen05, TMEM, MXFP8 tensor cores) is shown in the lessons as a sketch only.

| folder | lesson | what it is | tests |
|---|---|---|---|
| [T01_accounting](T01_accounting/) | 01 · The training step, accounted | Two small programs that back every number in Lesson 01 of the Training track. | test_t01_accounting.py |
| [T05_cuda](T05_cuda/) | 05 · The CUDA programming model | Thirteen small CUDA C++ programs. Each one checks its own results and prints machine-readable lines: | test_t05_cuda.py |
| [T06_occupancy](T06_occupancy/) | 06 · Occupancy & latency hiding | Companion code for Lesson 06 of the Training track. Everything runs on the local RTX 4080 Laptop GPU | test_t06_bandwidth.py, test_t06_launch.py, test_t06_occupancy.py, test_t06_sass.py |
| [T07_gemm](T07_gemm/) | 07 · Tensor cores & fast GEMMs | Companion code for Lesson 07 of the Training track. Everything runs on the local RTX 4080 Laptop GPU | test_t07_cublas.py, test_t07_grouped.py, test_t07_model.py, test_t07_triton.py |
| [T08_attention](T08_attention/) | 08 · FlashAttention end to end | Small, tested modules for Lesson 08 of the Training track. | test_t08_blockwise.py, test_t08_gqa.py, test_t08_snippets.py |
| [T09_fusion](T09_fusion/) | 09 · Fusion, kernel by kernel | Small, tested code for Lesson 09 of the Training track (interview questions R9, C10, C9, M6). | test_t09_flce.py, test_t09_ledger.py |
| [T10_kernels](T10_kernels/) | 10 · Writing custom kernels | Four Triton kernels that a pre-training stack really uses, each wired into PyTorch correctly, validated the | test_t10_bench.py, test_t10_mxfp8.py, test_t10_rmsnorm.py, test_t10_softmax_swiglu.py |
| [T11_ncu](T11_ncu/) | 11 · Nsight Compute & speed of light | A profiling target with NVTX ranges and speed-of-light floors, an FP32 SGEMM ladder (naive → vectorised) against cuBLAS, and an ncu command cookbook. | test_t11_ncu.py |
| [T12_internals](T12_internals/) | 12 · PyTorch runtime internals | Small demos for Lesson 12. Each one prints what it measures and has a pytest that checks invariants, | test_t12_alloc.py, test_t12_gc.py, test_t12_hooks.py, test_t12_meta.py, test_t12_streams.py, test_t12_sync.py |
| [T13_compile](T13_compile/) | 13 · torch.compile & CUDA Graphs | Small, runnable versions of what Lesson 13 teaches. One local GPU (RTX 4080 Laptop, PyTorch 2.13, CUDA 13, | test_t13_cudagraph.py, test_t13_custom_op.py, test_t13_graph_breaks.py, test_t13_partition.py, test_t13_regional.py |
| [T14_formats](T14_formats/) | 14 · Number formats | Small, exact emulations of every training number format, plus the experiments the lesson quotes. | test_t14_formats.py |
| [T15_mxfp8](T15_mxfp8/) | 15 · FP8, MXFP8 & NVFP4 recipes | A small "golden model" of the low-precision training formats, written in plain PyTorch so it | test_t15_mxfp8.py |
| [T16_collectives](T16_collectives/) | 16 · Collectives & their cost | Companion code for Training lesson 16, "Collectives and their cost". It covers interview questions F17, R5, F2, F4 and F14. | test_t16_collectives.py |
| [T18_ipc](T18_ipc/) | 18 · NVSHMEM, IPC & symmetric memory | Companion code for Training lesson 18, "NVSHMEM, IPC & symmetric memory" (interview questions B22, F9, F10, F15, H7). | test_t18_ipc.py |
| [T19_ddp](T19_ddp/) | 19 · Data parallelism & DDP | `mini_ddp.py` rebuilds the core of `torch.nn.parallel.DistributedDataParallel` in about 200 lines of Python: | test_t19_ddp.py |
| [T20_fsdp](T20_fsdp/) | 20 · FSDP2 & ZeRO | Two small programs that run on CPU processes with the `gloo` backend (no GPU needed), plus tests. | test_t20_fsdp2.py, test_t20_minimal_fsdp.py |
| [T21_tp](T21_tp/) | 21 · Tensor, sequence & context parallelism | Everything runs on CPU: the TP files start 2 or 4 processes with the `gloo` backend, and the CP file is a | test_t21_cp_sim.py, test_t21_dtensor.py, test_t21_tp_layers.py |
| [T22_pipeline](T22_pipeline/) | 22 · Pipeline parallelism | Hands-on code for the pipeline-parallelism lesson: a schedule simulator (drill R12, question A14), a real 1F1B | test_t22_p2p.py, test_t22_pp_sim.py |
| [T23_moe](T23_moe/) | 23 · Mixture-of-Experts systems | Small, tested reference implementations of the pieces an MoE training stack is made of. | test_t23_ep_dispatch.py, test_t23_eqb.py, test_t23_moe_layer.py, test_t23_router_capacity.py |
| [T25_optim](T25_optim/) | 25 · Optimizers at scale | Companion code for Lesson 25 of the Training track ("Optimizers at scale: AdamW, Muon and the training loop"). | test_t25_bench.py, test_t25_dist_muon.py, test_t25_grad_norm.py, test_t25_loss_norm.py, test_t25_muon.py |
| [T26_activation](T26_activation/) | 26 · Activation memory & recompute | Backs Lesson 26 of the Training track: activation-checkpointing policies, offload, memory snapshots and OOM forensics. | test_t26_activation.py |
| [T27_packing](T27_packing/) | 27 · Long context & data pipeline | Small, tested modules for Lesson 27 of the Training track. | test_t27_packing.py, test_t27_sampler.py, test_t27_tokenizer.py |
| [T28_guardrails](T28_guardrails/) | 28 · Correctness guardrails | Tests that prove a performance change did not change the math, and tests of performance itself. | test_t28_bugs.py, test_t28_equivalence.py, test_t28_perf.py |
| [T29_profiling](T29_profiling/) | 29 · Profiling distributed training | Small, runnable versions of the tools Lesson 29 talks about. Everything runs on one local GPU | test_t29_analyze.py, test_t29_gpu.py |
| [T30_ckpt](T30_ckpt/) | 30 · Reliability & checkpointing | Everything runs on CPU with the `gloo` backend (2–4 processes), so it works on a laptop. Two tests also use | test_t30_async.py, test_t30_goodput.py, test_t30_metrics.py, test_t30_reshard.py, test_t30_resume.py, test_t30_sdc.py |
