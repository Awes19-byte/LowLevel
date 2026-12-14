# Source index

Everything gathered while building the course, grouped by lesson. Papers first, then
engineering write-ups, then docs. Dates matter in this field — anything about serving
systems older than ~18 months describes a different landscape.

---

## Lesson 1 — The accounting spine

- **Efficiently Scaling Transformer Inference** — Pope et al. https://arxiv.org/abs/2211.05102
  The paper that established the analytical framing. Read this one properly.
- **LLM Inference Unveiled: Survey and Roofline Model Insights** — https://arxiv.org/html/2402.16363v5
  Layer-by-layer arithmetic intensity accounting with worked rooflines.
- **GQA: Training Generalized Multi-Query Transformer Models** — https://arxiv.org/abs/2305.13245
- **How to Scale Your Model** (Google DeepMind, free book) — https://jax-ml.github.io/scaling-book/
- **Transformer Inference Arithmetic** — https://kipp.ly/transformer-inference-arithmetic/
  Short, concrete, does the arithmetic in front of you.

## Lesson 2 — Roofline & the memory wall

- **Roofline: an insightful visual performance model** — Williams, Waterman, Patterson (2009)
  https://dl.acm.org/doi/10.1145/1498765.1498785
- **AI's Memory Wall Problem** (2026) — https://www.spheron.network/blog/ai-memory-wall-inference-latency-guide-2026/
  Current ridge-point figures per data-centre GPU, and why H200 exists as a product.
- **QuantSpec** — https://arxiv.org/pdf/2502.10424
  Extends the ridge point to a two-dimensional "ridge plane" across batch and context.
- **KernelSight-LM: A Kernel-Level LLM Inference Simulator** — https://arxiv.org/pdf/2606.28565
  Clean formal statement of AI, ceilings, and the ridge point.
- **NVIDIA GPU Performance Background** — https://docs.nvidia.com/deeplearning/performance/dl-performance-gpu-background/index.html

## Lesson 3 — Where the microseconds go

- **JAX profiling guide** — https://docs.jax.dev/en/latest/profiling.html
- **JAX buffer donation** — https://docs.jax.dev/en/latest/buffer_donation.html
- **Aliasing in XLA** — https://openxla.org/xla/aliasing
  What `input_output_alias` means, and what "copy protection" does when donation fails.
- **Memory-Bound but Not Bandwidth-Limited** — https://arxiv.org/pdf/2605.30571
  Isolates per-kernel launch overhead with a CUDA Graphs A/B. Exactly this lesson's thesis.
- **Accelerating Generative AI with PyTorch II** — https://pytorch.org/blog/accelerating-generative-ai-2/

## Lesson 4 — Reading HLO

- **XLA:GPU Architecture Overview** — https://openxla.org/xla/gpu_architecture
  States the "one fusion = one GPU kernel" rule and walks a real optimized module.
- **Dumping HLO computations** — https://openxla.org/xla/hlo_dumps
  Every flag, including per-pass dumps so you can watch optimization happen.
- **HLO operation semantics** — https://openxla.org/xla/operation_semantics
- **JAX ahead-of-time lowering and compilation** — https://docs.jax.dev/en/latest/aot.html
  The `lower`/`compile` API plus `cost_analysis` and `memory_analysis`.
- **Operator Fusion in XLA: Analysis and Evaluation** — https://arxiv.org/pdf/2301.13062

## Lesson 5 — Pallas kernels

- **Pallas documentation** — https://docs.jax.dev/en/latest/pallas/index.html
- **Pallas GPU reference** — https://docs.jax.dev/en/latest/pallas/gpu/reference.html
- **Reference flash attention kernel** —
  https://github.com/jax-ml/jax/blob/main/jax/experimental/pallas/ops/tpu/flash_attention.py
- **Reference paged attention kernel** —
  https://github.com/jax-ml/jax/blob/main/jax/experimental/pallas/ops/tpu/paged_attention/paged_attention_kernel.py
- **FlashAttention** https://arxiv.org/abs/2205.14135 · **FlashAttention-2** https://arxiv.org/abs/2307.08691
  Note their gains are largest where attention *compute* is the bottleneck — prefill and
  training, not batch-1 decode.
- **Ragged Paged Attention** — https://arxiv.org/pdf/2604.15464
  Current-generation kernel handling variable lengths and paging together.
- **Why Pallas** (3-part series) — https://neuropurrfectai.substack.com/p/part-1-why-pallas-googles-tpu-needs

## Lesson 6 — Paging & continuous batching

- **Efficient Memory Management for LLM Serving with PagedAttention** — Kwon et al.
  https://arxiv.org/abs/2309.06180 — the vLLM paper; the fragmentation numbers everyone quotes.
- **Orca: Iteration-Level Scheduling** — https://www.usenix.org/conference/osdi22/presentation/yu
  Where continuous batching came from.
- **Sarathi-Serve: Taming the Throughput-Latency Tradeoff** — https://arxiv.org/pdf/2403.02310
  Chunked prefill and stall-free scheduling, with the tail-latency analysis.
- **Inside vLLM: Anatomy of a High-Throughput Inference System** — https://vllm.ai/blog/2025-09-05-anatomy-of-vllm
  The single best read on how a production engine is actually assembled.
- **DistServe: Disaggregating Prefill and Decoding** — https://arxiv.org/abs/2401.09670
- **SLOs-Serve** — https://arxiv.org/pdf/2504.08784 — multi-SLO scheduling as an optimization problem.
- **Medha** — https://arxiv.org/pdf/2409.17264 — adaptive chunk sizing; why one chunk size is wrong.

## Lesson 7 — Speculative decoding

- **Fast Inference from Transformers via Speculative Decoding** — Leviathan et al.
  https://arxiv.org/abs/2211.17192 — the expectation formula comes from here.
- **Accelerating LLM Decoding with Speculative Sampling** — Chen et al. https://arxiv.org/abs/2302.01318
  The rejection-sampling proof that output distribution is preserved.
- **Optimizing Speculative Decoding Using Goodput** — https://arxiv.org/html/2406.14066v2/
  The request-rate analysis: fixed gamma is wrong, and when to switch speculation off entirely.
- **MagicDec** — https://infini-ai-lab.github.io/MagicDec-part2/
  Long context keeps verification near-free even at large batch. The counterintuitive result.
- **SPIRe** — https://arxiv.org/pdf/2504.06419
  Small drafts win at small batch; larger drafts become affordable at large batch + long context.
- **BASS: Batched Attention-optimized Speculative Sampling** — https://arxiv.org/pdf/2404.15778
  Why naive batched speculation collapses, and what to do instead.
- **Medusa** https://arxiv.org/abs/2401.10774 · **EAGLE** https://arxiv.org/abs/2401.15077
  Draft-free variants that avoid the second model.

## Lesson 8 — MoE & sharding

- **Lynx: Dynamic Batch-Aware Expert Selection** — https://arxiv.org/pdf/2411.08982
  Clearest statement of the batch/sparsity tension. Contains the Qwen2-57B measurement: a batch
  of 8 diverse requests saturates a 64-expert pool.
- **DeepSpeed-MoE** — https://proceedings.mlr.press/v162/rajbhandari22a/rajbhandari22a.pdf
  Hierarchical all-to-all; the best-case/worst-case framing of MoE's "interesting paradox".
- **Wide Expert Parallelism on NVL72** — NVIDIA
  https://developer.nvidia.com/blog/scaling-large-moe-models-with-wide-expert-parallelism-on-nvl72-rack-scale-systems/
  Has genuinely good animations of expert distribution across a rack.
- **Towards MoE Deployment** — https://arxiv.org/pdf/2303.06182 — expert parallelism mechanics.
- **Megatron-LM** https://arxiv.org/abs/1909.08053 · **GPipe** https://arxiv.org/abs/1811.06965
- **JAX distributed arrays & automatic parallelization** —
  https://docs.jax.dev/en/latest/notebooks/Distributed_arrays_and_automatic_parallelization.html
- **AWS Neuron MoE deep dive** —
  https://awsdocs-neuron.readthedocs-hosted.com/en/latest/libraries/nxd-inference/developer_guides/moe-arch-deep-dive.html
  Practical: when selective expert loading loses to just loading all of them.

## Lesson 9 — Dollars per million tokens

- **The State of FP8 KV-Cache and Attention Quantization in vLLM** (Apr 2026) —
  https://vllm.ai/blog/2026-04-22-fp8-kvcache
  Per-token KV cost down to ~54% of bf16 in the best cases; long-context accuracy caveats.
- **SpectrumKV** — https://arxiv.org/abs/2606.08635
  Per-token mixed-precision KV. Notable finding: int4 KV tolerance is strongly model-dependent.
- **Inference Optimization: Throughput and Cost** — https://www.tmls.nyc/research/inference-optimization
  The cost-per-token framing written for people who sign the hardware invoices.
- **vLLM benchmark suite** — https://github.com/vllm-project/vllm/tree/main/benchmarks
  How the field actually measures this, and what it reports alongside the headline number.

---

## Things to be careful with

**Blog benchmarks without a stated batch size, context length, and SLO.** Roughly half the
speedup numbers in circulation are unreproducible for this reason. When you find one, work
out which regime it must have been measured in before believing it.

**Anything about serving systems written before 2024.** Continuous batching, paged KV, and
chunked prefill all became defaults in that window. Pre-2024 write-ups describe a stack that
no longer exists.

**Speculative decoding speedups.** Almost always measured at batch 1 with a same-family draft
on short prompts. Ask what the acceptance distribution looked like and what happens at the
batch you actually run.

**Flash-attention decode benchmarks.** Check whether the baseline expanded GQA heads. Lesson 4
shows that single line is worth ~3× on its own, before any kernel work.

---

# Training track — source index

Collected from the "Further reading" lists of the training lessons (Inference & Training course,
Training track). Primary sources first within each lesson. Dates matter: the 2025–2026 entries describe
Blackwell-era practice.

## Lesson 01 — The training step, accounted

- **PaLM: Scaling Language Modeling with Pathways** (2022) — https://arxiv.org/abs/2204.02311
  Section 4.1 and Appendix B define MFU and HFU and work through the 6N + 12LHQT count.
- **Scaling Laws for Neural Language Models** (Kaplan et al., 2020) — https://arxiv.org/abs/2001.08361
  Where "C ≈ 6N per training token" comes from, with the forward/backward split.
- **Reducing Activation Recomputation in Large Transformer Models** (Korthikanti et al., 2022) — https://arxiv.org/abs/2205.05198
  The per-iteration FLOP formula, selective recomputation, and MFU next to HFU for the same runs.
- **Megatron-LM training.py (num_floating_point_operations)** — https://github.com/NVIDIA/Megatron-LM/blob/main/megatron/training/training.py
  The most complete production FLOP formula: GQA, SwiGLU, MoE, MLA, causal halving and packed sequences.
- **Kolibri-1 model card** (Aleph Alpha, 2026) — https://huggingface.co/Aleph-Alpha/Kolibri-1
  The official batch, step, GPU-hour, FLOP and energy figures this lesson re-derives.
- **The Llama 3 Herd of Models** (2024) — https://arxiv.org/abs/2407.21783
  The best public account of a 16K-GPU run: MFU per configuration (Table 4) and the interruption log.
- **Insights into DeepSeek-V3** (ISCA 2025) — https://arxiv.org/abs/2505.09343
  FLOPs per token for several models, and one run's MFU under causal and non-causal counting.
- **Training Compute-Optimal Large Language Models** (Chinchilla, 2022) — https://arxiv.org/abs/2203.15556
  The 20-tokens-per-parameter result and the three ways it was estimated.
- **How to Scale Your Model: Transformer math** (Google DeepMind) — https://jax-ml.github.io/scaling-book/transformers/
  Per-layer FLOP tables and the cost of rematerialization, worked end to end.
- **Machine Learning Engineering: accelerators** (Stas Bekman) — https://github.com/stas00/ml-engineering/blob/master/compute/accelerator/README.md
  Measured burst (MAMF) and sustained (MSMF) matmul ceilings for H100, B200 and others: the realistic denominator.

## Lesson 02 — Where the memory goes

- **Reducing Activation Recomputation in Large Transformer Models** (Korthikanti et al., 2022) — https://arxiv.org/abs/2205.05198
  The source of sbh(34 + 5as/h), sequence parallelism and selective recompute, with every term derived.
- **ZeRO: Memory Optimizations Toward Training Trillion Parameter Models** — https://arxiv.org/abs/1910.02054
  The 16-bytes-per-parameter accounting, "residual states", and the first numbers on fragmentation.
- **Mixed Precision Training** (Micikevicius et al., 2017) — https://arxiv.org/abs/1710.03740
  Why the fp32 master copy exists, and what happens to small updates without it.
- **FlashAttention** (Dao et al., 2022) — https://arxiv.org/abs/2205.14135
  How attention runs in O(N) extra memory by recomputing scores on-chip; the end of the s² activation term.
- **Cut Your Losses in Large-Vocabulary Language Models** (Cut Cross-Entropy, Apple, 2024) — https://arxiv.org/abs/2411.09009
  Computing the loss without ever materializing the logits.
- **Megatron-LM: distributed optimizer** — https://github.com/NVIDIA/Megatron-LM/blob/main/docs/user-guide/features/dist_optimizer.md
  The 18- and 20-byte variants with fp32 main gradients, and how they shard.
- **Understanding GPU Memory 1: Visualizing All Allocations over Time** (PyTorch blog) — https://pytorch.org/blog/understanding-gpu-memory-1/
  How to record and read a memory snapshot of a real training step.
- **A guide to PyTorch's CUDA Caching Allocator** (Zach DeVito) — https://zdevito.github.io/2022/08/04/cuda-caching-allocator.html
  Segments, blocks, streams and why fragmentation happens, from the allocator's author.
- **The Ultra-Scale Playbook** (Hugging Face) — https://huggingface.co/spaces/nanotron/ultrascale-playbook
  Memory tables for 1B–405B models and a clear walk through recompute, sharding and their trade-offs.

## Lesson 03 — The GPU from the inside

- **NVIDIA Blackwell Tuning Guide** — https://docs.nvidia.com/cuda/blackwell-tuning-guide/index.html
  The official CC 10.0 limits: shared-memory carve-outs, cluster sizes, the 126 MB L2.
- **PTX ISA, tcgen05 and Tensor Memory sections** — https://docs.nvidia.com/cuda/parallel-thread-execution/index.html
  The primary source for TMEM geometry, lane quarters, single-thread MMA issue and commit semantics.
- **CUDA Programming Guide: compute capabilities** — https://docs.nvidia.com/cuda/cuda-programming-guide/05-appendices/compute-capabilities.html
  Per-architecture tables for warps, blocks, registers and shared memory, A100 to Rubin.
- **Inside NVIDIA Blackwell Ultra** — https://developer.nvidia.com/blog/inside-nvidia-blackwell-ultra-the-chip-powering-the-ai-factory-era/
  NVIDIA’s SM-level description of the Blackwell family: TMEM, NVFP4, the doubled exponential unit.
- **FlashAttention-4 (Zadouri et al., 2026)** — https://arxiv.org/abs/2603.05451
  The asymmetric-scaling argument with cycle counts per tile; the clearest case study of designing for B200.
- **tcgen05 for dummies (gau-nernst)** — https://gau-nernst.github.io/tcgen05/
  A B200 GEMM built step by step, with the TFLOP/s each feature adds: swizzle, pipelining, warp roles, CTA pairs, persistence.
- **Colfax: GEMM kernels using Tensor Memory** — https://research.colfax-intl.com/cutlass-tutorial-writing-gemm-kernels-using-tensor-memory-for-nvidia-blackwell-gpus/
  How CUTLASS allocates TMEM, issues tcgen05 and drains the accumulator.
- **How to Scale Your Model: GPUs** — https://jax-ml.github.io/scaling-book/gpus/
  The best single explainer of GPU internals and rooflines for LLM work.
- **Stas Bekman: accelerator benchmarks** — https://github.com/stas00/ml-engineering/blob/master/compute/accelerator/README.md
  Measured burst and sustained matmul TFLOP/s for every current GPU, and how to read spec sheets.

## Lesson 04 — Back-of-the-envelope modelling

- **How to Scale Your Model** (Google DeepMind) — https://jax-ml.github.io/scaling-book/
  The rooflines for every parallelism, worked end to end: the source of the tokens-per-GPU overlap thresholds.
- **An Empirical Model of Large-Batch Training** (McCandlish et al., 2018) — https://arxiv.org/abs/1812.06162
  The gradient noise scale and the steps-vs-examples trade-off behind the critical batch size.
- **How Does Critical Batch Size Scale in Pre-training?** (Zhang et al., ICLR 2025) — https://arxiv.org/abs/2410.21676
  Evidence that the critical batch grows with data, not model size.
- **The Llama 3 Herd of Models** (Meta, 2024) — https://arxiv.org/abs/2407.21783
  §3.3: the 4D layout, MFU at 8k vs 16k GPUs, 466 interruptions, diurnal throughput variation.
- **MegaScale** (ByteDance, 2024) — https://arxiv.org/abs/2402.15627
  Overlap tricks worth 1.5–2.5 MFU points each, straggler detection, and >90% effective training time at 12k GPUs.
- **Revisiting Reliability in Large-Scale ML Research Clusters** (Meta, 2024) — https://arxiv.org/abs/2410.21680
  Measured failure rates, the ETTR formula and the projected MTBF at 16k and 131k GPUs.
- **Maximizing training throughput using PyTorch FSDP** (IBM / PyTorch) — https://pytorch.org/blog/maximizing-training/
  Real FSDP traces and why about 90% overlap is the practical ceiling.
- **Machine Learning Engineering: accelerators** (Stas Bekman) — https://github.com/stas00/ml-engineering/blob/master/compute/accelerator/README.md
  Measured burst (MAMF) and sustained (MSMF) matmul ceilings: the x in your model.
- **Kolibri-1 model card** (Aleph Alpha, 2026) — https://huggingface.co/Aleph-Alpha/Kolibri-1
  Links the technical report with the mesh, the batch choice, throughput and the failure ledger used throughout.

## Lesson 05 — The CUDA programming model

- **CUDA Programming Guide: writing CUDA kernels** — https://docs.nvidia.com/cuda/cuda-programming-guide/02-basics/writing-cuda-kernels.html
  The official coalescing, bank-conflict, transpose and occupancy walkthrough (v13).
- **CUDA C++ Best Practices Guide** — https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/index.html
  Coalescing experiments, misalignment, shared memory, pinned memory and timing rules.
- **Using CUDA Warp-Level Primitives** — https://developer.nvidia.com/blog/using-cuda-warp-level-primitives/
  Why warp-synchronous code broke on Volta, and how to use masks correctly.
- **Harris, Optimizing Parallel Reduction in CUDA** — https://developer.download.nvidia.com/assets/cuda/files/reduction.pdf
  The seven-kernel classic; rerun kernels 1 and 3 from the hands-on to see what still matters.
- **Cooperative Groups: flexible CUDA thread programming** — https://developer.nvidia.com/blog/cooperative-groups/
  Thread groups, tiled partitions and grid synchronisation.
- **CUDA Pro Tip: vectorized memory access** — https://developer.nvidia.com/blog/cuda-pro-tip-increase-performance-with-vectorized-memory-access/
  128-bit loads, their alignment rules and the tail loop.
- **PTX ISA** — https://docs.nvidia.com/cuda/parallel-thread-execution/index.html
  The ground truth for bar.sync/bar.arrive, mbarrier transaction counts, fences and TMA swizzle modes.
- **gau-nernst: a tcgen05 GEMM for B200, step by step** — https://gau-nernst.github.io/tcgen05/
  Measured value of each Blackwell feature, from 128-byte swizzle (2.7×) to mbarrier pipelines.
- **Simplifying GPU development with HMM** — https://developer.nvidia.com/blog/simplifying-gpu-application-development-with-heterogeneous-memory-management/
  How unified memory extends to malloc memory on x86, its requirements and limits, and the Grace ATS alternative.
- **Megatron-LM determinism glossary** — https://github.com/NVIDIA/Megatron-LM/blob/main/docs/developer/determinism/glossary.md
  Where training non-determinism comes from, and what "deterministic" can mean.

## Lesson 06 — Occupancy & latency hiding

- **Better Performance at Lower Occupancy** (Volkov, GTC 2010) — https://www.nvidia.com/content/GTC-2010/pdfs/2238_GTC2010.pdf
  The original argument for ILP over TLP, with Little's law and the copy and SGEMM experiments this lesson reproduces.
- **CUDA Programming Guide: compute capabilities** — https://docs.nvidia.com/cuda/cuda-programming-guide/05-appendices/compute-capabilities.html
  The authoritative per-architecture limits (warps, blocks, registers, shared memory) behind the calculator.
- **Nsight Compute Profiling Guide** — https://docs.nvidia.com/nsight-compute/ProfilingGuide/index.html
  Speed of Light, occupancy, scheduler statistics and every warp-stall reason, defined by NVIDIA.
- **CUDA C++ Best Practices Guide** — https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/index.html
  Coalescing, occupancy with register granularity, effective bandwidth and timing pitfalls.
- **NVIDIA: Matrix Multiplication Background** — https://docs.nvidia.com/deeplearning/performance/dl-performance-matrix-multiplication/index.html
  Tile and wave quantisation with real A100 curves, and the alignment rules for tensor cores.
- **Stream-K: Work-centric Parallel Decomposition for Dense GEMM** (Osama et al., 2023) — https://arxiv.org/abs/2301.03598
  The principled fix for wave quantisation, evaluated on 32,824 shapes.
- **CUDA Pro Tip: vectorized memory access** — https://developer.nvidia.com/blog/cuda-pro-tip-increase-performance-with-vectorized-memory-access/
  Why 16-byte loads matter and the alignment rules that come with them (updated 2025).
- **Look Ma, No Bubbles! Megakernels** (Hazy Research, 2025) — https://hazyresearch.stanford.edu/blog/2025-05-27-no-bubbles
  Launch gaps and tails measured on H100 and B200, and what one persistent megakernel buys.
- **Getting Started with CUDA Graphs** (NVIDIA) — https://developer.nvidia.com/blog/cuda-graphs/
  The original measurements of launch overhead with and without graphs.
- **Dissecting the NVIDIA Hopper Architecture through Microbenchmarking** (Luo et al., 2025) — https://arxiv.org/abs/2501.12084
  Measured latencies (shared memory, L2 near/far, HBM) and throughputs that feed every Little's-law estimate.

## Lesson 07 — Tensor cores & fast GEMMs

- **PTX ISA** (NVIDIA) — https://docs.nvidia.com/cuda/parallel-thread-execution/index.html
  The primary source for tcgen05, Tensor Memory, matrix descriptors, TMA and block-scaled MMA kinds.
- **Efficient GEMM in CUDA** (CUTLASS docs) — https://docs.nvidia.com/cutlass/latest/media/docs/cpp/efficient_gemm.html
  The canonical tiling hierarchy, pipelining, split-K and epilogue design.
- **Writing GEMM kernels using Tensor Memory** (Colfax) — https://research.colfax-intl.com/cutlass-tutorial-writing-gemm-kernels-using-tensor-memory-for-nvidia-blackwell-gpus/
  TMEM allocation, tcgen05.mma shapes and the single-thread issue model, step by step.
- **tcgen05 for dummies** (gau-nernst) — https://gau-nernst.github.io/tcgen05/
  A B200 GEMM built feature by feature, with the TFLOP/s each feature adds.
- **Deep dive on the CUTLASS ping-pong GEMM kernel** (PyTorch) — https://pytorch.org/blog/cutlass-ping-pong-gemm-kernel/
  Warp specialisation, register reallocation and ping-pong vs cooperative, explained with the code.
- **Dynamic persistent tile scheduling with CLC** (Colfax) — https://research.colfax-intl.com/dynamic-persistent-tile-scheduling-with-cluster-launch-control-clc-on-nvidia-blackwell-gpus/
  How Cluster Launch Control works and when it beats a static schedule (imbalanced grouped GEMMs).
- **Stream-K** (Osama et al., 2023) — https://arxiv.org/abs/2301.03598
  Work-centric decomposition that removes wave quantisation with one tile configuration.
- **A persistent, cache-aware Triton grouped GEMM for MoE** (PyTorch) — https://pytorch.org/blog/accelerating-moes-with-a-triton-persistent-cache-aware-grouped-gemm-kernel/
  Device-side TMA descriptors per expert and L2 ordering, measured in TorchTitan.
- **cuBLAS documentation** (NVIDIA) — https://docs.nvidia.com/cuda/cublas/index.html
  cuBLASLt heuristics, algorithm configuration attributes, logging, SM-count targets and block-scaling layouts.
- **Matrix multiplication background** (NVIDIA) — https://docs.nvidia.com/deeplearning/performance/dl-performance-matrix-multiplication/index.html
  Arithmetic intensity, tile and wave quantisation and alignment rules, with worked examples.

## Lesson 08 — FlashAttention end to end

- **FlashAttention: Fast and Memory-Efficient Exact Attention with IO-Awareness** — https://arxiv.org/abs/2205.14135
  The original: tiling, online softmax, recomputation, the I/O complexity proof and lower bound.
- **FlashAttention-2** — https://arxiv.org/abs/2307.08691
  Work partitioning, split-Q, causal skipping, and the 2.5× backward-FLOP convention.
- **FlashAttention-3** — https://arxiv.org/abs/2407.08608
  Hopper asynchrony, warp specialisation, ping-pong, FP8 incoherent processing, with ablations.
- **FlashAttention-4** — https://arxiv.org/abs/2603.05451
  The asymmetric-scaling argument with cycle counts, software exp2, lazy rescaling, TMEM, 2-CTA backward.
- **Online normalizer calculation for softmax** — https://arxiv.org/abs/1805.02867
  The two-page idea underneath every fused softmax and attention kernel.
- **FA4 source (flash_attn/cute)** — https://github.com/Dao-AILab/flash-attention/tree/main/flash_attn/cute
  Warp roles, the TMEM map, the exp2 polynomial and the per-architecture tuning tables, in Python.
- **We reverse-engineered Flash Attention 4** (Modal) — https://modal.com/blog/reverse-engineer-flash-attention-4
  The most readable walk-through of FA4's warp roles and cubic exp2.
- **FlexAttention + FlashAttention-4** (PyTorch) — https://pytorch.org/blog/flexattention-flashattention-4-fast-and-flexible/
  Masks as Python functions compiled into FA4; measured speed-ups and current limits on Blackwell.
- **sdp_utils.cpp** (PyTorch) — https://github.com/pytorch/pytorch/blob/main/aten/src/ATen/native/transformers/cuda/sdp_utils.cpp
  The real SDPA dispatch logic: every can_use check and the cuDNN preference rule.

## Lesson 09 — Fusion, kernel by kernel

- **Cut Your Losses in Large-Vocabulary Language Models** (Apple, ICLR 2025) — https://arxiv.org/abs/2411.09009
  Cut Cross-Entropy: blockwise LSE in SRAM, recompute, gradient filtering, and the memory table every C10 answer can quote.
- **Liger Kernel: Efficient Triton Kernels for LLM Training** — https://arxiv.org/abs/2410.10989
  Fused RMSNorm, RoPE, SwiGLU, CE and the fused linear cross-entropy, with the chunk-size rule and kernel-level numbers.
- **Making Deep Learning Go Brrrr From First Principles** (Horace He) — https://horace.io/brrr_intro.html
  The clearest explanation of compute-, memory- and overhead-bound work, and why fusion is the main tool for the second.
- **Triton tutorial: fused softmax** — https://triton-lang.org/main/getting-started/tutorials/02-fused-softmax.html
  Counts the bytes of naive vs fused softmax and measures the predicted 4×: the method of this lesson in one page.
- **Getting memory-bound kernels to speed of light** (QuACK, Tri Dao lab) — https://github.com/Dao-AILab/quack/blob/main/media/2025-07-10-membound-sol.md
  RMSNorm, softmax and CE at ~90% of H100 bandwidth in CuTe-DSL, and why register spills cap fused kernels.
- **Efficient Large-Scale Language Model Training on GPU Clusters** (Megatron-LM, SC21) — https://arxiv.org/abs/2104.04473
  The original training-side fusions and their measured +19% on GPT-3 175B.
- **TorchTitan PR #881: fused AdamW by default** — https://github.com/pytorch/torchtitan/pull/881
  A short, real measurement of what the fused optimizer is worth in a TorchTitan job.
- **Min-cut optimal recomputation with AOTAutograd** (Horace He) — https://dev-discuss.pytorch.org/t/min-cut-optimal-recomputation-i-e-activation-checkpointing-with-aotautograd/467
  How torch.compile decides what a fused backward recomputes instead of saving.
- **Megatron-Core MoE technical report** (2026) — https://arxiv.org/abs/2603.07685
  Grouped GEMMs, router and permute fusions and CUDA graphs in a 2026 MoE stack, with per-GPU throughput.

## Lesson 10 — Writing custom kernels

- **Triton tutorial: Fused Softmax** — https://triton-lang.org/main/getting-started/tutorials/02-fused-softmax.html
  The canonical one-program-per-row kernel, including how to size a persistent grid from register and shared-memory occupancy.
- **Triton tutorial: Layer Normalization** — https://triton-lang.org/main/getting-started/tutorials/05-layer-norm.html
  Forward and backward with the lock-based dW reduction, and an honest benchmark where the fused kernel loses at small widths.
- **PyTorch: Python custom operators** — https://docs.pytorch.org/tutorials/advanced/python_custom_ops.html
  custom_op, register_fake, register_autograd and opcheck, from the people who maintain them.
- **PyTorch: user-defined Triton kernels with torch.compile** — https://docs.pytorch.org/tutorials/recipes/torch_compile_user_defined_triton_kernel_tutorial.html
  triton_op and wrap_triton, and the exact autotune restrictions under compile.
- **PyTorch: Extending PyTorch** — https://docs.pytorch.org/docs/2.15/notes/extending.html
  autograd.Function in full: setup_context, save_for_backward, mark_non_differentiable, once_differentiable.
- **Tri Dao, Hot Chips 2025: kernel DSLs** — https://hc2025.hotchips.org/assets/program/tutorials/dsl_llm_kernels.pdf
  The Triton vs CuTe DSL trade-off with measured cuBLAS comparisons on H100 and B200, and why FA4 moved to CuTe DSL.
- **QuACK: getting memory-bound kernels to speed of light** — https://github.com/Dao-AILab/quack/blob/main/media/2025-07-10-membound-sol.md
  RMSNorm, softmax and cross-entropy at ~90% of H100 bandwidth in CuTe DSL, with the reasoning behind each choice.
- **METR: Measuring automated kernel engineering** — https://metr.org/blog/2025-02-14-measuring-automated-kernel-engineering/
  A catalogue of ways a kernel benchmark lies (reused memory, unsynchronised streams), and how they fixed their harness.
- **Horace He: matmuls run faster on predictable data** — https://www.thonking.ai/p/strangely-matrix-multiplications
  Why input values, power caps and clocks change benchmark results.

## Lesson 11 — Nsight Compute & speed of light

- **Nsight Compute Profiling Guide** — https://docs.nvidia.com/nsight-compute/ProfilingGuide/index.html
  The definitions: SOL, roofline, occupancy, every stall reason, replay modes and overhead.
- **Nsight Compute triage guide** — https://docs.nvidia.com/nsight-compute/ComputeTriage/index.html
  NVIDIA's decision tree with thresholds, including the Hopper and Blackwell caveats.
- **Nsight Compute CLI** — https://docs.nvidia.com/nsight-compute/NsightComputeCli/index.html
  Every filter (NVTX, kernel name, launch skip/count), clock and cache control, multi-process profiling.
- **Nsight Compute release notes** — https://docs.nvidia.com/nsight-compute/ReleaseNotes/index.html
  What changed per version: the boost-clock default, NCCL kernel profiling, new sections.
- **ERR_NVGPUCTRPERM** — https://developer.nvidia.com/ERR_NVGPUCTRPERM
  How administrators enable performance counters for non-root users, per OS.
- **Shared memory register spilling** (NVIDIA blog) — https://developer.nvidia.com/blog/how-to-improve-cuda-kernel-performance-with-shared-memory-register-spilling/
  The CUDA 13.0 opt-in that spills to shared memory instead of local memory.
- **How to optimize a CUDA matmul kernel** (Simon Boehm) — https://siboehm.com/articles/22/CUDA-MMM
  The SGEMM ladder in full, with profiler screenshots at each step.
- **ml-engineering: accelerators** (Stas Bekman) — https://github.com/stas00/ml-engineering/blob/master/compute/accelerator/README.md
  Measured matmul ceilings (MAMF, MSMF) per GPU: the honest denominators for speed of light.

## Lesson 12 — PyTorch runtime internals

- **PyTorch: CUDA semantics** — https://docs.pytorch.org/docs/main/notes/cuda.html
  The primary reference for streams, backward stream semantics, the allocator's configuration options and expandable segments.
- **PyTorch: Autograd mechanics** — https://docs.pytorch.org/docs/main/notes/autograd.html
  Saved tensors, version counters, the exact hook firing order and saved-tensor hooks.
- **How computational graphs are executed in PyTorch** — https://pytorch.org/blog/how-computational-graphs-are-executed-in-pytorch/
  A walk through the engine: GraphTask, ready queues, device threads.
- **DevLog: the CUDA caching allocator and fragmentation** — https://docs.pytorch.org/devlogs/eager/2026-06-01-cuda-caching-allocator/
  The 256 vs 128 MiB example and expandable segments, from the PyTorch team (2026).
- **DevLog: cross-stream memory without record_stream** — https://docs.pytorch.org/devlogs/eager/2026-09-29-cross-stream-memory-without-record-stream/
  Why FSDP2 avoids record_stream; the four strategies measured side by side.
- **DevLog: hidden host-to-device syncs** — https://docs.pytorch.org/devlogs/eager/2026-08-11-hidden-h2d-sync/
  Which innocent-looking ops sync, and why the bubble after a sync is the real cost.
- **FSDP and the CUDACachingAllocator** — https://dev-discuss.pytorch.org/t/fsdp-cudacachingallocator-an-outsider-newb-perspective/1486
  The classic account of record_stream, run-ahead and limit_all_gathers in FSDP1.
- **TorchTitan PR #5290: gc.freeze()** — https://github.com/pytorch/torchtitan/pull/5290
  Measured GC pause reductions (0.98 s → 0.06 s) and the reasoning behind manual GC.
- **Megatron-Core: deterministic training** — https://docs.nvidia.com/megatron-core/developer-guide/latest/user-guide/deterministic-training.html
  What a production deterministic mode sets, what it refuses, and what it costs.

## Lesson 13 — torch.compile & CUDA Graphs

- **PyTorch 2: Faster Machine Learning Through Dynamic Python Bytecode Transformation and Graph Compilation** (ASPLOS 2024) — https://pytorch.org/assets/pytorch2-2.pdf
  The design of Dynamo and Inductor from the authors, with the 1.41× training / 2.27× inference geomeans.
- **Min-cut optimal recomputation with AOTAutograd** (Horace He) — https://dev-discuss.pytorch.org/t/min-cut-optimal-recomputation-i-e-activation-checkpointing-with-aotautograd/467
  Why recomputation under a fusing compiler can cut both memory and time; the partitioner's objective.
- **Reducing compile time with regional compilation** — https://docs.pytorch.org/tutorials/recipes/regional_compilation.html
  The per-block recipe and its compile-time numbers.
- **Compile-time caching in torch.compile** — https://docs.pytorch.org/tutorials/recipes/torch_compile_caching_tutorial.html
  Modular caches, Mega-Cache, and what keys a cache hit.
- **SimpleFSDP: Simpler Fully Sharded Data Parallel with torch.compile** — https://arxiv.org/abs/2411.00284
  Compiler-based FSDP: collectives in the graph, bucketed and reordered by Inductor.
- **Accelerating PyTorch with CUDA Graphs** — https://pytorch.org/blog/accelerating-pytorch-with-cuda-graphs/
  Capture rules, whole-network capture, make_graphed_callables, and the MLPerf wins.
- **NVIDIA: handling dynamic patterns in CUDA graphs** — https://docs.nvidia.com/dl-cuda-graph/torch-cuda-graph/handling-dynamic-patterns.html
  Shape buckets, conditional nodes, and the MoE options, with their memory costs.
- **Megatron-Core MoE (2026)** — https://arxiv.org/abs/2603.07685
  Partial vs full CUDA graphs for dropless MoE, device-initiated grouped GEMM and paged stashing, measured on DeepSeek-V3.
- **Python custom operators** — https://docs.pytorch.org/tutorials/advanced/python_custom_ops.html
  custom_op, register_fake, register_autograd and opcheck, from the PyTorch team.
- **JAX shard_map** — https://docs.jax.dev/en/latest/notebooks/shard_map.html
  The JAX side of the U5 map; its varying/invariant types are what TorchTitan's spmd_types mirrors.

## Lesson 14 — Number formats

- **OCP Microscaling Formats (MX) v1.0 specification** — https://www.opencompute.org/documents/ocp-microscaling-formats-mx-v1-0-spec-final-pdf
  The normative definition of MXFP8/6/4, E8M0 and the element tables, in 16 pages.
- **FP8 Formats for Deep Learning** (Micikevicius et al., 2022) — https://arxiv.org/abs/2209.05433
  Why E4M3 has no infinity and reaches 448, and why E5M2 keeps IEEE rules.
- **Mixed Precision Training** (Micikevicius et al., 2017) — https://arxiv.org/abs/1710.03740
  The origin of FP32 master weights, loss scaling and FP32 accumulation, with the failure data.
- **Pretraining Large Language Models with NVFP4** (NVIDIA, 2025) — https://arxiv.org/abs/2509.25149
  The NVFP4 scaling formulas, the MXFP4 vs NVFP4 token comparison and the full 4-bit recipe.
- **Introducing NVFP4** (NVIDIA blog) — https://developer.nvidia.com/blog/introducing-nvfp4-for-efficient-and-accurate-low-precision-inference/
  The clearest picture of E8M0 vs E4M3 block scales, with a worked error example.
- **DeepSeek-V3 Technical Report** , §3.3 — https://arxiv.org/abs/2412.19437
  The 14-bit FP8 accumulation finding, promotion every 128 elements, and what stays in BF16/FP32.
- **Revisiting BFloat16 Training** (Zamirai et al., 2020) — https://arxiv.org/abs/2010.06192
  Stochastic rounding and Kahan summation as replacements for FP32 master weights.
- **Scaling Language Models: Gopher** , Appendix C.2 — https://arxiv.org/abs/2112.11446
  A production lesson: BF16 parameters with stochastic rounding left layers stale.
- **optimi: Kahan summation** — https://optimi.benjaminwarner.dev/kahan_summation/
  A practical write-up of BF16 training with Kahan-compensated optimizers and their memory cost.

## Lesson 15 — FP8, MXFP8 & NVFP4 recipes

- **Mishra et al., Recipes for Pre-training LLMs with MXFP8 (2025)** — https://arxiv.org/abs/2506.08027
  The MXFP8 recipe: E4M3 everywhere, scales rounded up, 8B on 15T tokens within 0.5% of BF16.
- **DeepSeek-V3 Technical Report (2024)** — https://arxiv.org/abs/2412.19437
  Section 3.3: fine-grained 1×128 / 128×128 FP8, CUDA-core promotion, FP8 dispatch, and the hardware wish list Blackwell answered.
- **NVIDIA, Pretraining Large Language Models with NVFP4 (2025)** — https://arxiv.org/abs/2509.25149
  The NVFP4 recipe and its ablations: 2-D weights, RHT on wgrad, stochastic rounding, BF16 layers, 12B on 10T tokens.
- **OCP Microscaling Formats (MX) v1.0 specification** — https://www.opencompute.org/documents/ocp-microscaling-formats-mx-v1-0-spec-final-pdf
  The standard behind MXFP8/MXFP4: E8M0 scales, 32-element blocks, and the floor-based scale rule that RCEIL replaces.
- **Transformer Engine: MXFP8 documentation** — https://github.com/NVIDIA/TransformerEngine/blob/main/docs/features/low_precision_training/mxfp8/mxfp8.rst
  Row-wise vs column-wise copies, the swizzled scale layout, and which GEMM uses which copy.
- **Cursor, 1.5x faster MoE training with custom MXFP8 kernels (2025)** — https://cursor.com/blog/kernels
  A kernel engineer's view: 6.2 TB/s quantisers, scales in tensor memory, why CUDA-core dequantisation is a dead end.
- **PyTorch: MXFP8 training for MoEs on GB200 (2026)** — https://pytorch.org/blog/mxfp8-training-for-moes-1-3x-training-speedup-vs-bf16-for-llama4-scout-on-gb200-cluster-using-torchao-and-torchtitan/
  Amdahl in practice: a 1.8× grouped GEMM becomes a 1.43× MoE layer and +30% end to end.
- **Fishman et al., Scaling FP8 training to trillion-token LLMs (2024)** — https://arxiv.org/abs/2409.12517
  Why long horizons matter: FP8 diverged after about 200B tokens until Smooth-SwiGLU fixed the outliers.
- **Micikevicius et al., FP8 Formats for Deep Learning (2022)** — https://arxiv.org/abs/2209.05433
  The origin of E4M3/E5M2 and the per-tensor HYBRID recipe that this lesson starts from.

## Lesson 16 — Collectives & their cost

- **nccl-tests: PERFORMANCE.md** — https://github.com/NVIDIA/nccl-tests/blob/master/doc/PERFORMANCE.md
  The definitions of algbw and busbw, with the derivation of the 2(N−1)/N factor.
- **Demystifying NCCL (arXiv 2507.04786)** — https://arxiv.org/abs/2507.04786
  How NCCL really works: channels, the LL/LL128/Simple protocols with per-hop latencies, transports, ring and tree internals.
- **Patarasuk & Yuan, bandwidth-optimal all-reduce (JPDC 2009)** — https://www.cs.fsu.edu/~xyuan/paper/09jpdc.pdf
  The lower-bound proof behind "the ring is optimal".
- **NCCL 2.4: double binary trees** — https://developer.nvidia.com/blog/massively-scale-deep-learning-training-nccl-2-4/
  Why one tree wastes links, how two trees fix it, and the 180× latency result at 24k GPUs.
- **NCCL 2.23: PAT and scalable init** — https://developer.nvidia.com/blog/new-scaling-algorithm-and-initialization-with-nvidia-collective-communications-library-2-23/
  The log-step all-gather/reduce-scatter aimed at one-GPU-per-node groups.
- **Understanding NCCL tuning** — https://developer.nvidia.com/blog/understanding-nccl-tuning-to-accelerate-gpu-to-gpu-communication/
  How NCCL's cost model picks algorithm, protocol and channels, with real crossovers, and why not to override it globally.
- **NCCL User Guide: user buffer registration** — https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/usage/bufferreg.html
  Registration types, allocator rules and version history (NVLS, IB SHARP, P2P, windows, zero-CTA).
- **NCCL User Guide: in-place operations** — https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/usage/inplace.html
  The exact pointer rules for in-place all-gather and reduce-scatter.
- **NCCL 2.28: Device API and copy-engine collectives** — https://developer.nvidia.com/blog/fusing-communication-and-compute-with-new-device-api-and-copy-engine-collectives-in-nvidia-nccl-2-28/
  The state of the art in 2025–2026: kernel-initiated communication and zero-SM collectives on Blackwell.
- **Gibiansky: bringing HPC techniques to deep learning** — https://andrew.gibiansky.com/blog/machine-learning/baidu-allreduce/
  The classic, very readable 2017 explanation of ring all-reduce.

## Lesson 17 — The network & topology

- **NCCL environment variables** — https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/env.html
  The primary reference for every knob in this lesson, with defaults and the version each appeared in.
- **Doubling all2all performance with NCCL 2.12 (PXN)** — https://developer.nvidia.com/blog/doubling-all2all-performance-with-nvidia-collective-communication-library-2-12/
  Rail-optimised fabrics and why cross-rail traffic should hop over NVLink first.
- **RDMA over Ethernet for distributed AI training at Meta scale (SIGCOMM 2024)** — https://engineering.fb.com/wp-content/uploads/2024/08/sigcomm24-final246.pdf
  ECMP collisions, QP scaling, dropping DCQCN, receiver-driven admission: RoCE at 24K GPUs.
- **Insights into DeepSeek-V3: scaling challenges and reflections on hardware (ISCA 2025)** — https://arxiv.org/abs/2505.09343
  IB vs RoCE latencies, multi-plane fat trees, node-limited routing, SMs lost to communication.
- **NCCL 2.28: device API and copy-engine collectives** — https://developer.nvidia.com/blog/fusing-communication-and-compute-with-new-device-api-and-copy-engine-collectives-in-nvidia-nccl-2-28/
  Zero-SM collectives and GPU-initiated networking, the direction communication is moving.
- **NCCL 2.22: memory efficiency and faster initialization** — https://developer.nvidia.com/blog/memory-efficiency-faster-initialization-and-cost-estimation-with-nvidia-collective-communications-library-2-22/
  Lazy connection establishment and what communicator creation costs.
- **Flight Recorder: a new lens for understanding NCCL watchdog timeouts** — https://pytorch.org/blog/flight-recorder-a-new-lens-for-understanding-nccl-watchdog-timeouts/
  Meta's fleet data: almost all timeouts are desyncs, and how to read the dumps.
- **Megatron-Core: Mixture of Experts** — https://docs.nvidia.com/megatron-core/developer-guide/0.19.2/user-guide/features/moe.html
  Production MoE settings, including the NCCL_NVLS_ENABLE=0 recommendation.
- **CUDA Programming Guide: green contexts** — https://docs.nvidia.com/cuda/cuda-programming-guide/04-special-topics/green-contexts.html
  Hard SM partitions inside one process, with the granularity rules.
- **DGX SuperPOD reference architecture: network fabrics** — https://docs.nvidia.com/dgx-superpod/reference-architecture-scalable-infrastructure-h100/latest/network-fabrics.html
  A real rail-optimised fabric: 32-node scalable units, leaf and spine counts.

## Lesson 18 — NVSHMEM, IPC & symmetric memory

- **Improving Network Performance of HPC Systems Using NVSHMEM and GPUDirect Async** (NVIDIA, 2022) — https://developer.nvidia.com/blog/improving-network-performance-of-hpc-systems-using-nvidia-magnum-io-nvshmem-and-gpudirect-async/
  The IBRC vs IBGDA step lists and the 9.5× / 1.7 M vs 180 M messages-per-second measurements.
- **DeepEP V1 README (v1.2.1)** — https://github.com/deepseek-ai/DeepEP/blob/v1.2.1/README.md
  Normal vs low-latency kernels, the H800 performance tables, SM control and the receive hook.
- **DeepEP (current)** — https://github.com/deepseek-ai/DeepEP
  V2/V2.5 on NCCL GIN: the 24 → 4–6 SM reduction, B200 numbers and the EPBuffer API.
- **DeepSeek-V3 Technical Report** — https://arxiv.org/abs/2412.19437
  Node-limited routing, IB→NVLink forwarding, 20 SMs for communication and FP8 dispatch with BF16 combine.
- **PyTorch SymmetricMemory: harnessing NVLink programmability** — https://dev-discuss.pytorch.org/t/pytorch-symmetricmemory-harnessing-nvlink-programmability-with-ease/2798
  The design of rendezvous, signal pads and the one-shot/two-shot/multimem collectives.
- **Introducing async tensor parallelism in PyTorch** — https://discuss.pytorch.org/t/distributed-w-torchtitan-introducing-async-tensor-parallelism-in-pytorch/209487
  Copy-engine all-gathers decomposed under the matmul, with measured gains and limits.
- **NCCL 2.28: device API and copy-engine collectives** — https://developer.nvidia.com/blog/fusing-communication-and-compute-with-new-device-api-and-copy-engine-collectives-in-nvidia-nccl-2-28/
  LSA, Multimem and GIN from inside kernels, plus zero-SM collectives.
- **GPU-Initiated Networking for NCCL** — https://arxiv.org/abs/2511.15076
  How GIN brings NVSHMEM-style one-sided RDMA into NCCL (GDAKI and proxy backends).
- **pplx-kernels** — https://github.com/perplexityai/pplx-kernels
  A second, portable NVSHMEM MoE library (NVLink, IBGDA, IBRC, EFA) with latency tables; now superseded by pplx-garden.

## Lesson 19 — Data parallelism & DDP

- **Li et al., PyTorch Distributed: Experiences on Accelerating Data Parallel Training (VLDB 2020)** — https://arxiv.org/abs/2006.15704
  The DDP design paper: buckets, reverse order, overlap, no_sync, and the measurements quoted here.
- **PyTorch DDP design notes** — https://docs.pytorch.org/docs/2.15/notes/ddp.html
  The official walk through the Reducer, hooks, bucket order and the DDPOptimizer for torch.compile.
- **DDP communication hooks** — https://docs.pytorch.org/docs/2.15/ddp_comm_hooks.html
  The built-in bf16, fp16 and PowerSGD hooks and the hook contract (buckets arrive summed).
- **Sergeev & Del Balso, Horovod (2018)** — https://arxiv.org/abs/1802.05799
  Why ring all-reduce replaced parameter servers in practice, and Tensor Fusion, the ancestor of buckets.
- **McCandlish et al., An Empirical Model of Large-Batch Training (2018)** — https://arxiv.org/abs/1812.06162
  The gradient noise scale, the steps–examples hyperbola and the free DP estimator.
- **Merrill et al., Critical Batch Size Revisited (2025)** — https://arxiv.org/abs/2505.23971
  Measuring the critical batch on OLMo during training, and batch-size warmup with 43% fewer steps.
- **Hugging Face: fixing gradient accumulation (2024)** — https://huggingface.co/blog/gradient_accumulation
  The loss-normalisation bug that made accumulation differ from a big batch.
- **How to Scale Your Model: training** — https://jax-ml.github.io/scaling-book/training/
  The tokens-per-device rule for hiding data-parallel and FSDP communication, worked end to end.
- **You et al., LAMB (2019)** — https://arxiv.org/abs/1904.00962
  Layer-wise trust ratios that trained BERT at batch 32,868; what large-batch optimizers can and cannot do.

## Lesson 20 — FSDP2 & ZeRO

- **ZeRO: Memory Optimizations Toward Training Trillion Parameter Models** — https://arxiv.org/abs/1910.02054
  The 16Ψ accounting, the three stages and the 1.5× communication argument, from the source.
- **PyTorch FSDP: Experiences on Scaling Fully Sharded Data Parallel** — https://arxiv.org/abs/2304.11277
  FlatParameter, streams, prefetch, the rate limiter and hybrid sharding, with 512-GPU measurements.
- **FSDP2 RFC: per-parameter sharding** — https://github.com/pytorch/pytorch/issues/114299
  Why FSDP2 moved to DTensor, and the copy-in/copy-out and record_stream-free design.
- **fully_shard API reference (PyTorch 2.15)** — https://docs.pytorch.org/docs/2.15/distributed.fsdp.fully_shard.html
  Every knob in this lesson: reshard_after_forward, MixedPrecisionPolicy, the GA setters, communicator options.
- **TorchTitan** (ICLR 2025) — https://arxiv.org/abs/2410.06511
  FSDP2, HSDP and their composition with TP, PP and float8, with measured throughput tables.
- **TorchTitan FSDP notes** — https://github.com/pytorch/torchtitan/blob/main/torchtitan/distributed/FSDP.md
  Short practical notes on FSDP2 behaviour in the stack Kolibri forked.
- **ZeRO++** — https://arxiv.org/abs/2306.10209
  qwZ, hpZ and qgZ, and the 3M to 0.75M cross-node derivation.
- **ZeRO-Offload** — https://arxiv.org/abs/2101.06840
  CPU-Adam, the 4 bytes per parameter PCIe minimum, and the delayed parameter update.
- **Maximizing training throughput using PyTorch FSDP** (IBM) — https://pytorch.org/blog/maximizing-training/
  Real FSDP MFU tables, overlap limits and when HSDP stops fitting.
- **SimpleFSDP** — https://arxiv.org/abs/2411.00284
  FSDP as a compiler graph: where the 2025–26 state of the art is heading.

## Lesson 21 — Tensor, sequence & context parallelism

- **Megatron-LM (Shoeybi et al., 2019)** — https://arxiv.org/abs/1909.08053
  The f/g operators, the column/row split and vocab-parallel cross-entropy, in a few pages.
- **Reducing Activation Recomputation in Large Transformer Models (Korthikanti et al., 2022)** — https://arxiv.org/abs/2205.05198
  Sequence parallelism and the activation-memory formulas behind sbh(34 + 5as/h).
- **Efficient Large-Scale Language Model Training on GPU Clusters (Narayanan et al., 2021)** — https://arxiv.org/abs/2104.04473
  TP traffic per layer and the rule to keep TP inside the server.
- **Introducing Async Tensor Parallelism in PyTorch** — https://discuss.pytorch.org/t/distributed-w-torchtitan-introducing-async-tensor-parallelism-in-pytorch/209487
  Copy engines, SymmetricMemory and wave quantization, with measured gains.
- **PyTorch Tensor Parallelism API (torch.distributed.tensor.parallel)** — https://docs.pytorch.org/docs/2.15/distributed.tensor.parallel.html
  The ColwiseParallel / RowwiseParallel / SequenceParallel / loss_parallel reference.
- **Ring Attention with Blockwise Transformers (Liu et al., 2023)** — https://arxiv.org/abs/2310.01889
  Where the c ≥ F/B overlap condition and its hardware table come from.
- **DeepSpeed-Ulysses (Jacobs et al., 2023)** — https://arxiv.org/abs/2309.14509
  The all-to-all over heads, and its head-count limit.
- **USP: A Unified Sequence Parallelism Approach (Fang & Zhao, 2024)** — https://arxiv.org/abs/2405.07719
  Ulysses × Ring hybrids and practical layout tips for 4D meshes.
- **Training 1M-token contexts in PyTorch with Context Parallel** — https://discuss.pytorch.org/t/distributed-w-torchtitan-breaking-barriers-training-long-context-llms-with-1m-sequence-length-in-pytorch-using-context-parallel/215082
  All-gather vs rotation measured at 256K–1M tokens in TorchTitan.
- **Motif 3 technical report (2026)** — https://arxiv.org/abs/2608.09119
  The closest public B200 MoE analogue to Kolibri: per-layer CP choice (halo for SWA, Ulysses for full attention).

## Lesson 22 — Pipeline parallelism

- **Efficient Large-Scale Language Model Training on GPU Clusters Using Megatron-LM** (Narayanan et al., 2021) — https://arxiv.org/abs/2104.04473
  Interleaved 1F1B, the bubble formulas, scatter/gather and how to pick TP, PP and DP degrees.
- **Zero Bubble Pipeline Parallelism** (Qi et al., 2023) — https://arxiv.org/abs/2401.10241
  The B/W split, ZB-H1/H2/V, the cost model and the optimizer-sync bypass.
- **DualPipe** (DeepSeek, 2025) — https://github.com/deepseek-ai/DualPipe
  The bubble/memory table for 1F1B, ZB1P, DualPipe and DualPipeV, with reference code.
- **DeepSeek-V3 Technical Report** (2024) — https://arxiv.org/abs/2412.19437
  Why a 1:1 communication-to-compute ratio forced DualPipe, and how chunks are overlapped.
- **GPipe** (Huang et al., 2018) and PipeDream-2BW / Flush (Narayanan et al., 2020) — https://arxiv.org/abs/1811.06965
  Where micro-batching, the flush and 1F1B came from.
- **Breadth-First Pipeline Parallelism** (Lamy-Poirier, 2022) — https://arxiv.org/abs/2211.05953
  Looped BFS, and why it pairs well with FSDP at small batch per GPU.
- **Balancing Pipeline Parallelism with Vocabulary Parallelism** (Yeung et al., 2024) — https://arxiv.org/abs/2411.05288
  What to do when the LM head is bigger than a stage.
- **The Llama 3 Herd of Models** (2024) — https://arxiv.org/abs/2407.21783
  PP16 at 16K GPUs: stage balancing, flexible interleaving and the batch-size squeeze.
- **torch.distributed.pipelining** — https://docs.pytorch.org/docs/2.15/distributed.pipelining.html
  PipelineStage and every schedule class used in this lesson (still marked alpha).

## Lesson 23 — Mixture-of-Experts systems

- **Kolibri-1 technical report** (Aleph Alpha, 2026) — https://aleph-alpha.com/downloads/tech-report.pdf
  The mesh, EQB/LEI, MoE recompute, DeepEP integration, Table 32's granularity ablation and the throughput figures.
- **Exact Quantile Balancing and Load-Error Injection** (arXiv 2609.28053) — https://arxiv.org/abs/2609.28053
  The radix-select algorithm, the LP-dual view of quantile balancing and the global/local MaxVio ablations.
- **DeepSeek-V3 Technical Report** — https://arxiv.org/abs/2412.19437
  Node-limited routing, aux-loss-free balancing, DualPipe, FP8 dispatch: the reference MoE systems case study.
- **NVIDIA's Megatron-Core MoE paper** (arXiv 2603.07685) — https://arxiv.org/abs/2603.07685
  Memory-efficient permutation, dispatchers, CUDA graphs with dropless MoE, and DeepSeek-V3 memory budgets.
- **Megatron-Core MoE README** — https://github.com/NVIDIA/Megatron-LM/blob/main/megatron/core/transformer/moe/README.md
  Every MoE knob with best practices; the practical companion to section 9's table.
- **DeepEP** — https://github.com/deepseek-ai/DeepEP
  Dispatch/combine kernels from V1 to V2.5: dedup, hierarchical NVLink + RDMA, SM budgets, redundant-expert primitives.
- **TorchTitan MoE components** — https://github.com/pytorch/torchtitan/tree/main/torchtitan/models/common/moe
  The PyTorch-native router, dispatchers (AllToAll, DeepEP, HybridEP, Dist-MoE) and balancing hooks Kolibri's fork builds on.
- **Auxiliary-Loss-Free Load Balancing** — https://arxiv.org/abs/2408.15664
  The selection-only bias, the MaxVio metric and why past loads must be used.
- **MegaBlocks** — https://arxiv.org/abs/2211.15841
  The case for dropless MoE and what capacity factors really cost.
- **MoE Parallel Folding** — https://arxiv.org/abs/2504.14960
  Separate parallel layouts for attention and experts, with MFU results up to 1,024 GPUs.

## Lesson 24 — Composing parallelism

- **Kolibri-1 technical report** (Aleph Alpha, 2026) — https://aleph-alpha.com/downloads/tech-report.pdf
  §2.1.6 and App. B.7: the official mesh, the FSDP2 knobs and the rail-bandwidth figure behind this lesson's Kolibri numbers.
- **Scaling pre-training in practice** (Aleph Alpha efficiency blog) — https://aleph-alpha.com/en/blog/scaling-pre-training-in-practice-a-hierarchical-approach/
  How the team measures scaling from 16 to 512 GPUs, and their MFU convention.
- **TorchTitan PARALLELISM_CONTEXT.md** — https://github.com/pytorch/torchtitan/blob/main/torchtitan/distributed/PARALLELISM_CONTEXT.md
  How one world mesh becomes dense and sparse views, and why EP is not a factor in the GPU count.
- **Narayanan et al., Efficient Large-Scale Language Model Training on GPU Clusters** (Megatron PTD-P, 2021) — https://arxiv.org/abs/2104.04473
  The original TP-in-node, PP-across-nodes, DP-outside recipe, with the bubble arithmetic.
- **The Llama 3 Herd of Models** (Meta, 2024) — https://arxiv.org/abs/2407.21783
  §3.3: the canonical 4D run, its [TP, CP, PP, DP] order, and reliability numbers at 16K GPUs.
- **DeepSeek-V3 Technical Report** (2024) — https://arxiv.org/abs/2412.19437
  MoE without TP: PP16 with DualPipe, EP64 across nodes, node-limited routing, on bandwidth-limited H800s.
- **MoE Parallel Folding** (NVIDIA, 2025) — https://arxiv.org/abs/2504.14960
  Why attention and experts get different meshes over the same GPUs.
- **The Ultra-Scale Playbook** (Hugging Face, 2025) — https://huggingface.co/spaces/nanotron/ultrascale-playbook
  Thousands of experiments condensed into a step-by-step method for finding the best configuration.
- **How to Scale Your Model: training** (Google DeepMind) — https://jax-ml.github.io/scaling-book/training/
  Clean roofline conditions for when each kind of parallelism stays compute-bound.
- **PyTorch Distributed Checkpoint (DCP)** — https://docs.pytorch.org/docs/2.15/distributed.checkpoint.html
  Load-time resharding, the mechanism behind elastic restarts on a different mesh.

## Lesson 25 — Optimizers at scale

- **Muon: An optimizer for hidden layers in neural networks** (Keller Jordan) — https://kellerjordan.github.io/posts/muon/
  The original: Newton–Schulz coefficients, why only hidden matrices, the T·m/B cost bound.
- **Muon is Scalable for LLM Training** (Moonlight) — https://arxiv.org/abs/2502.16982
  Weight decay and RMS matching for Muon at scale, and the first Distributed Muon (ZeRO-1) with its communication analysis.
- **NorMuon** — https://arxiv.org/abs/2510.05491
  Round-robin owners on FSDP2 with measured costs: +33% traffic, about +3% step time, and a 2.29 s optimizer step without distribution.
- **MatrixFSDP** — https://arxiv.org/abs/2607.05895
  Why naive FSDP2-Muon spends half the step in the optimizer, and owner-shaped sharding that fixes it.
- **microsoft/dion** — https://github.com/microsoft/dion
  Production code for Dion and all-to-all "megabatch" Muon on DTensor/FSDP2 (see megabatch_base.py).
- **Small-scale proxies for large-scale Transformer training instabilities** (Wortsman et al.) — https://arxiv.org/abs/2309.14322
  Independent weight decay, ε = 1e-15, z-loss and QK-norm, studied systematically.
- **Fixing Gradient Accumulation** (Hugging Face) — https://huggingface.co/blog/gradient_accumulation
  The October 2024 mean-of-means bug and its fix, with loss curves.
- **Kolibri-1 technical report** (Aleph Alpha) — https://aleph-alpha.com/downloads/tech-report.pdf
  §2.2 and Table 6: the optimizer groups, independent decay, Warmup-Stable-Merge; App. B.7: the FSDP2 setup.
- **TorchTitan** — https://github.com/pytorch/torchtitan
  clip_grad_norm_ across meshes, global-token loss normalisation, fused AdamW default, and DistMuon (FlexShard).

## Lesson 26 — Activation memory & recompute

- **Korthikanti et al., Reducing Activation Recomputation in Large Transformer Models** — https://arxiv.org/abs/2205.05198
  The sbh(34 + 5as/h) formula, selective recompute of the attention core, sequence parallelism, and MFU vs HFU.
- **Chen et al., Training Deep Nets with Sublinear Memory Cost** — https://arxiv.org/abs/1604.06174
  The original √n checkpointing argument and "drop the results of low-cost operations".
- **PyTorch blog: Current and New Activation Checkpointing Techniques** — https://pytorch.org/blog/activation-checkpointing-techniques/
  Eager AC, SAC, compile's min-cut partitioner and the memory-budget API, with diagrams.
- **torch.utils.checkpoint documentation (2.15)** — https://docs.pytorch.org/docs/2.15/checkpoint.html
  The current API: non-reentrant semantics, CheckpointPolicy including CPU offload, and the pointer to torch_remat.
- **TorchTitan REMAT.md** — https://raw.githubusercontent.com/pytorch/torchtitan/main/torchtitan/distributed/REMAT.md
  How a production pre-training stack configures region-based rematerialisation for dense and MoE models today.
- **Megatron-Core MoE (2026), section 4.1** — https://arxiv.org/html/2603.07685v1
  Measured per-GPU memory budgets for DeepSeek-V3 and what each recompute, FP8 and offload technique saved.
- **Understanding GPU Memory 1: Visualizing All Allocations over Time** — https://pytorch.org/blog/understanding-gpu-memory-1/
  The snapshot workflow and how to read memory_viz, from the people who built it.
- **PyTorch devlog: the CUDA caching allocator (2026)** — https://docs.pytorch.org/devlogs/eager/2026-06-01-cuda-caching-allocator/
  When fragmentation happens and how expandable segments fix it; the 256 vs 140 MiB example.
- **Hooks for saved tensors (PyTorch tutorial)** — https://docs.pytorch.org/tutorials/intermediate/autograd_saved_tensors_hooks_tutorial.html
  The mechanism behind checkpointing and offload, with the 6× slowdown warning for naive offload.

## Lesson 27 — Long context & data pipeline

- **Kolibri-1 technical report** (Aleph Alpha, 2026) — https://aleph-alpha.com/downloads/tech-report.pdf
  The three stages, document packing with position resets, the SFT ordering buffer and the RL collator.
- **Fewer Truncations Improve Language Modeling** (Ding et al., ICML 2024) — https://arxiv.org/abs/2404.10830
  Best-fit packing at billion-document scale, with masked and unmasked ablations.
- **Analysing the impact of sequence composition on language model pre-training** (Zhao et al., ACL 2024) — https://arxiv.org/abs/2402.13991
  Intra-document masking: perplexity gains and the 4% / 32% / 52% kernel-overhead comparison.
- **The Llama 3 Herd of Models** (Meta, 2024) — https://arxiv.org/abs/2407.21783
  Document masks, six-stage context extension gated by needle tests, all-gather CP chosen for masks.
- **How to Train Long-Context Language Models (Effectively)** (ProLong, 2024) — https://arxiv.org/abs/2410.02660
  Long/short data mix, document masks and the Σl² sort, with throughput tables.
- **WLB-LLM: workload-balanced 4D parallelism** (OSDI 2025) — https://arxiv.org/abs/2503.17924
  Why equal-token packs straggle at 128K and how variable-length packing fixes it.
- **torch.nn.attention.varlen** (PyTorch docs) — https://docs.pytorch.org/docs/2.15/nn.attention.varlen.html
  The native varlen API, its window_size convention and backend choice.
- **Megatron-Core datasets README** — https://github.com/NVIDIA/Megatron-LM/blob/main/megatron/core/datasets/readme.md
  The .bin/.idx format and the document, sample, shuffle and blend indices.
- **torch.utils.data** (PyTorch docs) — https://docs.pytorch.org/docs/2.15/data.html
  Workers, prefetching, pinned memory, seeding and the copy-on-write memory trap.
- **Elastically deterministic data loading with Zephon** (PyTorch blog, 2026) — https://pytorch.org/blog/bringing-elastically-deterministic-data-loading-to-torchtitan-with-zephon/
  Exact, elastic resume for on-the-fly tokenise / pack / mix pipelines.

## Lesson 28 — Correctness guardrails

- **Megatron Core: deterministic training** — https://docs.nvidia.com/megatron-core/developer-guide/latest/user-guide/deterministic-training.html
  The most complete public description of a deterministic mode: the environment it sets, what it refuses, and what it costs.
- **TorchTitan: debugging guide** — https://github.com/pytorch/torchtitan/blob/main/docs/debugging.md
  Seed checkpoints, deterministic mode, fake backends and the convergence-testing protocol for new parallelisms.
- **TorchTitan: tests README** — https://github.com/pytorch/torchtitan/blob/main/tests/README.md
  A real CI design: fake and real process groups, golden curves per hardware, and honest notes on what each layer cannot catch.
- **Hugging Face: fixing gradient accumulation** — https://huggingface.co/blog/gradient_accumulation
  The canonical loss-normalisation bug, how it was found, and the fix.
- **TTrace: differential testing of distributed training** — https://arxiv.org/abs/2506.09280
  Fourteen silent bugs in Megatron, found by comparing tensors against a single-device reference.
- **Thinking Machines: defeating nondeterminism in LLM inference** — https://thinkingmachines.ai/blog/defeating-nondeterminism-in-llm-inference/
  Batch invariance explained clearly, and why it matters for on-policy RL.
- **PyTorch: reproducibility notes** — https://docs.pytorch.org/docs/2.15/notes/randomness.html
  The official determinism contract, and what it does not promise across releases and platforms.
- **Fishman et al.: scaling FP8 training to trillion-token LLMs** — https://arxiv.org/abs/2409.12517
  Why short FP8 parity runs are not enough: instabilities that appear only late in training.
- **Aleph Alpha: model training as code (Savanna)** — https://aleph-alpha.com/en/blog/model-training-as-code/
  The interviewers' own CI culture: hermetic runs, a five-minute end-to-end check on every PR, nightly eval gates.

## Lesson 29 — Profiling distributed training

- **Holistic Trace Analysis tutorial** — https://docs.pytorch.org/tutorials/beginner/hta_intro_tutorial.html
  Exact definitions of idle categories, comm/compute overlap and launch stats, across ranks.
- **torch.profiler API (PyTorch 2.15)** — https://docs.pytorch.org/docs/2.15/profiler.html
  Schedule, exports, and the new hardware-counter and Cuspy options.
- **Nsight Systems User Guide** — https://docs.nvidia.com/nsight-systems/UserGuide/index.html
  CLI flags, PyTorch and Python support, multi-node capture, advanced NCCL tracing, recipes.
- **Nsight Compute triage guide** — https://docs.nvidia.com/nsight-compute/ComputeTriage/index.html
  NVIDIA’s decision tree for one slow kernel, with numeric thresholds.
- **Flight Recorder: a new lens on NCCL watchdog timeouts** — https://pytorch.org/blog/flight-recorder-a-new-lens-for-understanding-nccl-watchdog-timeouts/
  Meta’s fleet data: timeouts are desyncs, and how to read the dumps.
- **MegaScale (ByteDance, NSDI 2024)** — https://arxiv.org/abs/2402.15627
  Straggler and hang tooling at 12,288 GPUs, with the war stories.
- **Understanding stragglers in large model training** — https://arxiv.org/abs/2505.05713
  What-if analysis of 3,079 jobs: how often, how costly, and why (mostly imbalance).
- **How to Scale Your Model: profiling** — https://jax-ml.github.io/scaling-book/profiling
  Reading a trace against the roofline, op by op. TPU-based, but the method transfers.
- **Stas Bekman, Machine Learning Engineering** — https://github.com/stas00/ml-engineering
  Practical debugging, NCCL benchmarks and the MAMF/MSMF matmul ceilings used here.

## Lesson 30 — Reliability & checkpointing

- **The Llama 3 Herd of Models** (Meta, 2024), §3.3.4 — https://arxiv.org/abs/2407.21783
  The canonical failure table (466 / 419 interruptions), Flight Recorder, stragglers and power swings.
- **Revisiting Reliability in Large-Scale ML Research Clusters** (Kokolis et al., HPCA 2025) — https://arxiv.org/abs/2410.21680
  ETTR formulas, MTBF vs job size, lemon nodes and 5-minute health checks.
- **Kolibri-1 technical report** (Aleph Alpha, 2026) — https://aleph-alpha.com/downloads/tech-report.pdf
  Tables 34–35 (failures and recovery time), App. B.7.1 (straggler detection, the node-50 NIC case), §4.1 (Kubernetes, Kueue, Flyte).
- **torch.distributed.checkpoint API** — https://docs.pytorch.org/docs/2.15/distributed.checkpoint.html
  Sharded save/load, resharding, async_save, state_dict helpers and the compatibility warning.
- **Asynchronous saving with DCP** (PyTorch recipe) — https://docs.pytorch.org/tutorials/recipes/distributed_async_checkpoint_recipe.html
  The one-in-flight pattern, the separate process group and DefaultStager's staging/upload futures.
- **6x faster async checkpointing** (PyTorch blog, 2025) — https://pytorch.org/blog/6x-faster-async-checkpointing/
  The GIL problem at 1,856 GPUs and how process-based saving and plan caching fixed it.
- **NVIDIA Xid catalog** — https://docs.nvidia.com/deploy/xid-errors/analyzing-xid-catalog.html
  Every Xid with its immediate and investigatory action, including the NVLink 5 and recovery-action codes.
- **ByteRobust** (ByteDance, 2025) — https://arxiv.org/abs/2509.16293
  Production fault handling at 9,600 GPUs: warm standby sized at P99, hot updates, in-memory checkpoints, 97% ETTR.
- **torchft: 2,000 synthetic failures, no checkpoints** (PyTorch blog, 2025) — https://pytorch.org/blog/fault-tolerant-llama-training-with-2000-synthetic-failures-every-15-seconds-and-no-checkpoints-on-crusoe-l40s/
  Per-step fault tolerance across replica groups, the elastic alternative to stop-the-world restarts.
- **How GB300 NVL72 provides steady power for AI** (NVIDIA, 2025) — https://developer.nvidia.com/blog/how-new-gb300-nvl72-features-provide-steady-power-for-ai
  Energy storage, ramp limits and the power burner; links the NVIDIA/Microsoft/OpenAI power-stabilisation paper.

## Lesson 31 — Hardware-aware model design

- **AI Model Co-Design, part 1: hardware-friendly LLM design** (NVIDIA, 2026) — https://developer.nvidia.com/blog/ai-model-co-design-hardware-friendly-llm-design/
  Tile multiples (128/256/512), K and N sweeps, the memory-bound K = 512 example, width over depth.
- **AI Model Co-Design, part 2: attention** (NVIDIA, 2026) — https://developer.nvidia.com/blog/co-designing-ai-model-attention-for-fast-interactive-long-context-inference/
  Group size, head dimension, “Keep TP ≤ KH”, prefill versus decode costs.
- **The Case for Co-Designing Model Architectures with Hardware** (Anthony et al., ICPP 2024) — https://arxiv.org/abs/2401.14489
  The classic alignment rules and the GPT-3 2.7B reshape that ran 1.18× faster.
- **NVIDIA: Matrix Multiplication Background** — https://docs.nvidia.com/deeplearning/performance/dl-performance-matrix-multiplication/index.html
  Tile and wave quantization with worked numbers.
- **DeepSeek-V4 technical report** — https://arxiv.org/abs/2606.19348
  The C/B ≤ 2n balance point, hash routing in early layers, hyper-connections with a measured cost.
- **Insights into DeepSeek-V3: scaling challenges and reflections on hardware** (ISCA 2025) — https://arxiv.org/abs/2505.09343
  The best “model meets hardware” reflection: MLA KV sizes, MTP acceptance, interconnect-aware routing.
- **Towards Greater Leverage: scaling laws for efficient MoE** (Ling team) — https://arxiv.org/abs/2507.17702
  Efficiency leverage and the granularity optimum, with the FLOPs-versus-wall-clock caveat.
- **GLM-5 technical report** — https://arxiv.org/abs/2602.15763
  A lab reversing its own depth and head choices for EP communication and decode cost.
- **Kolibri-1 technical report** (Aleph Alpha, 2026) — https://aleph-alpha.com/downloads/tech-report.pdf
  §2.1 architecture, §2.1.4 sparsity versus decode, App. B.5 granularity and width ablations, B.7 recompute.
- **Model Training as Code (Savanna)** (Aleph Alpha, 2026) — https://aleph-alpha.com/en/blog/model-training-as-code/
  The PR-triggered end-to-end CI that cost gates would extend.

## Lesson 32 — RL, weight sync & multi-site

- **Kolibri: A Sovereign European Model on the Pareto Frontier** (Aleph Alpha tech report) — https://aleph-alpha.com/downloads/tech-report.pdf
  §3.2 (RL recipe and infrastructure), App. I.4 (FP8 QAT, staleness at scale), Tables 58–59, §4.1 (clusters, Kueue).
- **Weight transfer for RL post-training in under 2 seconds** (Perplexity) — https://www.perplexity.ai/hub/blog/weight-transfer-for-rl-post-training-in-under-2-seconds
  The all-ranks RDMA design Kolibri adopted: static schedule, on-the-fly fusion and quantisation, 1T in 1.3 s.
- **vLLM weight transfer docs** — https://docs.vllm.ai/en/latest/training/weight_transfer/
  The NCCL, IPC, nccl_m2n and sharded_rdt backends, pause modes and weight versions, with their failure semantics.
- **AReaL: fully asynchronous RL** — https://arxiv.org/abs/2505.24298
  The cleanest staleness-bound study: what η does with and without a decoupled loss.
- **R3: Rollout Routing Replay** — https://arxiv.org/abs/2510.11370
  How often MoE routing flips between inference and training, and what replaying it buys.
- **Unified FP8 for RL** (LMSYS / InfiXAI) — https://lmsys.org/blog/2025-11-25-fp8-rl/
  Evidence that the train/serve mismatch comes from quantisation, not kernels — the basis for fake-quant QAT.
- **DeepEP v1.2.1 README** — https://github.com/deepseek-ai/DeepEP/blob/v1.2.1/README.md
  Normal vs low-latency all-to-all kernels with measured latencies by EP size.
- **DiLoCo: Distributed Low-Communication Training** — https://arxiv.org/abs/2311.08105
  The algorithm and its ablations (H, outer optimizer, dropped syncs).
- **Streaming DiLoCo** — https://arxiv.org/abs/2501.18512
  Fragments, overlap and 4-bit outer gradients; the bandwidth-for-95%-utilisation comparison with DP.
- **StreamRL** — https://arxiv.org/abs/2504.15930
  Disaggregated RL across data centres: the concrete "when would you span sites" example.

## Lesson 33 — Kolibri-1 under the microscope

- **Kolibri-1 technical report** (Aleph Alpha, 2026) — https://aleph-alpha.com/downloads/tech-report.pdf
  The source. §2.1 architecture, §2.1.5 EQB/LEI, §2.1.6 mesh, §2.2 optimizer, App. B.7 FSDP2 knobs, Fig. 56–57 and Tables 34–35 on throughput and failures.
- **Kolibri-1 model card** (Hugging Face) — https://huggingface.co/Aleph-Alpha/Kolibri-1
  Exact parameter counts, the training table (steps, batch, GA, GPU-hours, FLOPs) and the FP8 release format.
- **Exact Quantile Balancing and load-error injection** (arXiv 2609.28053) — https://arxiv.org/abs/2609.28053
  The radix-select algorithm, the straight-through derivation and the MaxVio tables behind T7.
- **Scaling pre-training in practice** (Aleph Alpha efficiency blog) — https://aleph-alpha.com/en/blog/scaling-pre-training-in-practice-a-hierarchical-approach/
  The team's own method and MFU convention, and the 35.3% reference run.
- **Kolibri has landed** (launch blog) — https://aleph-alpha.com/en/blog/kolibri-has-landed-a-sovereign-open-weight-model/
  The 38 interruptions, dates, and the Kolibri Origin history.
- **Model training as code** (Savanna blog) — https://aleph-alpha.com/en/blog/model-training-as-code/
  How recipes, CI and provenance work in the team you would join.
- **Motif 3 technical report** (arXiv 2608.09119) — https://arxiv.org/abs/2608.09119
  The closest public B200 analogue: 384 experts, EP8 in a node, MXFP8 dispatch, bounded reduce-scatters, per-layer context parallelism.
- **TorchTitan** (GitHub) — https://github.com/pytorch/torchtitan
  The upstream of Kolibri's stack: FSDP2/EP mesh logic, FLOP counting, DeepEP custom ops, distributed Muon.
- **Aleph Alpha Scaling** (GitHub, archived) — https://github.com/Aleph-Alpha/scaling
  The in-house framework that came before, for the T12 trade-off discussion.
- **The Llama 3 Herd of Models** (arXiv 2407.21783, §3.3.4) — https://arxiv.org/abs/2407.21783
  The reliability baseline Kolibri's failure rate is compared against.

## Lesson 34 — Case studies

- **Kolibri-1 technical report** (Aleph Alpha) — https://aleph-alpha.com/downloads/tech-report.pdf
  The source for every official Kolibri number: architecture, mesh, batch sweep, failures (Table 34) and Savanna (Part 4).
- **Model training as code** (Aleph Alpha) — https://aleph-alpha.com/en/blog/model-training-as-code/
  How Savanna turns the recipe into code with per-PR end-to-end runs: the context for S6.
- **TorchTitan** (ICLR 2025) — https://arxiv.org/abs/2410.06511
  The framework Kolibri's fork descends from, with measured gains per technique.
- **Megatron-Bridge performance summary** (NVIDIA) — https://docs.nvidia.com/nemo/megatron-bridge/latest/performance-summary.html
  Reference throughput on B200 and GB300 for S8; read the forced-balance caveat.
- **The Llama 3 Herd of Models** (Meta) — https://arxiv.org/abs/2407.21783
  The canonical account of a 16k-GPU run: 4D parallelism, fp32 reductions, 466 interruptions in 54 days.
- **MegaScale** (ByteDance) — https://arxiv.org/abs/2402.15627
  Diagnosing and fixing MFU at 12,288 GPUs: stragglers, overlap, health checks. A model for S1 and S11.
- **Revisiting Reliability in Large-Scale ML Research Clusters** (Meta) — https://arxiv.org/abs/2410.21680
  Failure rates and MTTF versus job size: the arithmetic behind S3 and S7.
- **Understanding stragglers in large model training** (ByteDance) — https://arxiv.org/abs/2505.05713
  Where slowdowns really come from (mostly not bad machines) and what they cost.
- **Power Lines** — https://arxiv.org/abs/2505.13738
  How the best and critical batch sizes grow with data, for the batch decision in S3.
