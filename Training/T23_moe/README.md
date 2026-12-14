# T23 — Mixture-of-Experts systems: hands-on

Small, tested reference implementations of the pieces an MoE training stack is made of.
They run on CPU (fp32) and, where a GPU is present, on CUDA in bf16 with `torch.nn.functional.grouped_mm`
(PyTorch ≥ 2.10, SM ≥ 80; tested with torch 2.13 on an RTX 4080 Laptop, sm_89).

| File | What it shows | Interview questions |
|---|---|---|
| `moe_layer.py` | Sigmoid top-k router with a **selection-only** balancing bias; permutation by `argsort` + `bincount`/`cumsum` offsets that never leave the device; naive per-expert loop vs padded `bmm` vs `F.grouped_mm`; the router probability folded into the activation (Megatron's "memory-efficient permutation"); deterministic combine (fixed-order sum, no atomics); deterministic top-k tie-break; shared expert; the DeepSeek sign-update balancer and MaxVio | H1, H2, H9, H10, R2, C3 |
| `router_capacity.py` | Capacity `C = ceil(CF·T·k/E)`, position-in-expert by cumsum over one-hot assignments (GShard priority: first choices first), drop mask, static `[E, C, d]` buffers vs dropless | H3, R14 |
| `eqb.py` | Exact global BF16 quantile with a two-pass 8-bit radix select over order-preserving keys and two all-reduces of 256·E counts — the idea behind Kolibri's Exact Quantile Balancing | H4, H5 |
| `ep_dispatch.py` | Expert parallelism with plain collectives on 4 CPU ranks (gloo): count all-to-all, the host sync for split sizes, dispatch, local grouped experts, combine; the per-destination dedup formula | G12, A15, C3 |

## Run

```bash
cd /home/o-mahfoudhi/PycharmProjects/LowLevel
/home/o-mahfoudhi/anaconda3/envs/Experiment/bin/python -m pytest Training/T23_moe -q     # 22 tests, ~5 s
cd Training/T23_moe
/home/o-mahfoudhi/anaconda3/envs/Experiment/bin/python moe_layer.py
/home/o-mahfoudhi/anaconda3/envs/Experiment/bin/python router_capacity.py
/home/o-mahfoudhi/anaconda3/envs/Experiment/bin/python eqb.py
/home/o-mahfoudhi/anaconda3/envs/Experiment/bin/python ep_dispatch.py
```

## Expected output (RTX 4080 Laptop; numbers vary slightly by machine)

```
moe_layer.py       device=cuda dtype=torch.bfloat16  tokens/expert min/mean/max = 319/384/453  MaxVio=0.18
                   loop vs grouped max |diff| = 0.00e+00  (copies conserved: 24576 == 24576)
                   loop    : ~3.0 ms per forward (64 experts, top-6)
                   grouped : ~1.1 ms per forward (64 experts, top-6)
router_capacity.py skew 0.00 (MaxVio 0.12):  CF 1.0 dropped 2.2% padding 2.2% | CF 1.25 dropped 0.0% padding 20.0% | CF 2.0 dropped 0.0% padding 50.0%
                   skew 0.25 (MaxVio 2.40):  CF 1.0 dropped 19.8%            | CF 1.25 dropped 11.9%             | CF 2.0 dropped 3.0%
                   skew 0.50 (MaxVio 6.45):  CF 1.0 dropped 36.7%            | CF 1.25 dropped 29.5%             | CF 2.0 dropped 17.5%
eqb.py             target load 512; MaxVio before 12.89, after one EQB update 0.32
                   communication for Kolibri (E=384): 768 KiB per layer, 37.5 MiB per optimizer step
ep_dispatch.py     rank r: max |EP - single-process| = 0 (to fp32 rounding); distinct destination GPUs per token ≈ 2.82
                   Kolibri E=384, EP8, top-6: 4.43 distinct GPUs, 3.88 remote copies per token (naive: 5.25)
```

What to notice:
- Even a perfectly balanced router drops ~2% of copies at CF = 1.0 (sampling noise around 256 rows per expert);
  skewed routing drops 20–37% at CF 1.0–1.25, while padding (computed-but-empty rows) grows with CF.
- The grouped path is ~2.7× faster than the Python loop already at 64 small experts; the loop also calls
  `counts.tolist()`, a host sync that a production kernel must avoid.
- The EP result equals the single-process MoE exactly: EP changes *where* experts run, not the math.

## Not covered here (needs Hopper/Blackwell or multi-GPU NVLink)
DeepEP/HybridEP kernels, FP8/MXFP8 dispatch, CUTLASS persistent grouped GEMM schedulers, CUDA-graph capture of a
static-capacity layer, NCCL all-to-all timing. The lesson marks those snippets as sketches.
