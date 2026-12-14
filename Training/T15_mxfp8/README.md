# T15 — MXFP8 / NVFP4 reference quantisers (Lesson 15)

A small "golden model" of the low-precision training formats, written in plain PyTorch so it
runs on any CPU or GPU. Blackwell does the same arithmetic in hardware (tcgen05 block-scaled MMA);
you would test a real kernel against functions like these.

| File | What it contains |
|---|---|
| `mxfp8.py` | MXFP8 quantise/dequantise along any axis (1x32 blocks, E8M0 scale, `rceil`, OCP `floor` or naive `truncate` rounding); emulated MXFP8 GEMM; row-wise to column-wise re-quantisation; per-tensor FP8 with a Transformer-Engine-style `DelayedScaler`; E2M1 rounding (nearest-even or stochastic); NVFP4 (1x16 or 2-D 16x16) and MXFP4; random Hadamard transform; FP8 128x128 fake quantisation with a straight-through estimator (QAT); `quant_health()` per-tensor monitoring counters (relative error, flushed-to-zero, subnormal and clipped fractions). |
| `demo.py` | Prints every number Lesson 15 quotes. `--gpu` also runs a real FP8 tensor-core GEMM (`torch.nn.functional.scaled_mm`, tensor-wise scales) on an sm_89+ GPU and compares it with the emulation. |
| `test_t15_mxfp8.py` | 17 tests, about 4 s in total (one needs an FP8-capable GPU, sm_89+). |

## Run

```bash
cd /home/o-mahfoudhi/PycharmProjects/LowLevel
/home/o-mahfoudhi/anaconda3/envs/Experiment/bin/python -m pytest Training/T15_mxfp8 -q
cd Training/T15_mxfp8 && /home/o-mahfoudhi/anaconda3/envs/Experiment/bin/python demo.py --gpu
```

## Expected output (torch 2.13, RTX 4080 Laptop; CPU parts are deterministic)

```
1) floor: 500 -> 448 (-10.4%); rceil: 500 -> 512 (+2.4%); floor clips the max of ~19% of blocks
2) gradient-like tensor: MX E4M3 rel err 0.027 vs MX E5M2 0.052; per-tensor E4M3 flushes ~8% to zero
3) per-token error of Y = X W^T: FP8 per-tensor worst token 72%, MXFP8 worst token 6%, BF16 0.4%
4) column-wise copy re-quantised from the row-wise FP8 copy: identical for E4M3 (0.00-0.06% of
   elements differ); FP4 differs on 5% of elements and the error grows
5) 16-value blocks with a 9.0 outlier: MXFP4 0.153, NVFP4 0.086, NVFP4+RHT 0.100 relative error;
   values flushed to zero 36% / 27% / 1%. Stochastic rounding of 0.2 averages 0.199; nearest gives 0.
6) delayed scaling (history 16): the step-150 outlier (40) is clipped to 4.95, then the scale stays
   about 10x too small for 16 steps
7) real FP8 GEMM vs emulation: ~1e-4 relative difference
```

## What to notice

* **Round the scale up.** OCP's floor rule clips the block max for about one block in five
  (`log2(2/1.75) = 19.3%` if block maxima are spread evenly in log scale). RCEIL never clips and
  wastes at most one binade at the bottom of the block.
* **E4M3 for gradients too.** Inside a 32-value block the scale has already absorbed the range,
  so E5M2's extra exponent bit buys nothing and its missing mantissa bit doubles the error.
* **Transposes.** A row-wise copy has one scale per (row, 32-column block). Wgrad needs one scale
  per 32 consecutive *rows*; `distinct_scales_per_column_group` shows that up to 32 scales feed one
  such group, so the copy must be re-quantised. For E4M3 with power-of-two scales, re-quantising
  from the row-wise FP8 copy gives the same values as re-quantising from BF16, except for elements in
  E4M3's subnormal range. For FP4 it does not.
* **RHT is not a free MSE win.** In item 5 the random Hadamard transform removes almost all
  flushed-to-zero values but slightly *raises* the relative error of an outlier block. NVIDIA's
  NVFP4 recipe uses it on Wgrad inputs because it helped training loss at 12B scale; 2026 papers
  (UFP4, UE5M3 scales, MXFP4 on MI355X) question it. Treat it as an empirical choice you ablate.

Hardware notes: the emulation reproduces formats and rounding, not speed. MXFP8/NVFP4 tensor cores
need Blackwell (sm_100); this laptop (sm_89) has only per-tensor/row-wise FP8 GEMMs.
