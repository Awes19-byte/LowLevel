# T14 — Number formats (hands-on for Lesson 14)

Small, exact emulations of every training number format, plus the experiments the lesson quotes.
Everything runs on CPU in about 2 s; one test uses an FP8-capable GPU (Ada sm_89 or newer) if present.

| File | What it shows | Run |
|---|---|---|
| `formats.py` | FP32, TF32, BF16, FP16, E5M2, E4M3, E3M2, E2M3, E2M1 as (e, m, bias); round-to-nearest-even, stochastic and truncating quantizers; bit strings; the property table and "the same number in every format" | `python formats.py` |
| `block_scaling.py` | per-tensor FP8, MXFP8/MXFP6/MXFP4 (32-element blocks, E8M0 scale, OCP floor or round-up) and NVFP4 (16-element blocks, E4M3 scale + FP32 tensor scale) on 64 values with one outlier | `python block_scaling.py` |
| `updates.py` | a bf16 weight receiving tiny updates: round-to-nearest stalls, stochastic rounding and Kahan recover, fp32 master is exact; Kolibri-1 Muon update sizes vs bf16's half-ULP; many Muon steps stored in bf16 (RNE / SR / Kahan) vs an fp32 master | `python updates.py` (about 1-2 min: the 1,000-step drift run) |
| `loss_scaling.py` | FP16 gradient underflow with and without a loss scale; a dynamic loss scaler checked against `torch.amp.GradScaler` on CPU | `python loss_scaling.py` |
| `accumulation.py` | a toy 14-bit accumulator with and without promotion every 128 products, and a real cuBLAS FP8 GEMM measured with and without `use_fast_accum` | `python accumulation.py` |

Tests: from the project root, `python -m pytest Training/T14_formats -q` (21 tests, about 5 s).

## Expected output (torch 2.13, RTX 4080 Laptop)

- `formats.py`: E4M3 max 448 and 14.8 binades of normal range; BF16 254 binades but eps 2^-7. 70,000 becomes inf in FP16 and E5M2, 448 in E4M3 (torch saturates; even `inf` casts to 448).
- `block_scaling.py`: with a 100-sigma outlier, MXFP4 flushes 36 of 63 ordinary values to zero (its 32-value block) and NVFP4 flushes 20 (its 16-value block plus 5 elsewhere). With no outlier, NVFP4's ordinary RMS error is 9.4% vs 11.6% for MXFP4. MXFP8 with the OCP floor scale clips a block maximum of 500 to 448; rounding the scale up gives 512.
- `updates.py`: adding 1e-3 to 1.0 a thousand times gives 1.0 in bf16 (RNE), 2.0 with Kahan, 1.998 on average with stochastic rounding (std 0.088 across 1,000 weights; one run gave 1.906), 2.00005 in fp32. Kolibri's spectral Muon update is 4.5e-4 (expert up/gate) to 1e-3 (expert down, attention Q) relative to the weights, below bf16's smallest relative half-ULP 2^-9 = 1.95e-3. Stored in bf16, the 2^-12 decay changes 0% of the weights, and one Muon step changes only 10.5% (up/gate) and 22.6% (down, Q) of them, the smallest ones. The applied update then has cosine 0.39 and 0.62 with the intended one. Over many steps in a consistent direction, the error against an fp32 master (divided by the distance the master moved) is 0.93 / 0.92 / 0.95 for bf16 RNE after 10 / 100 / 1,000 steps, 0.83 / 0.26 / 0.072 with SR and 0.33 / 0.032 / 0.003 with Kahan.
- `loss_scaling.py`: FP16 maps 3e-8 to 5.96e-8 and 1e-9 to 0; with scale 2^16 all values survive; BF16 keeps them without scaling.
- `accumulation.py`: FP8 GEMM, positive inputs, M = N = 256. With fast accumulation the mean relative error is -1.85e-3 at K = 256, -1.37e-2 at 1,024, -6.6e-2 at 4,096, -9.6e-2 at 16,384 and -0.29 at 65,536. The default (promoting) path stays at -5.7e-4 for every K. A toy accumulator that truncates to 14 significant bits gives 1.96e-3 / 1.38e-2 / 6.65e-2 at K = 256 / 1,024 / 4,096, matching the fast path; with promotion every 128 products the toy gives 6.5-6.7e-4, close to cuBLAS's default path. Round-to-nearest in the toy would give only 2.7e-3 at K = 4,096: the hardware behaves like truncation.

Blackwell-only features (tcgen05 block-scaled MMA, `cvt.rs` stochastic rounding, TMEM accumulators) cannot run here.
The lesson labels its Blackwell code as sketches.
