# T27 — Long context, sequence packing and the data pipeline (hands-on)

Small, tested modules for Lesson 27 of the Training track.

| File | What it shows | Interview questions |
|---|---|---|
| `packing.py` | Splitting long documents, greedy first-fit and best-fit-decreasing (BFD) packing, a concat-and-chunk cut counter, packing statistics (fill, attention work with vs without a document mask, token-weighted document length), a packed-row builder (`input_ids`, pre-shifted `labels` with -100 at document ends and padding, `position_ids` that restart per document, `cu_seqlens`, `max_seqlen`), reference attention (packed + document mask vs per-document, optional sliding window, RoPE) and Kolibri-RL-style cost-aware bins (cost L + L²/κ, κ = 56,315). | L3, O3, L5, Q5, L6 |
| `sampler.py` | `GlobalShuffleSampler`: the global batch of step s is a pure function of (seed, s), identical for any DP size, resumable from `consumed_samples` that the training loop owns. `StagedBlend`: deterministic mixture with stage-dependent weights (Megatron's "greatest sampling error" rule) and O(1) state. `TimedIter`: per-step data-wait probe. | O1, O4, O5 |
| `tok_throughput.py` | Trains a byte-level BPE tokenizer (HF `tokenizers`) on local text and measures encode speed on 1 thread and on all threads. | O2 |
| `test_t27_*.py` | 16 tests (see below). | |

## Run

```bash
cd /home/o-mahfoudhi/PycharmProjects/LowLevel
/home/o-mahfoudhi/anaconda3/envs/Experiment/bin/python -m pytest Training/T27_packing -q    # 16 passed, ~10 s
/home/o-mahfoudhi/anaconda3/envs/Experiment/bin/python Training/T27_packing/packing.py
/home/o-mahfoudhi/anaconda3/envs/Experiment/bin/python Training/T27_packing/sampler.py
/home/o-mahfoudhi/anaconda3/envs/Experiment/bin/python Training/T27_packing/tok_throughput.py --mb 8
```
The GPU test (`varlen_attn`) skips without CUDA and uses a few MB of GPU memory. The tokenizer test skips if
`tokenizers` is not installed.

## What the tests check
- BFD on the eight-document example gives the optimal 4 rows (83.2% fill); concat-and-chunk cuts 3 of 8 documents.
- BFD on 20,000 log-normal documents lands within 2 rows of the ⌈Σl/L⌉ lower bound and never uses more rows than first-fit.
- Packed-row metadata: `cu_seqlens`, restarted positions, labels, and `cu_seqlens` recovered from position zeros (TorchTitan/Kolibri convention).
- Packed attention with a document mask equals per-document attention in fp64 (max error < 1e-12), for outputs **and** gradients, with and without a sliding window.
- With RoPE plus a mask, resetting positions changes nothing; removing the mask changes every later document (negative control).
- Mask saving equals Σ l(l+1)/2 over documents vs over the row.
- Kolibri-RL cost-aware bins reproduce the worked example (costs 910k vs 658k, ratio 1.38).
- GPU: `torch.nn.attention.varlen.varlen_attn` with `window_size=(-1, 0)` matches per-document attention in bf16; the default `(-1, -1)` is **not** causal.
- Sampler: identical global batches for DP = 1, 2, 4, 8 (also across an epoch boundary); no repeats within an epoch; exact resume at step 130; elastic resume from DP 4 to DP 2.
- A `DataLoader` with 2 workers has pulled more indices from the sampler than the trainer consumed (why the trainer must own `consumed_samples`).
- `StagedBlend`: Megatron's documented [0, 1, 2, 0] order for weights (½, ¼, ¼); realised counts within ±1 of the weights in each stage; exact resume; changing a future stage's weights leaves past draws unchanged.
- `TimedIter` sees a ~20 ms wait per step with a synchronous loader and almost none with 2 prefetching workers.

## Expected output (PyTorch 2.13.0+cu130, RTX 4080 Laptop, i9-13900HX)

```
$ python Training/T27_packing/packing.py
docs [120, 300, 450, 600, 800, 1000, 1500, 2048] row 2048 lower bound rows 4
pad each doc:   rows 8 efficiency 41.6%
concat+chunk:   rows 4 documents cut 3
greedy (FF)     rows 4  efficiency 83.2%  rows=[[120, 300, 450, 600], [800, 1000], [1500], [2048]]  doc-mask work 73.9% of unmasked
BFD             rows 4  efficiency 83.2%  rows=[[2048], [1500, 450], [1000, 800, 120], [600, 300]]  doc-mask work 70.1% of unmasked
cu_seqlens [0, 4, 10, 12] position_ids [0, 1, 2, 3, 0, 1, 2, 3, 4, 5, 0, 1]
labels [12, 13, 0, -100, 22, 23, 24, 25, 0, -100, 0, -100]
rank 0: [([200], 910)]
rank 1: [([120, 60, 40, 30, 20, 10, 5], 658)]

$ python Training/T27_packing/sampler.py
same global order for DP=1 and DP=8 over 300 steps: True
stage 1 counts [420 120  60] stage 2 counts [160 120 120]

$ python Training/T27_packing/tok_throughput.py --mb 8
  1 thread(s):   1.69 MB/s   0.47 M tokens/s  (3.59 B/token, 4.0 MB encoded)
 32 thread(s):  10.04 MB/s   2.80 M tokens/s  (3.59 B/token, 4.0 MB encoded)
Kolibri node demand: 8 GPUs x 16.5k tok/s = 0.132 M tokens/s
```
Tokenizer numbers depend on the CPU, the text (Python stdlib sources here, code-heavy) and host load; Kolibri's own
tokenizer is a 128k UniBPE, not this 32k BPE. The point survives the caveats: one core outruns a node's demand.
