# FlashAttention in CUDA: build and profiling guide

This guide covers five things for this machine (RTX 4080 Laptop GPU, Ubuntu 24.04):

- what each kernel computes: inputs, outputs and equations (section 0)
- how to build the kernels
- which versions to write, and in what order
- how to check that they are correct
- how to profile them after every change

The setup, build, `nsys` and `ncu` commands were all run on this laptop on 2026-11-27. `env.sh`, `build.py`, `bench.py`, `test_flash.py`, `csrc/v1_naive.cu`, `csrc/v2_fused.cu`, `csrc/v3_mma.cu` and `csrc/v8_unified.cu` exist and pass the tests. v8_unified is one kernel with every idea of v4 to v8 (section 0.6), so v4 to v7 have no file of their own.

---

## 0. What the kernels compute

v1 to v7 all compute the same function; they differ only in how they move data and which hardware units do the math. v8 computes the same attention for decode, with a different input layout. Use this section to know what a kernel must output. `reference()` in `bench.py` is the same math in PyTorch, in FP32.

### 0.1 The contract shared by v1 to v7

Every version exposes `forward(q, k, v, causal) -> o`:

| Argument | Shape | Type | Meaning |
|---|---|---|---|
| `q` | [B, H, N, d] | fp16, contiguous | one query vector per token and head |
| `k` | [B, H, N, d] | fp16, contiguous | one key vector per token and head |
| `v` | [B, H, N, d] | fp16, contiguous | one value vector per token and head |
| `causal` | scalar | bool | if true, token i ignores every token j > i |
| `o` (returned) | [B, H, N, d] | fp16 | one output vector per token and head |

B is the batch size, H the number of heads, N the sequence length, d the head dimension (64 or 128). Each (b, h) pair is an independent problem. Below, Q, K, V and O are the N × d matrices of one pair, and Q_i is row i:

```
scale = 1 / √d

S_ij = scale · Σ_c Q_ic · K_jc        scores, N × N: how well query i matches key j
S_ij = −∞   if causal and j > i       the mask

m_i  = max_j S_ij                     row maximum
ℓ_i  = Σ_j exp(S_ij − m_i)            row sum
P_ij = exp(S_ij − m_i) / ℓ_i          softmax: row i of P is ≥ 0 and sums to 1

O_i  = Σ_j P_ij · V_j                 output, N × d: a weighted average of the value rows
```

- **Subtracting m_i** doesn't change P (it cancels between numerator and denominator), but keeps `exp` from overflowing.
- **Masked entries** become exp(−∞) = 0. Row i always keeps j = i, so ℓ_i > 0.
- **Precision:** accumulate and do the softmax in FP32; round to fp16 once, when writing O.

What one call costs:

| Quantity | Formula | At B=1, H=16, N=4096, d=128 |
|---|---|---|
| FLOPs | 2N²d for QKᵀ + 2N²d for PV = 4·B·H·N²·d, about half when causal | 137 GFLOP |
| q, k, v and o | 4 × B·H·N·d × 2 bytes | 64 MiB (16 MiB each) |
| S, if stored in FP32 | B·H·N² × 4 bytes | 1 GiB |

The last row is what this project is about: v1 stores S, and every later version avoids it.

### 0.2 v1_naive: three kernels, S stored in HBM

```
q, k ──scores──▶ S [B,H,N,N] fp32 ──softmax, in place──▶ P (same buffer) ──pv, with v──▶ o
```

v1 also takes bf16, fp8 e4m3 and fp8 e5m2 inputs (q, k and v all the same type). `scores` and `pv` are templates on the input type, and every load converts to FP32, so the math is the same for every type. o has the input's type, except for fp8 inputs, where it's fp16. fp8 is no faster than fp16 here: v1 is limited by the number of load requests, not by bytes.

`forward` allocates S with `torch::empty` (no initialization), then launches:

| Kernel | Input → output | Computes | Parallelism |
|---|---|---|---|
| `myfa_v1_scores_kernel` | q, k → S | S_ij = scale · Σ_c Q_ic K_jc, or −∞ where masked | one thread per (i, j), each a d-long dot product. Grid (⌈N/16⌉, ⌈N/16⌉, B·H), block 16 × 16 |
| `myfa_v1_softmax_kernel` | S → P, in place | m_i, then ℓ_i, then P_ij. It reads the row three times and writes it once | one block of 256 threads per row; each thread takes every 256th element, and `block_reduce` combines them. Grid (N, B·H) |
| `myfa_v1_pv_kernel` | P, v → o | O_ic = Σ_{j < j_end} P_ij V_jc, with j_end = i + 1 if causal, else N | one thread per (i, c), each an N-long dot product. Grid (⌈d/32⌉, ⌈N/8⌉, B·H), block 32 × 8 |

### 0.3 v2_fused: one kernel, online softmax

Same arguments and output as 0.1. One kernel, `myfa_v2_kernel`, and S never exists in global memory.

**The difficulty.** Softmax needs the max and the sum of a whole row before any P_ij is known. A kernel that doesn't store S sees each row one tile of keys at a time. Online softmax keeps running values and corrects them whenever the max grows.

**The layout.** Each block owns Br query rows of one (b, h), for example Br = 64; grid (⌈N/Br⌉, H, B). For each of its rows it keeps:
- m, the running max, starting at −∞
- ℓ, the running sum, starting at 0
- Õ, the unnormalized output (d floats), starting at 0

The block walks the keys in tiles of Bc rows (for example Bc = 64), loading K_t and V_t into shared memory:

```
for each key tile t:
    S_t   = scale · Q_block · K_tᵀ         Br × Bc, in registers or shared memory only
            −∞ where causal and j > i, and where j ≥ N
    m_new = max(m, rowmax(S_t))
    α     = exp(m − m_new)                 how much the earlier terms must shrink
    P̃_t   = exp(S_t − m_new)               Br × Bc, not yet divided by the sum
    ℓ     = α · ℓ + rowsum(P̃_t)
    Õ     = α · Õ + P̃_t · V_t
    m     = m_new
O_block = Õ / ℓ, rounded to fp16
```

**Why it gives the same O as v1.**
- After any number of tiles, ℓ = Σ exp(S_ij − m) and Õ = Σ exp(S_ij − m) · V_j over the keys seen so far.
- When the max rises from m to m_new, every existing term needs the factor exp(m − m_new) = α. That's exactly the update.
- After the last tile, m is the true row max, so Õ / ℓ = Σ_j P_ij V_j.

**Memory traffic.** Q is read once and O written once. K and V are read once per query tile (⌈N/Br⌉ times, mostly served from L2). Nothing is N × N.

**Two edge cases to get right:**
- **Padding.** In the last query tile, rows i ≥ N must not be written. In the last key tile, keys j ≥ N must be masked to −∞.
- **A row that has seen only masked keys** has m = m_new = −∞, so α = exp(−∞ + ∞) = NaN. Walking the key tiles from j = 0 upward avoids it, because every row can see key 0. v6 (tile skipping) and v8 (splits) can reach that state and must guard it.

**Optional extra output.** The log-sum-exp L_i = m_i + log ℓ_i, shape [B, H, N], FP32. The forward doesn't need it, but a backward pass does, and v8's merge uses the same quantity.

**See it animated:** `Problem/docs/v2_online_softmax.html` steps through one block of v2 with real numbers: the tile loads chunk by chunk, S then P, the half-warp shuffles, the running max and α, and the thread's `acc` registers.

**As implemented in `csrc/v2_fused.cu`:**
- **Tiles and grid.** Br = Bc = 64. Grid (⌈N/64⌉, B·H), 16 × 16 threads per block, one kernel `myfa_v2_kernel`. Head dimension 64 or 128.
- **Who computes what.**
  - Thread (tx, ty) owns S and P entries at rows ty + 16r and key columns tx + 16c (r, c < 4).
  - It owns O at the same 4 rows, for d/16 consecutive columns.
  - The 16 threads of a row are one half-warp, so the row max and row sum are 4 shuffles each.
  - P goes through shared memory, because a thread's O needs the P entries its 15 neighbours computed.
- **Types.** As v1: fp16, bf16, fp8 e4m3 and e5m2. Q, K and V tiles stay in the **input type** in shared memory and are read 16 bytes at a time, then converted to FP32 in pairs. All math is FP32; o is fp16 for fp8 inputs.
- **Shared memory per block:**

  | Input type and head dim | Shared memory | Blocks per SM | Registers per thread |
  |---|---|---|---|
  | fp16 or bf16, d=128 | 71 KiB | 1 | 150 |
  | fp16 or bf16, d=64 | 47 KiB | 2 | 112 |
  | fp8, d=128 | 47 KiB | 2 | 128 |
  | fp8, d=64 | 35 KiB | 2 | 128 |

  The register target comes from the shared-memory size: `__launch_bounds__(256, blocks per SM)`. Capping fp16 d=128 at 128 registers spilled, and gained nothing, since only one block fits anyway.
- **Bank conflicts.** Rows of Q, K and V are padded by 16 bytes (`kPadBytes`), and rows of P by 16 floats, so the shared-memory reads and writes are conflict-free. Set `kPadBytes = 0` to see up to 8-way conflicts in `ncu`; v5 replaces padding with a swizzle.
- **Left out on purpose,** so each later version has a measurable effect:
  - tensor cores (v3)
  - loading the next tile while computing (v4)
  - swizzle (v5)
  - **skipping fully masked tiles: v2's causal time ≈ its non-causal time** (v6)
  - `exp2f` (v7)

### 0.4 v3 to v7: same math as v2, different mechanics

| Version | What changes | Effect on the result |
|---|---|---|
| **v3_mma** | Both matmuls (Q·K_tᵀ and P̃_t·V_t) run on tensor cores with `mma.sync.m16n8k16`: D (16×8, FP32) = A (16×16, fp16) · B (16×8, fp16) + C (16×8, FP32). P̃_t is rounded to fp16 and used directly from registers as the A operand of the second mma | P̃ is rounded to fp16 (bf16 for bf16 inputs), as in SDPA; the error stays within the test rule. fp8 inputs: S from the fp8 tensor cores is slightly less precise (below) |
| **v4_pipeline** | `cp.async` loads K_{t+1} and V_{t+1} into a second shared-memory buffer while tile t is computed | None |
| **v5_swizzle** | The shared-memory address of each 16-byte chunk becomes chunk XOR (row mod 8), so the 8 rows one `ldmatrix` reads fall in different banks | None |
| **v6_causal** | For a query tile [i0, i0+Br) and a key tile [j0, j0+Bc): skip the tile if j0 > i0 + Br − 1 (fully masked); apply the mask only on tiles that cross the diagonal | None; about half the tiles are skipped |
| **v7_tuned** | Templates on d and the tile sizes. Since exp(x) = 2^(x · log₂e), fold log₂e into the scale: S' = (scale · log₂e) · QKᵀ, then P̃ = exp2(S' − m') | Same values, up to rounding. `exp2f` maps almost directly to the hardware's base-2 exponential; `expf` needs extra instructions |

**As implemented in `csrc/v3_mma.cu`:**
- **Tiles and grid.** As v2: Br = Bc = 64, grid (⌈N/64⌉, B·H), head dimension 64 or 128, one kernel `myfa_v3_kernel`. But a block is **4 warps (128 threads)**, and each warp owns 16 query rows for the whole kernel: their Q fragments, S, P, m, ℓ and O accumulators never leave that warp's registers.
- **The instruction.** `mma.sync.m16n8kK` multiplies A (16 × K) by B (K × 8) into a 16 × 8 FP32 accumulator, shared by the 32 threads of a warp. Lane = 4g + c holds rows g and g + 8, columns 2c and 2c + 1 of each accumulator tile. One instruction always consumes **32 bytes along K**: K = 16 for fp16/bf16, K = 32 for fp8. So the Q·Kᵀ loop and its `ldmatrix` addresses are the same for every input type.
- **Per warp and key tile:**
  - S (16 × 64) is 8 accumulator tiles; Q·Kᵀ is d·bytes/32 steps of 8 mma each. One `ldmatrix.x4` gives the K fragments of two tiles.
  - Row max: 16 values per thread, then 2 shuffles inside the quad (the 4 lanes with the same g). ℓ is kept per thread and summed over the quad once, at the end.
  - **P stays in registers.** Two neighbouring S tiles, rounded to 16 bits, have exactly the layout of one A fragment of the next mma. v2 passed P through 20 KiB of shared memory and an extra `__syncthreads()`; v3 needs neither.
  - P·V: 4 steps of 16 keys. `ldmatrix.x4.trans` transposes the row-major V tile into B fragments on the way out of shared memory.
- **Q in registers.** The Q tile goes through shared memory once; each warp then keeps its fragments in registers (32 registers for fp16, d=128). K_s reuses Q_s's space, so shared memory is K + V only.
- **Types:**

  | Input | Q·Kᵀ (SASS) | P·V (SASS) | P | o |
  |---|---|---|---|---|
  | fp16 | `HMMA.16816.F32` | `HMMA.16816.F32` | fp16 | fp16 |
  | bf16 | `HMMA.16816.F32.BF16` | `HMMA.16816.F32.BF16` | bf16 | bf16 |
  | fp8 e4m3 / e5m2 | `QMMA.16832.F32.E4M3.E4M3` / `.E5M2` | `HMMA.16816.F32` | fp16 | fp16 |

  For fp8, Q and K stay fp8 all the way to the tensor cores (the fp8 instruction does twice the work of the fp16 one in the same time). V is widened to fp16 (exactly) as it is copied to shared memory, because `ldmatrix.trans` handles only 16-bit values and P stays fp16.
- **fp8 accuracy, measured (2026-11-28).**
  - **The fp8 tensor cores don't keep full FP32 precision while accumulating**, even though the instruction says `.f32`. S = q·kᵀ for 1024 keys, d=128, |S| up to 57: max error 2.4e-2 on the fp8 tensor cores (cuBLASLt's `torch._scaled_mm` gives the same), 0 on the fp16 tensor cores with the same values widened to fp16. That's about 2⁻¹² relative.
  - So v3's fp8 error is 1.3–3× v2's: up to 1.4e-3, within `--check`'s 1e-2. The same values widened to fp16 and run through v3's fp16 path give v2's error, so rounding P to fp16 adds almost nothing.
  - **P in fp8** (FlashAttention-3 style, so P·V could run on fp8 tensor cores too): 7e-3 error non-causal, 4–5e-2 causal (N=1000, emulated in PyTorch). That fails the 1e-2 limit, which is why P·V stays fp16.
  - To reproduce the S measurement: `torch._scaled_mm(a, b.t(), scale_a=one, scale_b=one, out_dtype=torch.float32)` with a, b fp8 [1024, d] and `one = torch.ones((), device="cuda")`, against `a.double() @ b.double().t()`.
- **Shared memory and registers** (0 spills everywhere):

  | Input type and head dim | Shared memory | Registers per thread | Blocks per SM | Warps per SM |
  |---|---|---|---|---|
  | fp16 or bf16, d=128 | 34 KiB | 228 | 2 | 8 |
  | fp16 or bf16, d=64 | 18 KiB | 128 | 4 | 16 |
  | fp8, d=128 | 26 KiB | 168 | 3 | 12 |
  | fp8, d=64 | 14 KiB | 127 | 4 | 16 |

  The register target in `__launch_bounds__` comes from the shared-memory size, capped at 4 blocks so it never drops below 128 registers.
- **First timing** (N=4096, B=1, H=16, d=128, fp16, 2026-11-28):

  | | v2 | v3 |
  |---|---|---|
  | non-causal | 14.5 TFLOPS, 22.6% of SDPA | 52.4 TFLOPS, 81.5% of SDPA |
  | causal | 7.4 TFLOPS, 12.5% of SDPA | 26.6 TFLOPS, 45.2% of SDPA |

  fp8 e4m3 non-causal: 1.79 ms, against 2.63 ms for fp16.
- **Left out on purpose:**
  - loading the next tile while computing (v4)
  - swizzle (v5; the 16-byte padding already makes every `ldmatrix` conflict-free)
  - skipping fully masked tiles (v6): causal still computes every tile
  - `exp2f` (v7)
  - O is written 4 bytes per thread per store; FlashAttention-2 stages O through shared memory to write 16 bytes at a time

### 0.5 v8_decode: same attention, decode inputs

Decode generates one token per sequence per step. So there is one query per sequence, and no causal mask: the new token sees its whole context. K and V come from a paged cache, as in SGLang.

| Argument | Shape | Type | Meaning |
|---|---|---|---|
| `q` | [B, Hq, d] | fp16 | queries of the new token of each sequence |
| `k_cache`, `v_cache` | [num_pages, page_size, Hkv, d] | fp16 (v8_unified: fp8 e4m3 only, like its q; section 0.6) | one pool of pages shared by all sequences |
| `block_table` | [B, max_pages] | int32 | page ids of sequence b, in token order (SGLang's `req_to_token` is this with page_size = 1) |
| `seq_lens` | [B] | int32 | L_b, the number of cached tokens of sequence b |
| `o` (returned) | [B, Hq, d] | fp16 | |

Hq = G · Hkv: each group of G query heads shares one KV head (grouped-query attention). For sequence b and query head h, the KV head is g = h / G (integer division):

```
token t (0 ≤ t < L_b) is stored at    page = block_table[b, t / page_size],   slot = t mod page_size

s_t     = scale · Σ_c q[b, h, c] · k_cache[page, slot, g, c]
o[b, h] = Σ_t softmax(s)_t · v_cache[page, slot, g]
```

Split-KV works in two steps. The usual design (FlashDecoding, FlashAttention-2) runs them as two kernels; v8_unified runs both in one (section 0.6).

1. **Split.** Cut each sequence's L_b tokens into `num_splits` chunks, so that B × Hkv × num_splits blocks fill the 58 SMs. Each block runs v2's online softmax over its chunk, for all G query heads of its group (so K and V are read once per group). It writes:
   - o_s, FP32: the chunk's output, already divided by its own ℓ_s
   - lse_s = m_s + log ℓ_s, FP32. An empty chunk writes −∞.
2. **Merge.** Combine the chunks of each (b, h):
   ```
   M       = max_s lse_s
   w_s     = exp(lse_s − M) / Σ_s' exp(lse_s' − M)
   o[b, h] = Σ_s w_s · o_s,   rounded to fp16
   ```
   This is exact. exp(lse_s) = Σ_{t in chunk s} exp(s_t), so w_s is the share of the row's total softmax mass that falls in chunk s.

**Measure it in GB/s:** bytes of K and V read (2 × Σ_b L_b × Hkv × d × 2 bytes), divided by the time.

**Testing it.** Decode has its own entry point, `decode(...)`, next to `forward(q, k, v, causal)`. `test_flash.py` runs its decode tests on every version that has one, and `bench.py --decode` times it (section 7). The reference, `decode_attention()` in `bench.py`:
1. Gather K and V through `block_table` into contiguous [L_b, Hkv, d] tensors.
2. Repeat each KV head G times.
3. Apply 0.1 with a single query row and no mask.

### 0.6 v8_unified: every idea of v4 to v8 in one kernel

`csrc/v8_unified.cu` has one kernel, `myfa_v8_kernel`, and two entry points that launch it:

| Entry point | Inputs | Output |
|---|---|---|
| `forward(q, k, v, causal)` | q [B, Hq, N, d]; k, v [B, Hkv, N, d], Hkv dividing Hq. **fp8 e4m3 only** | o [B, Hq, N, d], fp16 |
| `decode(q, k_cache, v_cache, block_table, seq_lens, num_splits=0, k_scale=1, v_scale=1, q_scale=1)` | q [B, Hq, d] (or [B, Hq, Nq, d]: the last Nq tokens of each sequence, causal); cache laid out as in 0.5; **q and the cache fp8 e4m3 only**, with per-tensor scales | o, q's shape, fp16 |

**fp8 e4m3 is v8_unified's only input type** (since 2026-11-28): fp16, bf16, fp32 and e5m2 are rejected with an error that says so. The module declares it (`INPUT_DTYPE = "fp8_e4m3"`), so `bench.py` and `test_flash.py` give it fp8 inputs on their own. The fp16 and bf16 paths, and the path for a 16-bit q with an fp8 cache, are gone from the code. The tile sweep and the overlap measurements below were made while they existed; they say which configuration was chosen and why.

It starts from v3 (tensor cores, P in registers, 4 warps of 16 query rows) and adds the ideas below.

**See it animated:** `Problem/docs/v2_online_softmax.html`, tab "v3 → v8" (or open it with `#v8` at the end of the URL). It has one animated section per idea: the fragments that let P stay in registers, the cp.async timeline, swizzle versus padding, causal tile skipping and launch order, exp2, the paged gather, the split merge with real numbers, and the fp8 byte-pair transpose.

| Idea | How it's done in v8_unified |
|---|---|
| **v4: cp.async pipeline** | Tiles go global → shared memory with `cp.async`, without passing through registers, into one K and one V buffer. K_{t+1} is copied while P·V_{t−1} runs, and V_t while S_{t+1} and the softmax of S_t run. A warp waits for a tile only right before reading it |
| **v4+: overlap inside each warp** | FlashAttention-3's intra-warpgroup idea, done with `mma.sync`: S is computed one tile ahead. The mma of S_{t+1} = Q·K_{t+1}ᵀ are interleaved with slices 0–4 of the softmax of S_t (max, exponentials, sums); slices 5–7 (ℓ, O *= α) stay next to P·V, where ptxas already interleaves them. Costs a second S in registers (about 32) |
| **v5: swizzle** | No padding. 16-byte chunk c of row r is stored at position c XOR (r mod 8); rows of 64 bytes (fp8, d=64) use (r / 2) mod 4. The 8 rows one `ldmatrix` reads land in 8 different bank groups, and a tile is 1/17 smaller than v3's (fp16, d=128) |
| **v6: causal** | Key tiles that every row of the block masks are never loaded. The mask is computed only on tiles that contain a masked entry (`needs_mask`). Query tiles are launched longest first (tile i sees i + 1 key tiles) |
| **v7: exp2, tuning** | exp(scale·(x − m)) = 2^(x·c − m·c) with c = scale·log₂e: one FFMA and one `MUFU.EX2` per entry, and the row max is taken on raw scores. Tile sizes and register targets come from a sweep (below) |
| **v8: GQA** | The G query heads that share a KV head are rows of the same block (row = token·G + head in group), so each K/V tile is loaded once for all G heads. For decode, a block's rows are just the G heads; warps without rows skip the math but still help copy |
| **v8: paged cache** | Key j is row `block_table[b][j / page_size]·page_size + j mod page_size` of the cache. The page ids of tile t+1 are fetched while tile t is computed, so the cp.async that needs them doesn't wait |
| **v8: split-KV, merged in the same kernel** | Grid (query tiles, B·Hkv, num_splits); `num_splits` from FlashAttention-2's heuristic (split only if the blocks fill less than 80% of the GPU's block slots). Each split writes its normalized partial O and its log-sum-exp (base 2). Then each block increments an atomic counter for its query tile; **the block that brings it to num_splits merges all splits** (0.5's formula) and resets the counter to 0 |
| **fp8 e4m3 everywhere** | q, K and V are fp8 e4m3: half the bytes of fp16 (decode is limited by bytes), and Q·Kᵀ runs on the fp8 tensor cores. In decode, `q_scale` and `k_scale` are folded into the softmax scale, and `v_scale` is applied to O at the end |

**One key tile, as the code runs it:**

```
prologue:  cp.async Q and K_0 → wait → each warp copies its Q fragments to registers
           S_0 = Q·K_0ᵀ → __syncthreads → cp.async K_1
for each key tile t of this block's split:
    wait + __syncthreads                K_{t+1} has landed; every warp is done with V_{t−1}
    cp.async V_t (and fetch the page ids of tile t+2)
    mask S_t (only if needed)
    S_{t+1} = Q·K_{t+1}ᵀ  interleaved with  softmax slices 0-4 of S_t (exp2)
    wait + __syncthreads                V_t has landed; every warp is done with K_{t+1}
    cp.async K_{t+2}
    softmax slices 5-7 of S_t, O += P·V_t   P from S's registers, V with ldmatrix.trans
    S_t ← S_{t+1}
epilogue:  O / ℓ  (with splits: partial O and lse, then the last split merges)
```

**Types.** Everything enters as fp8 e4m3:
- **Q·Kᵀ:** QMMA m16n8k32 (v3's fp8 path). Q and K go from global memory to the tensor cores in fp8, at twice the fp16 rate.
- **P·V:** HMMA m16n8k16 in fp16. P is rounded to fp16 (fp8 P would cost too much accuracy, section 0.4), and V is widened in registers (below).
- **O:** fp16.

**fp8 V stays fp8 in shared memory**, because cp.async copies bytes and can't convert. `ldmatrix.trans` moves 16-bit values, so it transposes *pairs* of fp8 values: a thread receives [V(2c, 2g), V(2c, 2g+1), V(2c+1, 2g), V(2c+1, 2g+1)]. One byte permutation (`__byte_perm(x, 0, 0x3120)`) regroups them by column. One instruction widens each pair to fp16, giving the B registers of two 8-column tiles: the even columns and the odd ones. The O accumulators are therefore in even/odd column order, and each thread ends up with 4 consecutive columns, written with one 8-byte store.

**Tile sweep** (2026-11-28, fp16 prefill, % of SDPA at N=4096 without / with the causal mask):

| d | Configuration | Non-causal | Causal |
|---|---|---|---|
| 128 | **4 warps × 64 keys, up to 255 registers (2 blocks/SM)** | **95.8%** | **98.0%** |
| 128 | 4 warps × 64 keys, capped at 168 registers (3 blocks/SM, 72-byte spill) | 93.9% | 95.5% |
| 128 | 4 warps × 32 keys | 93.5% | 95.6% |
| 128 | 4 warps × 128 keys | 80.5% | 83.4% |
| 128 | 8 warps × 64 keys | 84.2% | 82.3% |
| 64 | **4 warps × 128 keys** | **97.4%** | **109.3%** |
| 64 | 4 warps × 64 keys | 96.4% | 107.8% |

More blocks per SM didn't pay at d=128: capping registers to fit a third block made the compiler spill. Decode keeps 4 warps × 64 keys. This sweep predates the overlap loop. With the overlap, every variant may use up to 255 registers (`kRegFloor = 255`), so at most 2 blocks per SM.

**Shared memory and registers** (`python Problem/build.py v8_unified`: 4 kernels, 0 spills):

| Kernel | Shared memory | Registers | Blocks per SM |
|---|---|---|---|
| prefill, d=128 (64-key tiles) | 16 KiB | 208 | 2 |
| prefill, d=64 (128-key tiles) | 16 KiB | 220 | 2 |
| decode, d=128 | 16 KiB | 224 | 2 |
| decode, d=64 | 8 KiB | 172 | 2 |

**Measured** (2026-11-28, one run each, the fp8-only build; prefill B=1, H=16, d=128, fp8 e4m3, with SDPA on an fp16 copy of the same values; decode B=8, Hq=32, Hkv=8, d=128, page_size 16, q and cache fp8 e4m3):

| Prefill, % of SDPA (fp16 copy) | N=512 | 1024 | 2048 | 4096 | 8192 |
|---|---|---|---|---|---|
| **v8_unified fp8, non-causal** | **157.4%** | **158.7%** | **145.7%** | **131.6%** | **131.3%** |
| **v8_unified fp8, causal** | **148.5%** | **137.8%** | **135.0%** | **133.5%** | **132.4%** |
| (for comparison: v8_unified fp16, non-causal, before fp16 was removed) | 118.6% | 120.0% | 112.2% | 101.0% | 101.4% |

At N=8192, v8 fp8 reaches 85.6 TFLOPS (non-causal), against 65.2 for SDPA in fp16. Not the same work: v8 reads half the bytes and runs Q·Kᵀ on the fp8 tensor cores.

| Decode, GB/s of K and V (% of 380) | L=1024 | 4096 | 16384 |
|---|---|---|---|
| SDPA on a contiguous fp16 copy of the same q and cache | 273 (72%) | 314 (83%) | 386 (101%) |
| **v8_unified, q and cache fp8 e4m3** | **221 (58%), 0.076 ms** | **290 (76%), 0.231 ms** | **363 (95%), 0.740 ms** |

- The fp8 cache moves half the bytes. When the cache could still be fp16, it took 1.382 ms at L=16384, 1.87× the fp8 time.
- Above 100%: the 380 GB/s of section 1 came from a copy, which reads and writes. A pure read stream goes slightly faster.
- At L=1024 the fp8 cache is only 16 MiB (2 × 8 × 1024 × 8 × 128 bytes), so the fixed costs (launch, page-id lookups, the merge) weigh more.
- These are single runs. Differences of 1–2% between such tables are within the run-to-run spread; the overlap's effect below comes from paired runs.

**Tried and measured** (2026-11-28). Paired timing: 7 rounds per shape, each round timing the builds back to back in rotated order; results as the median and min..max over the rounds. Variants were built from copies in the scratchpad, not over `Problem/build`.

- **The kernel is limited by the tensor pipe.** ncu shows math-pipe throttle as 6–8 of every 11–12 stall cycles. `sm__ops_path_tensor_src_fp16_dst_fp32` is 45.8% for fp16 d=128, against 48.5% for a cuBLAS fp16 GEMM (8192³, fp32 accumulation) under the same clocks. With fp32 accumulation, mma runs at half the fp16-accumulate rate that ncu calls 100%, so about 50% is the ceiling and 5–8% is left.
- **Overlap inside each warp (kept).**
  - My first version put all 8 softmax slices next to S_{t+1}. That took the ℓ update and O *= α away from P·V, where ptxas had already been interleaving them (81 instructions among the P·V mma in the build without overlap). It ran 1.4–1.7 points slower.
  - The kept version leaves slices 5–7 next to P·V. In its SASS, 122 softmax instructions sit among the 64 HMMA of S_{t+1} and 37 among those of P·V. `sm__ops_path_tensor_src_fp16_dst_fp32` went from 45.77% to 46.32%.
  - Speedup over the loop without overlap: fp16/bf16 d=128 +0.7 … +1.2%; fp16/bf16 d=64 +0.4 … +3.0% (it needs up to 255 registers there: at 168 it spilled 240 bytes and lost 16–22%); fp8 prefill −1.8 … +0.6% (d=128) and −0.6 … −2.7% (d=64). It is on for every configuration, to keep one loop.
- **Widening fp8 V once per block** into an fp16 copy in shared memory, and **double K and V buffers** (one barrier per tile): each alone gave no gain beyond the run-to-run spread in single runs. Widening executed 13% fewer instructions, but barrier and shared-memory stalls grew. Together with the overlap, they need 56–64 KiB per block, so 1 block per SM, and spill 32–64 bytes. Paired against the overlap-only build, that was 13–17% slower for 16-bit d=128 prefill, 21–23% for d=64, 22–31% for fp8, and 44–55% for decode at d=128. Both were removed from the code.

**Accuracy** (fp8 inputs, against an fp32 reference computed from the same fp8 values). The limit is `FP8_ATOL = 1e-2` from `bench.py`; the 2×-SDPA rule doesn't apply, because SDPA has no fp8 path and the fp8 tensor cores accumulate S less precisely (section 0.4).
- **Prefill:** the worst error is 1.37e-3 over N ∈ {1, 17, 63, 64, 65, 1000, 4096}, both masks and d ∈ {64, 128}, 7× under the limit. SDPA on the fp16 copies: 1.18e-3.
- **Decode:** the worst error is 6.9e-4. `test_flash.py` covers 9 shapes × 3 (q_scale, k_scale, v_scale) sets:
  - grouped-query attention with G = 1, 4, 7 and 16;
  - page sizes 1, 16 and 64;
  - ragged lengths, an empty sequence, and forced splits (some empty);
  - multi-token extend (Nq = 5).
- **Rejection:** tests also check that forward and decode reject fp16, bf16 and e5m2 inputs, and a 16-bit or e5m2 cache.

**Things to know:**
- The split counters live in one buffer per GPU. Each merging block resets its counter to 0, so the buffer stays zeroed between calls. Two calls running at the same time on different streams would share it: don't do that.
- Rows that see no key at all (an empty sequence, or Nq > L_b) produce 0.
- Not in v8_unified: a backward pass, ragged batches for prefill (all sequences have N tokens), more than 2 pipeline stages, a persistent-block scheduler, and FlashAttention-3's fp8 P.

---

## 1. Your GPU, measured

| Property | Value |
|---|---|
| GPU | RTX 4080 Laptop (AD104), compute capability **8.9** (Ada) |
| SMs | 58 |
| Max threads per SM | 1,536 |
| Registers per SM | 65,536 |
| Shared memory | 100 KiB per SM, **99 KiB per block** (101,376 B, opt-in) |
| L2 cache | 48 MiB |
| Memory | 12 GiB GDDR6, 192-bit at 18 Gbps, **432 GB/s** theoretical |
| Measured copy bandwidth (512 MiB) | **380 GB/s** |
| Measured cuBLAS FP16 GEMM, 8192³ | **61.4 TFLOPS** |
| Measured PyTorch SDPA (flash), B=1 H=16 N=4096 d=128 | **64.1 TFLOPS** (2.14 ms), **58.5 TFLOPS** causal (1.18 ms) |
| SM clock and power during those runs | 2,445 MHz, 62 W |

**What these numbers tell you:**

- **Compute ceiling.** The FP16 tensor-core peak with FP32 accumulation is about 58 SMs × 512 FLOP/clock × 2.445 GHz ≈ **72.6 TFLOPS**. GeForce cards run FP32 accumulation at half the FP16-accumulation rate. cuBLAS and SDPA reach 85–88% of that peak. Your realistic target is "a good fraction of SDPA".
- **Ridge point.** 61.4 TFLOPS / 380 GB/s ≈ **160 FLOP/byte**. Below that a kernel is limited by memory, above it by compute.
  - **Prefill attention** does about 4·N²·d FLOPs per head on about 8·N·d bytes, so its intensity is about N/2. That's 2,048 FLOP/byte at N=4096: **compute-bound**. Measure it in TFLOPS.
  - **Decode attention** (1 query token) does about 4·N·d FLOPs on 4·N·d bytes of K and V, so about 1 FLOP/byte (× the GQA group size): **memory-bound**. Measure it in GB/s against the 380 GB/s you measured.
- **Laptop clocks vary.** The same causal SDPA call took 1.66 ms in an earlier run and 1.18 ms here. Always benchmark your kernel next to SDPA in the same run (section 7).

---

## 2. One-time setup

### 2.1 Python environment (done)

`pyproject.toml` installs a CUDA 13.0 PyTorch (`torch 2.14.1+cu130`), plus the matching **CUDA 13.0 `nvcc`** and **`ninja`** from pip.

The `nvcc` version matters. The system compiler in `/usr/local/cuda` is 12.4, and `torch.utils.cpp_extension` refuses to build when the CUDA major version differs from torch's. **Don't put `/usr/local/cuda/bin` on your PATH.**

```bash
cd /home/o-mahfoudhi/PycharmProjects/LowLevel
uv sync          # installs everything into .venv
```

`python` on your PATH is anaconda's (CPU-only torch 2.3.1). Always use the project venv, which `env.sh` below activates.

### 2.2 Make `-lcudart` linkable (once per fresh `.venv`)

The pip CUDA runtime ships `libcudart.so.13` but no `libcudart.so`, and the extension link step uses `-lcudart`. Without this symlink the build fails with `cannot find -lcudart`:

```bash
CUDA_HOME=$(ls -d .venv/lib/python3.*/site-packages/nvidia/cu13)
ln -sf libcudart.so.13 "$CUDA_HOME/lib/libcudart.so"
```

Run it again if you delete and recreate `.venv`.

### 2.3 Allow GPU performance counters (needed by `ncu`, and by `nsys --gpu-metrics-devices`)

Right now the driver restricts the counters to root (`RmProfilingAdminOnly: 1`). `ncu` fails with `ERR_NVGPUCTRPERM`, and `nsys --gpu-metrics-devices=0` fails with "Insufficient privilege". The fix needs root and a reboot:

```bash
echo 'options nvidia NVreg_RestrictProfilingToAdminUsers=0' | sudo tee /etc/modprobe.d/nvidia-profiling.conf
sudo update-initramfs -u
sudo reboot
# after the reboot, this must print 0:
grep RmProfilingAdminOnly /proc/driver/nvidia/params
```

You could run `ncu` with `sudo` instead, but then root owns the reports and the extension cache, and every kernel rebuilds under `/root`. The permanent fix is simpler.

### 2.4 `Problem/env.sh`: source it in every new shell

`Problem/env.sh` already exists. Sourcing it does five things:
- activates the project venv
- points `CUDA_HOME` and `PATH` at `nvcc` 13.0
- compiles for your GPU only (`TORCH_CUDA_ARCH_LIST=8.9`)
- puts the newest installed Nsight Compute on `PATH` (`ncu` and `ncu-ui`, 2026.2.1). Its installer doesn't add `ncu-ui` to `PATH`, and `nsys-ui` already points at 2026.1.3.
- **moves you to the project root**, which every command in this guide assumes

Source it by its absolute path. After a reboot a new terminal usually opens in your home folder, where `Problem/...` doesn't exist:

```bash
source /home/o-mahfoudhi/PycharmProjects/LowLevel/Problem/env.sh
which python nvcc         # both must point into .venv
nvcc --version | tail -1  # Build cuda_13.0...
```

Optional shortcut: add `alias fa='source /home/o-mahfoudhi/PycharmProjects/LowLevel/Problem/env.sh'` to `~/.bashrc`, then type `fa` in any new terminal.

### 2.5 Smoke test: build and run a kernel through PyTorch

```bash
python - <<'EOF'
import torch
from torch.utils.cpp_extension import load_inline
src = r"""
__global__ void add_kernel(const float* a, const float* b, float* c, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) c[i] = a[i] + b[i];
}
torch::Tensor add(torch::Tensor a, torch::Tensor b) {
    auto c = torch::empty_like(a);
    int n = a.numel();
    add_kernel<<<(n + 255) / 256, 256>>>(a.data_ptr<float>(), b.data_ptr<float>(), c.data_ptr<float>(), n);
    return c;
}
"""
m = load_inline(name="smoke", cpp_sources="torch::Tensor add(torch::Tensor a, torch::Tensor b);",
                cuda_sources=src, functions=["add"], verbose=False)
a = torch.randn(1 << 20, device="cuda"); b = torch.randn_like(a)
torch.testing.assert_close(m.add(a, b), a + b)
print("OK", torch.cuda.get_device_name(), torch.cuda.get_device_capability())
EOF
```

Expected output: `OK NVIDIA GeForce RTX 4080 Laptop GPU (8, 9)`.

---

## 3. Project layout

```
Problem/
├── BUILD_AND_PROFILE.md   this guide
├── env.sh                 section 2.4
├── csrc/
│   ├── v1_naive.cu        working baseline; each version exposes forward(q, k, v, causal)
│   ├── v2_fused.cu        one kernel, online softmax, CUDA cores (section 0.3)
│   ├── v3_mma.cu          v2 on tensor cores: mma.sync, ldmatrix, P in registers (section 0.4)
│   ├── v8_unified.cu      v4 to v8 in one kernel: prefill and paged decode (section 0.6)
│   ├── common.cuh         shared helpers (cp.async, ldmatrix, mma wrappers) once you need them
│   └── ...
├── build.py               compiles csrc/<version>.cu (section 4.1)
├── test_flash.py          correctness of every version (section 6)
├── bench.py               timing, profiling and checks (sections 7 and 8)
├── build/                 compiled modules, one folder per version (git-ignored)
├── docs/v2_online_softmax.html   animated walk-throughs: v2 step by step, then v3 to v8 (open it in a browser)
├── profiles/              .nsys-rep / .ncu-rep reports (git-ignored; CSVs are kept)
└── .gitignore
```

`build.py`, `bench.py`, `test_flash.py`, `v1_naive.cu`, `v2_fused.cu`, `v3_mma.cu` and `v8_unified.cu` exist and were tested on this laptop.

Name every kernel `myfa_<version>_kernel`, for example `myfa_v3_kernel`. Then `ncu -k regex:myfa_` selects only your kernels, and `-k flash_fwd_kernel` selects PyTorch's (that's its name, checked with `nsys`).

---

## 4. How a version is built

### 4.1 `build.py`

```bash
python Problem/build.py v1_naive            # build, then print registers / shared memory / spills per kernel
python Problem/build.py v1_naive --rebuild  # delete Problem/build/v1_naive first (ptxas prints its report again)
python Problem/build.py --list              # versions found in csrc/
```

From Python, `bench.py` and `test_flash.py` use `from build import build; mod = build("v1_naive")`, then `mod.forward(q, k, v, causal)`.

What it does:
- **Compiles `csrc/<version>.cu`** with `torch.utils.cpp_extension.load` into `Problem/build/<version>/myfa_<version>.so`. Flags are `-O3 -lineinfo --ptxas-options=-v`: `-lineinfo` lets `ncu` map stalls to source lines, and `ptxas -v` prints registers and spills.
- **Finds `nvcc` 13 and `ninja` in the venv by itself.** It also creates the `libcudart.so` symlink if it's missing. So builds work without `env.sh` too, for example from a PyCharm run configuration.

Output for v1, measured:

```
kernel                                          registers  stack B  local B  static shared B
myfa_v1_pv_kernel<__half, __half>                      40        0        0                0
myfa_v1_pv_kernel<__nv_bfloat16, __nv_bfloat16>        40        0        0                0
myfa_v1_pv_kernel<__nv_fp8_e4m3, __half>               40        0        0                0
myfa_v1_pv_kernel<__nv_fp8_e5m2, __half>               40        0        0                0
myfa_v1_scores_kernel<__half>                          39        0        0                0
myfa_v1_scores_kernel<__nv_bfloat16>                   39        0        0                0
myfa_v1_scores_kernel<__nv_fp8_e4m3>                   25        0        0                0
myfa_v1_scores_kernel<__nv_fp8_e5m2>                   25        0        0                0
myfa_v1_softmax_kernel                                 18        0        0              128
```

- **Spills usually show up in the `stack B` column**, not `local B`. A 4-byte spill in a v2 build showed only there.
- **Dynamic shared memory** (`extern __shared__`, sized at launch, as in v2) isn't in the static column. It's listed in section 0.3 and in `ncu`'s Launch Statistics.

Each input type is its own instantiation of a template kernel. By default `ncu -k` matches the function name without template arguments, so `-k regex:myfa_` matches all of them. To pick one type, match the full demangled name (tested): `ncu --kernel-name-base demangled -k "regex:scores_kernel<__nv_fp8_e4m3" ...`.

### 4.2 Skeleton of a version file (`csrc/vN_*.cu`)

`csrc/v1_naive.cu` is a complete working example of this pattern. Start each new version by copying the previous one.

```cpp
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <cuda_fp16.h>

// q, k, v, o: [B, H, N, d] contiguous fp16.
__global__ void myfa_v2_kernel(const __half* __restrict__ q, const __half* __restrict__ k,
                               const __half* __restrict__ v, __half* __restrict__ o,
                               int seq_len, float scale, bool causal) {
    // blockIdx.x = query tile, blockIdx.y = head, blockIdx.z = batch
}

torch::Tensor forward(torch::Tensor q, torch::Tensor k, torch::Tensor v, bool causal) {
    for (const auto& t : {q, k, v}) {
        TORCH_CHECK(t.is_cuda() && t.scalar_type() == torch::kHalf && t.is_contiguous() && t.dim() == 4,
                    "expected contiguous fp16 CUDA tensors [B, H, N, d]");
    }
    auto o = torch::empty_like(q);
    const int B = q.size(0), H = q.size(1), N = q.size(2), d = q.size(3);
    const float scale = 1.0f / std::sqrt(static_cast<float>(d));
    dim3 grid((N + 63) / 64, H, B);
    myfa_v2_kernel<<<grid, 128, 0, at::cuda::getCurrentCUDAStream()>>>(
        reinterpret_cast<const __half*>(q.data_ptr<at::Half>()),
        reinterpret_cast<const __half*>(k.data_ptr<at::Half>()),
        reinterpret_cast<const __half*>(v.data_ptr<at::Half>()),
        reinterpret_cast<__half*>(o.data_ptr<at::Half>()), N, scale, causal);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return o;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) { m.def("forward", &forward); }
```

Three habits matter here:
- **Launch on `at::cuda::getCurrentCUDAStream()`.** That's the stream PyTorch, `do_bench` and the profilers all see.
- **Check every launch** with `C10_CUDA_KERNEL_LAUNCH_CHECK()`.
- **Validate inputs** with `TORCH_CHECK`. A wrong layout gives wrong numbers, not a crash.

### 4.3 Things that will bite you

- **Half-precision operators are disabled.** PyTorch compiles with `-D__CUDA_NO_HALF_OPERATORS__ -D__CUDA_NO_HALF_CONVERSIONS__ -D__CUDA_NO_HALF2_OPERATORS__ -D__CUDA_NO_BFLOAT16_CONVERSIONS__` (visible in the build log). `__half a + b` won't compile. Use intrinsics (`__hadd`, `__float2half`, `__half2float`), or add `-U__CUDA_NO_HALF_OPERATORS__` and the other three to `extra_cuda_cflags`.
- **When rebuilds happen.** Each `python ...` run is a new process. PyTorch runs `ninja`, which recompiles only what changed, including headers like `common.cuh` (it tracks them through `.d` files). In a notebook, a header-only edit is not picked up until you restart the kernel.
- **Where builds go:** `Problem/build/<version>/`. If a build gets into a strange state, run `python Problem/build.py <version> --rebuild`.
- **`ncu -c` counts kernels, not calls.** v1 launches 3 kernels per call, so use `-c 3` to see all of them; with `-c 1` you only get the first. The same applies to v8 (split-KV + merge = 2 kernels).

### 4.4 Inspect what the compiler produced (after every kernel change)

```bash
# Registers, shared memory and local memory (spills) per kernel; local must stay 0:
python Problem/build.py v3_mma
# The full ptxas report ("bytes spill stores") only prints when the file recompiles, so force it:
python Problem/build.py v3_mma --rebuild 2>&1 | grep -E "ptxas info|spill"

# The SASS (machine code). HMMA (fp16/bf16) and QMMA (fp8) instructions = tensor cores; v1 and v2 have none:
SO=Problem/build/v3_mma/myfa_v3_mma.so
$CUDA124_BIN/cuobjdump -sass "$SO" | grep -cE "HMMA|QMMA"   # all 8 instantiations together: 672
$CUDA124_BIN/cuobjdump -sass "$SO" | less      # read the inner loop of a kernel
```

In v3 each instantiation is one unrolled key-tile loop, so the counts per kernel are per key tile and per warp. fp16 d=128: 128 `HMMA.16816.F32` (64 for S, 64 for P·V) and 72 `LDSM` (`ldmatrix`). fp8 d=128: 32 `QMMA.16832.F32.E4M3.E4M3` for S, plus 64 `HMMA` for P·V.

---

## 5. The versions to build

Each version is one file, one correctness pass, one benchmark row and one saved `ncu` report. A version is done when the tests pass, `ptxas` reports 0 spills, and you've written down what changed and what the profile showed.

| Version | What's new | What the profile should show afterwards |
|---|---|---|
| **v1_naive** | 3 kernels: S = QKᵀ, softmax, O = PV, with the full N×N matrix in HBM | `scores` and `pv` limited by L1 load traffic, `softmax` by DRAM (measured below); the baseline later versions are compared to |
| **v2_fused** | One block per (batch, head, query tile). Loop over K/V tiles in shared memory with **online softmax** (running max and sum) in FP32. CUDA cores only | No N×N tensor in memory; tensor pipe at 0%; the FMA pipe is now the busy unit, but part of its work is fp16/fp8 → FP32 conversions; causal ≈ non-causal time |
| **v3_mma** | `mma.sync.m16n8k16` (FP16 in, FP32 accumulate) for QKᵀ and PV, operands loaded with `ldmatrix`. Keep P in registers as the A operand of the second matmul (the key FlashAttention-2 trick) | Tensor-pipe utilization jumps; HMMA (QMMA for fp8) instructions in SASS. Measured: 81.5% of SDPA non-causal at N=4096 (v2: 22.6%); causal 45%, since every tile is still computed (section 0.4) |
| v4_pipeline | `cp.async` double buffering: load K/V tile j+1 while computing on tile j | `long_scoreboard` stalls drop |
| v5_swizzle | XOR-swizzled shared-memory layout | Shared-memory bank conflicts close to 0 |
| v6_causal | Skip tiles entirely above the diagonal, mask only the diagonal tile, handle N not divisible by the tile size | Causal takes about half the non-causal time |
| v7_tuned | Template on head dim (64, 128); tune tile sizes and warps per block; fold `log2(e)` into the scale and use `exp2f` | Closest approach to SDPA; record the % |
| v8_decode | 1 query token, grouped-query attention, **paged KV cache** (page table like SGLang's `req_to_token`), **split-KV** across blocks plus a merge | GB/s as a fraction of the 380 GB/s you measured |
| **v8_unified** | **v4 to v8 above, in one kernel** (section 0.6), plus an fp8 KV cache with scales | Measured: 97–98% of SDPA at N=4096–8192 with and without the causal mask; decode at 85–102% of 380 GB/s for L=4096–16384 |

v4 to v7 and v8_decode were built together as `v8_unified`, so they have no separate rows in the benchmarks. To see what one idea is worth, switch it off in v8_unified and measure the difference. For example: set `needs_mask` to true to undo part of v6, or return to `expf` to undo v7.

Optional later: a backward pass, or ragged batches for prefill.

### Starting point: v1_naive, measured

`python Problem/bench.py --version v1_naive` (B=1, H=16, d=128): about **0.78 TFLOPS** at every length, **1.2–3.6% of SDPA**. At N=4096 that's 174 ms against SDPA's 2.13 ms.

`nsys` and `ncu` on N=4096 show where that time goes:

| Kernel | Time per call | What `ncu` says |
|---|---|---|
| `scores` (QKᵀ) | 140 ms, 80% | "Memory Throughput" 99.7%, but DRAM only 1.3% and L2 hit rate 99%: limited by **L1 load traffic** from the strided K reads |
| `pv` (PV) | 31 ms | "Compute (SM) Throughput" 99.6%, but the busy unit is the **load/store pipe** (LSU 99.6%); the FMA pipe is only about 20% busy. Each FMA needs two loads (one P value, one V element), and every query row re-reads all of V through L1 |
| `softmax` | 5.6 ms | DRAM 88.5% of peak: already at the memory roof, but it moves 1 GiB three times |

Each row points at the next version: tiling K/V into shared memory and never writing S (v2), then tensor cores (v3).

---

## 6. Correctness checks

### 6.1 The test rule (`test_flash.py`)

```bash
python -m pytest Problem/test_flash.py                 # every version in csrc/ (found automatically)
python -m pytest Problem/test_flash.py -k v1_naive -v  # one version, one line per case
python -m pytest Problem/test_flash.py -x              # stop at the first failure
```

The reference is computed in FP32, one (batch, head) at a time (`reference()` in `bench.py`). Your error must be **at most 2× the error of PyTorch's own FP16 kernel** on the same inputs, the same rule the official FlashAttention tests use. The output must also be free of NaN and inf, and fp32 inputs must be rejected with an error.

The shapes cover:
- N ∈ {1, 17, 64, 128, 1000, 4096}. Sizes that aren't multiples of the tile catch most edge bugs.
- d ∈ {64, 128}, both causal and non-causal.
- B and H greater than 1.

v1: 15 passed in 1.2 s. All of `test_flash.py` (v1, v2, v3, v8_unified): 96 passed.

**Decode tests** (`test_decode_matches_reference`) run on every version with a `decode()`. They cover 9 cache shapes × 4 (q, cache) type pairs, against `decode_attention()` in `bench.py`, with the same 2× rule. SDPA run on the gathered cache is the yardstick.

To check one shape quickly without pytest: `python Problem/bench.py --version v1_naive --seq 1000 --causal 0 1 --check`. It prints SDPA's error as the yardstick, then PASS or FAIL for each of your versions, and exits with 1 if any fails. With `--no-sdpa`, for example for input types SDPA can't take, the limit becomes `--atol`.

### 6.2 Memory errors and races (use small shapes; the sanitizer is slow)

```bash
for tool in memcheck racecheck synccheck; do
  $CUDA124_BIN/compute-sanitizer --tool $tool --kernel-name kns=myfa_ \
    python Problem/bench.py --version v4_pipeline --seq 17 128 --causal 0 1 --check
done
```

- `--kernel-name kns=myfa_` checks only your kernels, not PyTorch's reference and SDPA kernels.
- `--check` runs each shape once and verifies the result, so one command catches both memory errors and wrong numbers.
- Expect `ERROR SUMMARY: 0 errors` (`RACECHECK SUMMARY: 0 hazards` for racecheck). v1, v2, v3 and v8_unified are clean on all three, for fp16 and fp8. For v8_unified that includes decode: add `--decode` to the bench.py arguments. The unused entries of the test block tables are −1, so a read past a sequence's pages shows up in memcheck.

**`initcheck`** (reads of memory nobody wrote) needs different flags:

```bash
$CUDA124_BIN/compute-sanitizer --tool initcheck --check-api-memory-access no \
  python Problem/bench.py --version v2_fused --no-sdpa --seq 17 130 --causal 0 1 --dim 64 --check
```

- **No `--kernel-name`.** With the filter, `initcheck` doesn't see the writes done by PyTorch's kernels (`randn`), so every read of q, k and v looks uninitialized: hundreds of thousands of false reports.
- **`--check-api-memory-access no`** drops the PyTorch-internal `cudaMemcpy` reports, which show up for v1 too.
- v1 and v2 report 0 errors this way.

`racecheck` is the important one from v2 onwards. A missing `__syncthreads()` between reusing a shared-memory tile and refilling it is the classic FlashAttention bug. It often passes the tests by luck and then fails on other shapes.

---

## 7. Benchmarking rules (`bench.py`)

```bash
python Problem/bench.py --version v1_naive                          # sweep N = 512..8192, causal and not, next to SDPA
python Problem/bench.py --version v1_naive --no-sdpa                # your kernel only
python Problem/bench.py --version v1_naive v2_fused --seq 4096      # several of your versions side by side
python Problem/bench.py --version v1_naive --seq 4096 --causal 1    # one shape
python Problem/bench.py --version v1_naive --dim 64                 # the same sweep with d=64
python Problem/bench.py --version v1_naive --dtype bf16 --no-sdpa   # other inputs: fp16 (default), bf16, fp8_e4m3, fp8_e5m2
python Problem/bench.py --version v1_naive > Problem/profiles/v1_naive_bench.txt   # keep it for the worklog

# decode (v8_unified's decode()): B=8, Hq=32, Hkv=8, L ∈ {1024, 4096, 16384}, page_size 16, all fp8 e4m3, GB/s
python Problem/bench.py --decode --version v8_unified
python Problem/bench.py --decode --version v8_unified --page-size 1               # q and the cache are always fp8 e4m3
python Problem/bench.py --version v8_unified                       # v8 takes fp8 e4m3 only: --dtype defaults to it
python Problem/bench.py --decode --version v8_unified --seq 1 17 4096 --check      # 2x SDPA's error rule
python Problem/bench.py --decode --version v8_unified --seq 16384 --profile        # for nsys / ncu
```

`bench.py` keeps two kinds of kernels apart:
- **Your versions:** `custom_kernel()`, chosen with `--version` (one or more).
- **PyTorch's FlashAttention:** `sdpa()`. It runs unless you pass `--no-sdpa`.

Both are functions `attention(q, k, v, causal) -> o`, and `select_kernels()` builds the list that the timing, `--profile` and `--check` modes all run. To try something, edit those functions; the modes don't need to change.

Each row times one kernel on one shape with `triton.testing.do_bench` (median, L2 flushed before every run), and computes TFLOPS as 4·B·H·N²·d / time, halved for causal.

- **SDPA runs first in each group and is the 100% line.** The `% of SDPA` column is the number to track; raw milliseconds drift with laptop clocks. Without SDPA the column shows `-`.
- **fp8 inputs** (`--dtype fp8_e4m3`, the default for v8_unified): SDPA has no fp8 path, so it runs on an fp16 copy of the same values, made outside the timing. Its row is then a speed yardstick only, and the error limit is `--atol` (default `FP8_ATOL` = 1e-2), not 2× SDPA.
- **A 1 s warm-up runs before the table.** An idle laptop GPU sits near 210 MHz and would slow down the first row. The clock, power and temperature are printed after the warm-up and at the end.
- **`max err vs fp32` compares every output, SDPA's included, with the same fp32 reference.** Your row is flagged `<- run --check` when its error is above 2× SDPA's (the test rule), or above `--atol` (default 1e-2) when SDPA didn't run.
- **A kernel that fails prints its error in its row, and the other kernels still run.** That covers a `TORCH_CHECK`, an input type the kernel doesn't take, and a shape that doesn't fit in memory (v1 needs a 4 GiB score matrix at N=8192). For example, SDPA's flash kernel rejects fp8 with `No available kernel`.
- **Standard shapes:** the default sweep (B=1, H=16, d=128, N ∈ {512 … 8192}), then the same with `--dim 64`.
- **For decode (`--decode`)**, the table reports GB/s = bytes of K and V read / time, and % of the 380 GB/s from section 1. Use contexts large enough that K and V exceed the 48 MiB L2, or you'll be measuring the cache. Its SDPA row runs on a contiguous copy of the same K and V (gathered outside the timing). That's a yardstick for a kernel without pages, not the same work.
- **Laptop hygiene:**
  - Keep it plugged in and in performance mode.
  - Watch `nvidia-smi --query-gpu=clocks.sm,power.draw,temperature.gpu,pstate --format=csv -l 1` in a second terminal.
  - Don't compare runs from different days without the SDPA row.

---

## 8. The profiling loop

The loop for each change: **change one thing, run the tests, benchmark, profile, then write down what moved and why.** Use the two profilers for different questions:

- **`nsys` (timeline):** Where does the time go across a run? How many kernels, any gaps, does the split-KV merge kernel cost more than expected?
- **`ncu` (one kernel in depth):** *Why* is this kernel slow? Memory or compute bound? Which stall? Which source line?

### 8.1 `bench.py --profile`

Both profilers can be told to record only between `cudaProfilerStart` and `cudaProfilerStop`. `--profile` uses that to keep the build, warm-up and timing loop out of the reports:

1. Build the modules and run `--warmup` calls (default 3) per shape and kernel, outside the captured range.
2. Call `torch.cuda.profiler.start()`.
3. Run `--iters` calls (default 5) per shape and kernel, each in an NVTX range named like `v1_naive B=1 H=16 N=4096 d=128 causal=0`.
4. Call `torch.cuda.profiler.stop()`.

Each NVTX range is one call of one kernel, named `sdpa ...` or `v1_naive ...`.
- **SDPA is captured too, unless you pass `--no-sdpa`.** The `nsys` timeline then shows both kernels side by side. `ncu -k` filters pick the one you want.
- **Without `--version`, only SDPA runs.**

### 8.2 `nsys`: timeline

```bash
mkdir -p Problem/profiles

nsys profile -t cuda,nvtx -s none --cpuctxsw=none --resolve-symbols=false \
  -c cudaProfilerApi --capture-range-end=stop \
  -o Problem/profiles/v3_mma_n4096 --force-overwrite true \
  python Problem/bench.py --version v3_mma --seq 4096 --profile --iters 5
```

**Keep `-s none --cpuctxsw=none --resolve-symbols=false`.** Without them, `nsys` on this laptop samples the CPU and then downloads symbol files at exit. It hung for more than 5 minutes in testing; with them, the capture took 5 seconds. You only need the GPU side.

Read the results:

```bash
R=Problem/profiles/v3_mma_n4096.nsys-rep
nsys stats -q --report cuda_gpu_kern_sum:base $R          # time per kernel: total, avg, median, instances
nsys stats -q --report nvtx_kern_sum:base $R              # GPU time per NVTX range (per version / shape)
nsys stats -q --report cuda_gpu_trace:base --format csv $R | head -20   # launch by launch (gaps, order)
nsys-ui $R                                                # visual timeline
```

`nvtx_sum` reports the **CPU** time of each range (launches are asynchronous), so use `nvtx_kern_sum` for GPU time. After the permission fix (2.3) you can add `--gpu-metrics-devices=0` to see SM and DRAM activity over time in `nsys-ui`.

### 8.3 `ncu`: one kernel in depth (needs 2.3)

`-c` is the number of **kernels** to profile. Use `-c 3` for v1, which launches three kernels per call. The single-kernel versions (v2–v7) use `-c 1`.

When you profile PyTorch's `flash_fwd_kernel`, `ncu` prints `No source files were imported`. That's expected: PyTorch isn't compiled with `-lineinfo`. Your own kernels are (`build.py`), so their Source page shows CUDA lines.

`ncu` replays each profiled kernel many times to collect counters. It also locks clocks (`--clock-control boost` by default here) and flushes caches between replays. Compare `ncu` durations only with other `ncu` durations, and benchmark numbers only with other benchmark numbers.

```bash
# Quick check after a change (~seconds): speed-of-light, occupancy, launch stats
ncu --profile-from-start off -k regex:myfa_ -c 1 --set basic \
  python Problem/bench.py --version v3_mma --seq 4096 --profile --iters 1

# Full report for the worklog, with source-line attribution (needs -lineinfo, already in build.py)
ncu --profile-from-start off -k regex:myfa_ -c 1 --set full --import-source yes -o Problem/profiles/v3_mma_n4096 -f python Problem/bench.py --version v3_mma --seq 4096 --profile --iters 1

# The same for PyTorch's kernel, to see what expert code achieves on your GPU
ncu --profile-from-start off -k flash_fwd_kernel -c 1 --set full -o Problem/profiles/sdpa_n4096 -f python Problem/bench.py --seq 4096 --profile --iters 1

# Roofline only: how far from the compute and memory roofs
ncu --profile-from-start off -k regex:myfa_ -c 1 --set roofline \
  python Problem/bench.py --version v3_mma --seq 4096 --profile --iters 1
```

A fixed metric list as CSV, one row per version, for your worklog table. All names were checked against your chip (AD104):

```bash
METRICS=gpu__time_duration.sum,\
sm__throughput.avg.pct_of_peak_sustained_elapsed,\
dram__throughput.avg.pct_of_peak_sustained_elapsed,\
sm__pipe_tensor_op_hmma_cycles_active.avg.pct_of_peak_sustained_active,\
sm__warps_active.avg.pct_of_peak_sustained_active,\
l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_ld.sum,\
l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_st.sum,\
smsp__warp_issue_stalled_long_scoreboard_per_warp_active.pct,\
smsp__warp_issue_stalled_barrier_per_warp_active.pct,\
smsp__warp_issue_stalled_mio_throttle_per_warp_active.pct,\
smsp__warp_issue_stalled_short_scoreboard_per_warp_active.pct,\
lts__t_sector_hit_rate.pct,\
dram__bytes_read.sum

ncu --profile-from-start off -k regex:myfa_ -c 1 --csv --metrics $METRICS \
  python Problem/bench.py --version v3_mma --seq 4096 --profile --iters 1 > Problem/profiles/v3_mma_n4096_metrics.csv
```

Read saved reports:

```bash
ncu -i Problem/profiles/v3_mma_n4096.ncu-rep --page details --section SpeedOfLight --section WarpStateStats
ncu -i Problem/profiles/v3_mma_n4096.ncu-rep --page details --section LaunchStats --section Occupancy
ncu-ui Problem/profiles/v3_mma_n4096.ncu-rep
```

In `ncu-ui`:
- **Compare two versions:** open the older report, click *Add Baseline*, then open the newer one. Every metric shows its change.
- **Find the slow line:** the *Source* page puts the CUDA source next to the SASS, with stall samples per line. That's how you find which line (an `ldmatrix`, the `exp2f`, a `__syncthreads`) the warps are waiting on.

### 8.4 What to look for

| What you see | What it means | Usual fix |
|---|---|---|
| `sm__pipe_tensor_op_hmma_cycles_active` ≈ 0% | Tensor cores unused | `mma.sync` (v3) |
| High `dram__throughput`, low `sm__throughput` on prefill | Re-reading K/V or writing the N×N matrix | Tile and fuse (v2) |
| `long_scoreboard` is the top stall | Warps waiting for global-memory loads | `cp.async` double buffering (v4) |
| Large `l1tex__data_bank_conflicts_*` and high `mio_throttle` or `short_scoreboard` stalls | Shared-memory accesses colliding on the same banks | Swizzled layout (v5) |
| `barrier` is the top stall | Warps waiting at `__syncthreads()` | Fewer sync points per tile, better-balanced warps |
| Low achieved occupancy (`sm__warps_active`) and Occupancy shows "Block Limit Registers" | Too many registers per thread | Smaller tiles, `__launch_bounds__`, fewer live accumulators |
| `ptxas` reports spill stores > 0 | Registers spilling to local memory | Same as above; spills must stay at 0 |
| Causal time ≈ non-causal time | Masked tiles still being computed | Skip tiles above the diagonal (v6) |
| Decode: low `dram__throughput` | Too few blocks to saturate memory | Split-KV (v8) |

### 8.5 Keep the evidence

For each version, keep the following under `Problem/profiles/`:
- the `nsys` report
- the full `ncu` report
- the metrics CSV
- one screenshot of the part of `ncu-ui` that motivated the next change

Those screenshots and the CSV rows become the worklog and the LinkedIn posts. `Problem/.gitignore` already leaves out the large `.nsys-rep` and `.ncu-rep` files and `build/`, so the CSVs, benchmark text files and screenshots are what gets committed.

---

## 9. Troubleshooting

| Error | Cause | Fix |
|---|---|---|
| `bash: Problem/env.sh: No such file or directory`, or `python: can't open file 'Problem/...'` | Terminal isn't in the project folder (new terminals open in `~`) | `source /home/o-mahfoudhi/PycharmProjects/LowLevel/Problem/env.sh` (absolute path; it also moves you to the project root) |
| `cannot find -lcudart` | pip CUDA ships only `libcudart.so.13` | Section 2.2 |
| A Nsight window shows 2023/2024, or can't open a report | The app-menu entries "Nsight Compute", "Nsight Systems" (both broken: their folders are gone) and "NVIDIA Nsight Systems 2024.3.1" start old versions, which can't read reports from the 2026 command-line tools | After `source Problem/env.sh`, run `ncu-ui <file>.ncu-rep` or `nsys-ui <file>.nsys-rep`. In the app menu, pick the entries ending in 2026.2.1 / 2026.1.3 |
| `The detected CUDA version (12.4) mismatches the version that was used to compile PyTorch (13.0)` | `CUDA_HOME` or PATH points at `/usr/local/cuda` | `source Problem/env.sh` |
| `ERR_NVGPUCTRPERM` (ncu), or `Insufficient privilege` (nsys `--gpu-metrics-devices`) | Counters restricted to root | Section 2.3 |
| `nsys` seems frozen after the program ends | CPU sampling and symbol download | Add `-s none --cpuctxsw=none --resolve-symbols=false` |
| `no operator "+" matches these operands` on `__half` | PyTorch's `-D__CUDA_NO_HALF_OPERATORS__` | Intrinsics, or `-U` flags (section 4.3) |
| `torch.cuda.is_available()` is False, or torch is `2.3.1+cpu` | Using anaconda's Python | `source Problem/env.sh` |
| `ncu` writes no report: `No module named 'triton'` then `==ERROR== The application returned an error code (1)` | `env.sh` not sourced in that terminal: `ncu` itself is found (2026.2.1), but `python` is anaconda's, so `bench.py` fails before any kernel runs | `source /home/o-mahfoudhi/PycharmProjects/LowLevel/Problem/env.sh`, then run again |
| `ncu` writes no report: `Unable to write to file .../Problem/Problem/profiles/...` | Running from inside `Problem/` (a PyCharm terminal often opens there). The `-o Problem/profiles/...` and `python Problem/bench.py` paths are relative to the project root | `source .../Problem/env.sh` (it moves you to the project root), or `cd ..` |
| Results differ a lot between runs | Laptop clocks and temperature | Compare against the SDPA row from the same run (section 7) |
| Wrong results only for some shapes | Missing bounds check or race | `compute-sanitizer` memcheck and racecheck (section 6.2) |
