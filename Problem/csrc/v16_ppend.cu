// v16_ppend: v15_acclost (below) with the token handed over right after P V instead of after Q K^T, so that the two
// warp groups' tensor phases overlap: the other group's P V runs while this group's Q K^T does.
//
//   v15 measured (ncu, N=4096, d=128, non-causal, 1.665 GHz): 1.187 ms (v14 1.287, v11 1.473). The fp8 tensor path did
//   136.4 G operations (Q K^T 68.7 G + P V 67.6 G = 68.7 x 63/64), the fp16 one 1.07 G (each query tile's first key
//   tile): 0.695 / 1.187 = 58.6% of the new floor. The tensor pipe is no longer contended (math-pipe-throttle stall
//   0.761 -> 0.081 cycles per instruction); the warps wait on fixed latencies (1.95) and barriers (1.14). Per warp and
//   key tile (warp-state samples): tensor phase about 1577 cycles for 1024 cycles of tensor work (64 QMMA at 16
//   cycles), token wait 666, the rest of the tile about 990 (loop top 424, softmax 491, barrier 77); the loop, 3235
//   cycles, is 2 x 1577 + 81. With the tensor phase longer than the rest of the tile, strict alternation makes the
//   period 2 x (tensor phase) while each warp idles 666 cycles at the token. Inside the tensor phase, runs of QMMA
//   issue at the pipe's rate (ptxas spaces them about 16 cycles apart: the QMMA and an 11-cycle filler UIADD3); the
//   losses are at the boundaries (about 95 cycles of address math between P V and Q K^T, 60-80 cycles at each of Q
//   K^T's 3 k-step boundaries where the next K fragments are loaded after the previous k-step's QMMA).
//   Model of the change (an estimate): a warp alternates tensor work (1024 cycles of the pipe; 65% efficient alone)
//   and the rest S of about 1000 cycles. If two overlapping tensor phases keep the pipe about 95% busy, each warp's S
//   running beside the other warp alone on the pipe gives 2 x 1000 x 0.65 = 1300 of the 2048 pipe cycles per period;
//   the other 748 take 787 cycles of overlap: period about 787 + 2 x 1000 = 2790 cycles instead of 3154 (-12%). The
//   first tile's phase (Q K^T only) now hands the token straight back; the last P V phase is unchanged.
//
//   Measured (ncu as above): 1.088 ms (v15 1.187); loop 2951 cycles per warp and tile (v15 3235; the model said
//   2790), token wait 666 -> 76, barrier stall 1.138 -> 0.259 and math-pipe-throttle 0.081 -> 0.508 cycles per
//   instruction (the groups now share the pipe). bench.py (2295 MHz): N >= 4096 non-causal and N = 8192 faster
//   (4096: 0.822 -> 0.767 ms), but N <= 2048 5-11% slower and causal N=4096 1.5% slower. Those run fp16 P V (no row
//   sees 2560 keys, or only part of the causal rows do), whose tensor phase is mostly tensor work (v14: 1536 of 1704
//   cycles): strict alternation was already close to the pipe's limit there, and overlapping only adds contention.
//   Then, with the token waits gone, each warp's own chain of dependent instructions sets the period: Q K^T and the
//   softmax 1398 cycles, P V about 1006, the loop top 377 (about 83 instructions of K/V copy address math and
//   branches, with nothing else to run), and in Q K^T the next k-step's K fragments are only loaded after the previous
//   k-step's QMMA. So:
//   (1) The token goes back right after P V only in fp8 P V query tiles (run_tiles<fp8>); fp16 P V keeps v15's order.
//   (2) qk16 loads k-step kc + 1's K fragments before k-step kc's QMMA (two KStep buffers, 16 more registers).
//   (3) The per-tile K and V copies are issued inside the tensor phase, after P V's first column block (or first thing
//       in a warp without rows: every thread copies its chunks), where the QMMA leave issue slots free (ptxas puts an
//       11-cycle filler after each one); they still have the rest of the tile to land.
//   Measured with (1)-(3) (ncu as above): 1.087 ms, the same. Per warp and tile: loop top 377 -> 108, but P V
//   1082 -> 1412 (the copy code moved with its branches: copy_contig's fast-path test and t_next < n_tiles split it
//   into basic blocks of its own, which ptxas runs in sequence instead of spreading over the QMMA's filler slots); Q
//   K^T + softmax 1398 -> 1305 ((2) works); loop 2951 -> 2947. bench.py: N <= 2048 16-17% slower than v15: fp16 P V
//   alternates strictly, so the copies' ~300 cycles went straight onto the period (2 x (1704 + 300) / (2 x 1704)).
//   (3b) fp16 P V issued the copies at the top of the tile again; fp8 P V issued them branch-free (a 0-byte cp.async
//       for a row past the end or a missing next tile) after Q K^T's first k-step. Measured: 1.164 ms (worse). The
//       branch-free form costs a 64-bit pointer select and a predicate per 16-byte chunk (+54 instructions per warp and
//       tile: 175.9 M -> 189.8 M executed), and ptxas still put it as one block of ~70 dependent instructions before
//       the k-step's QMMA (Q K^T + softmax 1305 -> 1732 cycles). bench.py: 1.5-4% behind v15 everywhere.
//   Kept: (1) and (2). The copies are back at the top of the tile for both forms, as in v15 (copy_pred removed).
//
// v15_acclost: v14_shrinqload (below) with fp8 P V: P rounded to e4m3 and multiplied with the fp8 V tile on the fp8
// tensor path (QMMA.16832.F16, 2048 FLOP per clock per SM against 1024 for v14's HMMA.16816.F16), for query tiles
// whose rows all see at least p.fp8_pv_min_keys keys (default kFp8PvMinKeys = 2560). It trades accuracy for speed.
//
//   Why: v14 measured (ncu, N=4096, d=128, non-causal, 1.665 GHz) 1.287 ms, tensor pipe busy 81% of the time against
//   a floor of 1.043 ms (Q K^T 0.348 + P V 0.695). With P V at 2048 FLOP/clk/SM the floor is 0.348 + 0.348 = 0.695 ms.
//   SageAttention2++ (arXiv 2505.21136) multiplies fp8 P with fp8 V with an fp16 accumulator on the RTX 4090 for the
//   same reason (SageAttention2, arXiv 2411.10958: the fp32-accumulate fp8 mma has only a 22-bit accumulator).
//
//   Data path, no widening: one ldmatrix.trans of 32 keys x 16 columns of the fp8 V tile (as cp.async lands it) gives
//   thread (g, c), for keys 8m .. 8m + 7 (register m),
//   [V(8m+2c, 2g), V(8m+2c, 2g+1), V(8m+2c+1, 2g), V(8m+2c+1, 2g+1)].
//   The B fragment of m16n8k32 holds 4 consecutive k of column n = g per register (k = 4c .. 4c + 3, and + 16). Taking
//   the logical k 16h + 4c + i to be key 16h + 8 (i >> 1) + 2c + (i & 1), two byte permutations per register pair give
//   it: bytes 0, 2 of registers 0 and 1 (selector 0x6420) for column 2g, bytes 1, 3 (0x7531) for column 2g + 1; the
//   same from registers 2 and 3 for k + 16. On the A side the same order is free: thread (g, c) holds S's keys 2c, 2c+1
//   of every 8-key tile, so pack_p8 puts keys 2c, 2c+1 of S tile 4 ks + 2h and of S tile 4 ks + 2h + 1 in one register.
//   Columns 2g and 2g + 1 of a 16-column chunk are v12's even and odd accumulator tiles (pv_fold_block unchanged). Per
//   32-key x 32-column block and m16 tile: 2 ldmatrix, 8 byte permutations and 4 QMMA, against v14's 4 ldmatrix and 8
//   HMMA. No widen_v and no second group barrier: V is double-buffered in fp8 and read one tile late.
//
//   Accuracy (CPU emulation, bench.py-like Gaussian e4m3 inputs, against fp32 attention; the tests' limit is 1e-2).
//   e4m3 keeps 3 mantissa bits, so each P has up to 2^-4 relative error and the output's error falls with the number of
//   keys that share the weight:
//     all key tiles fp8, P = 2^(x - c_i) with v14's c_i      non-causal N=4096: 1.45e-2 (small P lose precision)
//     P' = 8 P (c_i - 3) so that small P stay normal         non-causal N=4096: 4.3e-3, N=2048: 8.3e-3
//     sink inputs (test_v10_newsoft.sink_inputs), N=2048     all tiles fp8: 2.4e-2; first key tile in fp16: 2.0e-4
//   So v15 rounds P' = 8 P, keeps the first key tile of each query tile (anchor, attention sinks) in fp16, and uses fp8
//   only when every row of the tile sees at least kFp8PvMinKeys keys. Causal N=4096, 16 heads, max error by the keys a
//   row sees: 1024-1535: 1.3e-2, 1536-2047: 8.5e-3, 2048-2559: 7.4e-3, 2560-3071: 6.5e-3, 3072-3583: 5.5e-3,
//   3584-4095: 4.2e-3 (d=128; d=64: 1.0e-2, 7.4e-3, 7.2e-3, 7.1e-3, 5.0e-3, 5.8e-3). 2560 keeps about 30% margin.
//   With 2560: non-causal N >= 2560 runs fully on fp8 P V (but its first key tile); causal N=4096 for 61% of its
//   FLOPs ((4096^2 - 2560^2) / 4096^2), N=8192 for 90%. forward_with_stats(..., fp8_pv_min_keys=0) turns it off.
//   (d) for fp8 tiles: P' above 448 saturates (largest e4m3), and the fp16 partial sums are no longer bounded by v10's
//   448 L_i rule with P' = 8 P. A row is counted when a lane's tile sum of P' exceeds 448 (so no single P' can have
//   saturated) or when its O or l ends up non-finite (an fp16 partial sum or S overflowed). Gaussian inputs: largest
//   lane sum 8 x 10.76 = 86.
//
// v14_shrinqload: v13_pingpong (below) with (1) fragments loaded before they are needed across the tensor phase's
// boundaries, and (2) a lighter softmax side.
//
//   v13 measured (ncu, N=4096, d=128, non-causal, 1.665 GHz): 1.367 ms (v11 1.473), tensor pipe busy 76.3% of the
//   elapsed time, SMs active 98.8%, 248 registers, no spills. Per warp and key tile (warp-state samples over the whole
//   kernel, 713 instructions x 5.56 cycles = 3966 cycles): tensor phase 1838 cycles for 1536 cycles of tensor work;
//   waiting for the token 383; the rest of the tile 1540 (loop top 380, softmax 471, widen_v 591, barriers 98). The
//   loop, 3761 cycles, is 2 x 1838 plus about 85 of hand-over: the tensor phase sets the pace, with only about 300
//   cycles of slack on the other side.
//   (1) The tensor phase lost about 70 cycles at its start (after the token: address math, then ldmatrix of V and its
//       latency before the first HMMA) and about 134 between P V and Q K^T (address math 39, 5 ldmatrix 26, then the
//       first QMMA waiting 55 on them). Now the first two V fragments of P V (block 0, keys 0..15) are loaded before
//       the token (vh_s is complete since the barrier that ended the previous tile), and the K fragments of Q K^T's
//       first k-step during P V, before the mma of its last column block (in the first tile, before the token).
//   (2) widen_v: 591 cycles, 357 of them waiting on shared-memory loads, and a 2-way bank conflict on its stores (8.46
//       M conflicts in the report: 4 chunks x 2 stores x 4 extra wavefronts per warp and tile). Each chunk's load came
//       right before its stores and the compiler can't tell v_s and vh_s apart, so the loads could not be issued
//       ahead. Now every load comes first; and a thread whose chunk has bit 2 set stores the odd columns first (the
//       byte permutation's selector picks which half is converted first, no extra instruction), so the 8 threads of a
//       quarter warp write 8 different 16-byte bank groups (CPU check of the addresses: 2-way -> conflict-free at
//       d=128; d=64 had no conflict). The K and V copies: about 100 instructions per tile at the loop top (row, bounds
//       check, 64-bit offset and swizzle for each 16-byte chunk). A thread's chunks are at fixed offsets from a tile's
//       first key (rows r0 + it x 16 or x 32, the same column; the swizzle repeats every 8 rows), so one source and one
//       destination offset per thread, computed once, plus one pointer add per tile, give all of its cp.async
//       (copy_contig; a tile that runs past the last key takes the general copy).
//   Estimate, not measured: tensor phase about 1670 cycles (the two gaps, about 170 cycles) and the other side well
//   under it: about 2 x 1670 + 85 = 3425 cycles per tile instead of 3761, so about 1.25 ms.
//
// v13_pingpong: v12_pingpong (below) with (1) V widened to fp16 once per warp group and tile, outside the tensor
// phase, and (2) persistent warp groups.
//
//   v12 measured (ncu, N=4096, d=128, non-causal, 1.665 GHz): 1.722 ms against v11's 1.473 ms. Elapsed 2,866,933
//   cycles with the SMs active 2,529,640 (88.2%; v11: 2,399,054 of 2,451,925, 97.8%): 5.4% more active cycles times
//   10.9% more idle SM time give the 16.9%. The ping-pong itself worked (math-pipe-throttle stall 1.39 -> 0.54 cycles
//   per instruction, so warp w and w + 4 do share a scheduler), but a warp alone in its tensor phase kept the tensor
//   pipe busy only 1536 of 2269 cycles per tile, and P V alone 1024 of 1663: 516 instructions, 64 of them HMMA, 131
//   widening V from fp8 to fp16 (411 cycles), 256 folding the fp16 partial sums into O (343 cycles), and the HMMA
//   themselves waiting 228 cycles on short dependencies. Q K^T: 512 of 606 cycles (ptxas puts 21 filler UIADD3 between
//   the 32 QMMA). Cycles from the warp-state samples of the loop: 864 instructions x 5.18 cycles = 4476 cycles per
//   warp and key tile, of which 1490 waiting for the token.
//
//   (1) Every warp widened the whole V tile, so a group widened it 4 times, inside its tensor phase. Now the group
//       widens it once, after its softmax, between two group barriers: each thread the 16-byte chunks it copied (4 byte
//       permutations and 8 conversions per chunk), into an fp16 tile (vh_s) whose rows hold, in each group of 16
//       columns, the 8 even columns and then the 8 odd ones. ldmatrix.trans of that tile gives the B fragments of
//       v12's even and odd accumulator tiles directly (pv_block_h), so the tensor phase's P V is ldmatrix + HMMA +
//       the fold. V_t lands during its tile, is widened after its softmax, and its P V runs in the next tensor phase.
//       One fp8 V buffer and one fp16 V buffer; shared memory per block 74.0 KB (d=128) or 82.2 KB (causal d=128,
//       d=64), one block per SM as before.
//   (2) v12 ran 256 blocks of 2 query tiles on 58 SMs, one block per SM: 5 rounds of whole blocks, the last one with
//       24 blocks (34 SMs idle). Now prefill without split-KV launches one block per SM, and each warp group takes
//       query tiles from a counter (atomicAdd), the longest first with the causal mask. A group whose partner has no
//       tile left gets the token back at once and runs at the speed of a lone warp. The last group to finish resets
//       the counter for the next call. Split-KV (few query tiles) keeps v12's one tile per group.
//   Estimate, not measured: if (1) takes the 411 widening cycles out of each tensor phase, 4476 -> about 3716 cycles
//   per key tile (x0.83); if (2) brings the idle SM time back to v11's 2%, x0.90: about 1.29 ms.
//
//   Measured with (1) and (2), 128 x 32 tiles (ncu as above): 1.677 ms. The estimate was wrong on both counts:
//   - SMs active 88.9% of the time (busiest SM 2,789,849 cycles, least busy 2,236,555): non-causal query tiles are all
//     the same size, 512 of them for 116 warp groups is 4.41 rounds, and a counter can't split a tile. Causal tiles
//     differ in length and do gain from (2).
//   - Tensor phase 2119 -> 2043 cycles per warp and tile (v12's per-phase cycles above were normalized over the loop's
//     samples only, 7% high: 2119, not 2269). The widening instructions had mostly been issued while earlier HMMA ran,
//     so taking them out saved little. The largest loss left: after the last P V HMMA, ptxas put 172 of the 256 fold
//     instructions in one run (189 cycles with no mma in flight), while Q K^T waits 238 cycles on 22 filler UIADD3.
//   So:
//   (A) Non-causal d=128 uses the causal configuration's tiles: 64 query rows per group (one m16 tile per warp) and
//       64-key tiles, Q in registers. 1024 query tiles for 116 groups is 8.83 rounds (last one 83% full, against 41%),
//       and the folds are 128 instructions per 1536 tensor cycles instead of 256. bench.py at N=4096 (2295 MHz): the
//       causal case ran at 133 TFLOPS with these tiles, the non-causal one at 118 with 128 x 32. Cost: each K and V
//       tile is loaded per 64 query rows instead of 128. Overflow check (d) with 64-key tiles, CPU simulation on
//       Gaussian e4m3 q, k (16 heads, N=4096): largest L_i 10.76 against the limit 18.28, no row over it.
//   (B) The folds are placed in the source: the fold of P V column block j - 1 right after the mma of block j, and the
//       folds of the last two blocks between the k-steps of Q K^T (none after the last k-step, so the tensor phase
//       still ends on mma).
//
// v12_pingpong: v11_ovrwarp (below) with FlashAttention-3's ping-pong scheduling between two warp groups.
//
//   Before (ncu, N=4096, d=128, non-causal, 1.665 GHz): v10 1.485 ms, tensor pipe busy 70.2%; v11 1.473 ms, 70.8%.
//   Both: 255 registers, 2 blocks of 4 warps per SM, so 2 warps per scheduler (1.91 active, 0.53 eligible). v11's
//   interleaving never reached the machine code: ptxas issued the 64 P V HMMA of a tile first and put 23 of the tile's
//   32 EX2 after them (v10 had 21 EX2 between its HMMA). A warp issues in order and mma.sync has no queue, so nothing
//   overlapped. The tail showed the same thing from the other side: a block alone on an SM ran at 95.6% of the
//   throughput of two, so the second warp of a scheduler hid almost nothing. Both warps of a scheduler run the same
//   code, so they tend to want the tensor pipe at the same time and leave it idle at the same time.
//
//   Tensor time of one warp and one 32-key tile (d=128, 32 rows): 32 QMMA.16832.F16 (8192 FLOP each) + 64
//   HMMA.16816.F16 (4096 FLOP each), at 512 and 256 FLOP per clock per scheduler (2048 and 1024 per SM, measured):
//   32 * 16 + 64 * 16 = 1536 clocks. The rest of the tile (widen S, 32 FFMA + 32 EX2 + 32 FADD, pack P) is a few
//   hundred clocks, so one warp's tensor work can cover the other warp's softmax.
//
//   Ping-pong (FlashAttention-3, Shah et al. 2024, section 3.1, arXiv 2407.08608): the block has two groups of 4 warps.
//   Warp w and warp w + 4 share a scheduler (scheduler = warp id % 4, measured on Volta and Turing by Jia et al.,
//   arXiv 1804.06826 and 1903.07486; NVIDIA does not guarantee it). Each group works like a whole v11 block (its own
//   query tile, its own K and V tiles and shared memory, its own barriers: named barrier 1 + group, 128 threads) and
//   alternates two phases:
//     tensor phase   P V of the previous computed tile, then S = Q K^T of this one: mma only
//     softmax phase  widen S, mask, exponentials, sums, pack P; wait for the copies; group barrier
//   A token, two named barriers used as FlashAttention-3's warp_scheduler_barrier_sync / _arrive (bar.sync /
//   bar.arrive, 256 threads), lets one group at a time run its tensor phase. While group 0 feeds the tensor pipe of
//   each scheduler, group 1 runs its softmax on the same scheduler; then they swap. The groups of a block can have
//   different numbers of tiles (causal mask, skipping (b), a spare group when the query tiles are odd): a group that
//   is done keeps handing the token back until the other one is done (pp_drain).
//   K gets a second buffer too, so a tile needs one group barrier instead of two. Shared memory: 2 x 32.1 KB = 64.3 KB
//   per block; 8 warps x 255 registers fill the register file. 1 block per SM, so 2 warps per scheduler, as before;
//   active warps per scheduler stay at 2, and what should change is the tensor pipe's busy time.
//
// v11_ovrwarp (measured above: no gain. v12 keeps its P V one tile late and its second V buffer, not the interleaving):
//
//   v10's ncu report (N=4096, d=128, fp16 Q K^T): the tensor pipe was busy 70% of the time, no other pipe above 22%,
//   and a block running alone on an SM (the tail) reached 95.6% of the throughput of two blocks: the second warp of a
//   scheduler barely hides the first one's stalls, most likely because both run the same code in the same phase
//   (mma together, softmax together). So each warp now overlaps its own work: the P V of computed tile i runs during
//   tile i + 1, in its 32-column blocks, each followed by a slice of the exponentials of tile i + 1 in one basic block
//   (no branch between them), so that ptxas can put exponentials between the mma. With the fixed shift every P V adds
//   into O with alpha = 1, so running it one tile late changes nothing in the math (v9's P V-behind loop needed to
//   carry alpha along). V is double-buffered: V of computed tile i is in buffer i % 2 (computed tiles, so skipping (b)
//   keeps working). Costs: the previous P in fp16 registers (16 at d=128 with 32- or 64-key tiles, 32 at d=64 with
//   128-key tiles) and a second V buffer (4 to 16 KB of shared memory; 2 blocks per SM still fit).
//
// v10_newsoft: v9_updated (below) with a new softmax for prefill: a fixed shift per row anchored on the first key
// tile (a), Q K^T with fp16 accumulation (f), an overflow counter (d), and optional exact skipping of key tiles (b).
// No fallback: a row that overflows has an untrustworthy output (inf, NaN or beyond fp16 rounding); forward_with_stats
// counts such rows. Known limitation, to be fixed.
//
// Softmax is shift-invariant: softmax(S_i) = 2^(x_i - c) / sum_j 2^(x_ij - c) for any c (x = S scale log2(e)). The
// online softmax tracks the running row max only to keep 2^(x - c) in range; v10 fixes c per row instead.
//
//   (a) Anchored shift. c_i = m0_i + h, with m0_i the row's exact max over the block's first key tile (a row that
//       sees any key of the block's range sees the range's first key) and h = kAnchorHeadroom = 3. At the row's real
//       max m_i >= m0_i, P = 2^(m_i - c_i) >= 2^-3: l_i >= 2^-3 and the largest P stay normal fp16 numbers (the
//       online softmax has l_i >= 1). After the first tile there is no row max, no quad shuffle, no alpha and no
//       rescale: P comes straight from the Q K^T accumulators (one FFMA + one EX2) and P V adds into O with alpha = 1.
//       In v9's ncu report (N=4096, d=128) that bookkeeping was 10.8% of the warp stall samples and 11.3% of the
//       instructions. (A first version took c_i from a Cauchy-Schwarz bound |q_i| max_j |k_j|: on Gaussian inputs
//       it overshot the real max by about 15 in base 2, 9% of the rows failed its precision check, and every block
//       of 128 rows fell back to the online softmax, so the kernel ran twice. Simulated, 2026-11-28.)
//   (d) Overflow counter (no recompute). A later tile can exceed m0_i, so P can exceed 1. Change 1's fp16 partial of
//       one tile is at most sum_j P_ij |v_j| <= 448 sum_{j in tile} P_ij <= 448 * 4 * L_i, where L_i is the largest
//       sum of one tile's P held by one lane (each lane of a quad holds a quarter of a tile's keys). The kernel tracks
//       L_i; a row that sees a key with 4 * 448 * L_i > 32752 (half of the largest fp16: rounding margin) or a
//       non-finite l_i is counted by forward_with_stats (forward skips the check). Simulated on Gaussian inputs
//       (d=128 and 64, both masks, N=4096 and 8192): no row overflows with h = 3.
//   (b) Exact tile skipping, opt-in: forward_with_stats(..., skip=True). Gaussian keys never allow it, and it needs
//       a pass over K (myfa_v16_meta_kernel): kn_T = max_{j in T} |k_j| for every key tile (square root rounded up).
//       Cauchy-Schwarz: x_ij <= scale_log2 |q_i| kn_T (1 + 2^-8) (the margin covers the fp8 mma's accumulation error,
//       about 2^-12, and the norms' rounding). If scale_log2 q_max kn_T (1 + 2^-8) <= m0_min + h - (kSkipLog2 + 2)
//       (q_max, m0_min: over the block's rows), every P of the tile is below 2^-26, would round to 0 in the fp16 P
//       anyway, and the tile is neither loaded nor computed. The first tile, which gives the anchors, always runs.
//   (f) Q K^T with fp16 accumulation (QMMA.16832.F16): measured 2048 FLOP per clock per SM on this GPU, against 1024
//       for fp32 accumulation, so the tensor floor of S drops by half (N=4096, d=128: 0.695 -> 0.348 ms at 1.665 GHz;
//       the whole floor 1.390 -> 1.043 ms). S is held as 16 fp16x2 registers per thread instead of 32 floats, then
//       widened to fp32 (exactly) for the mask, the anchors and the exponentials. Precision: the running sum is an
//       fp16 (2^-11 relative) after each 32-wide k-step; a CPU emulation of that rounding on bench.py's inputs gave a
//       max error of 2.1e-3 (d=128, causal), 2.5e-4 (d=128), 1.0e-3 / 1.9e-4 (d=64), against the 1e-2 limit
//       (2026-11-28). Overflow: |S| > 65504 becomes +-inf. +inf reaches the exponentials (or the anchor: inf - inf =
//       NaN): the row's output is wrong, and its lane sums of (d) are inf or NaN, so forward_with_stats counts it.
//       -inf (a score below -65504) gives P = 0, its value in the limit. On bench.py's inputs |S| <= 63.
//   Measuring: forward_with_stats returns [tiles skipped, rows that failed the overflow check (d), blocks].
//
// v9_updated: v8_unified (below) plus the changes for fp8 prefill listed here (RTX 4080 Laptop, sm_89).
//
//   1. P V accumulates in fp16 inside a key tile, then in fp32 across tiles (two-level accumulation).
//      Tensor-core rates on this GPU, FLOP per clock per SM, measured with mma.sync back to back (2026-11-28) and
//      equal to the Ada whitepaper v2.02: f16 x f16 -> f32 512, f16 x f16 -> f16 1024, e4m3 x e4m3 -> f32 1024.
//      P V was the 512 path: two thirds of the tensor time. With an fp16 accumulator it runs at 1024.
//      No overflow is possible: p <= 1 (the row max includes the current tile) and |v| <= 448 (largest e4m3), so
//      a tile's partial sum is at most kBlockN * 448 = 28,672 (64 keys) or 57,344 (128 keys) < 65,504 (largest
//      fp16). The partial starts at 0 every tile and is folded into the fp32 O with one FFMA that also applies
//      alpha: O = alpha O + partial.
//   2. A warp may own 32 query rows (two m16 tiles) instead of 16: every K and V fragment it loads from shared
//      memory, and every fp8 -> fp16 widening of V, then feeds twice as many mma. FlashAttention-2 uses 128 x 32
//      tiles with 4 warps (32 rows per warp) for d=128 non-causal on sm86/sm89 (flash_fwd_launch_template.h).
//      Q can stay in registers or be read again from shared memory every tile (as FlashAttention-2 does), which
//      frees 32 registers for the second m tile.
//   3. Three forms of the main loop (Cfg::kLoop): plain (one S), S-ahead (v8's overlap: S_{t+1} during the softmax
//      of S_t, a second fp32 S) and P V-behind (P_{t-1} V_{t-1} during the softmax of S_t: the previous P in fp16,
//      half the registers of an S, and two V buffers).
//   Measured (ncu, N=4096, d=128, non-causal, 1.665 GHz locked): v8_unified 2.357 ms, v9 with 32 rows per warp,
//   32-key tiles, plain loop, Q in shared memory 1.698 ms (1.39x). Each case's configuration is in Tiles (host
//   side); tune_v9.py times candidates against each other.
//
// What follows is v8_unified's description, still true of this file.
//
// v8_unified: one attention kernel with every idea of v4 to v8 (guide sections 0.4 and 0.5).
//
//   forward(q, k, v, causal) -> o          prefill: q [B, Hq, N, d], k and v [B, Hkv, N, d] (Hkv divides Hq)
//   decode(q, k_cache, v_cache, block_table, seq_lens, num_splits=0, k_scale=1, v_scale=1, q_scale=1) -> o
//                                          decode: q [B, Hq, d] (or [B, Hq, Nq, d]: the last Nq tokens of each
//                                          sequence, causal), K and V in a paged cache
//
// Both run the same kernel, myfa_v16_kernel. v3 is the starting point (tensor cores, P in registers, 4 warps of
// 16 query rows each). On top of it:
//
//   v4  cp.async pipeline. Tiles go global -> shared memory without passing through registers, one K and one V
//       buffer: K_{t+1} is copied while P V_{t-1} runs, V_t while S_{t+1} and the softmax of S_t run.
//       Inside each warp, S_{t+1} = Q K_{t+1}^T is issued between the instructions of the softmax of S_t
//       (FlashAttention-3's intra-warpgroup overlap, with mma.sync): the tensor cores work while the softmax runs.
//   v5  XOR swizzle instead of padding: 16-byte chunk c of row r is stored at position c ^ (r % 8). Every
//       ldmatrix stays conflict-free without the 16 bytes of padding per row (1/8 of a 128-byte fp8 row).
//   v6  causal: key tiles that every row of the block masks are never loaded, the mask is only computed on
//       tiles that need it, and the longest query tiles are launched first.
//   v7  exp2 with log2(e) folded into the scale: each probability is one FFMA + one MUFU.EX2, and the row max
//       is taken on raw scores. Tile sizes chosen by measurement (see Tiles below).
//   v8  - grouped-query attention: the G query heads that share a KV head are rows of the same block
//         (row = token * G + head in group), so each K/V tile is loaded once for all G heads;
//       - a paged KV cache: key j of sequence b is row (block_table[b][j / page_size] * page_size + j % page_size)
//         of the cache; the page ids of tile t+1 are fetched while tile t is computed;
//       - split-KV: when (query tiles x B x Hkv) blocks can't fill the GPU (decode), the keys are cut into
//         num_splits chunks, one block each. Every block writes its normalized partial O and its log-sum-exp;
//         the last block of a query tile to finish (an atomic counter tells it) merges them:
//            o = sum_s w_s o_s,  w_s = 2^(lse_s - M) / sum_s' 2^(lse_s' - M)   (guide section 0.5, base 2).
//         So the merge needs no second kernel.
//       - fp8 everywhere: q, k, v and the KV cache are fp8 e4m3, with per-tensor scales in decode (SGLang's
//         --kv-cache-dtype fp8_e4m3, k_scale / v_scale, and q_scale): half the bytes of fp16.
//
// Types: fp8 e4m3 is the only input type (fp16, bf16 and e5m2 are rejected); o is fp16.
//   Q K^T  QMMA m16n8k32 (fp8 tensor cores, v3): Q and K go from global memory to the tensor cores in fp8.
//   P V    V stays fp8 in shared memory (cp.async copies bytes; it can't convert). ldmatrix.trans moves 16-bit
//          pairs, one byte permutation regroups them by column and one instruction widens each pair to fp16
//          (pv_block below); P is fp16, HMMA m16n8k16.
// Head dimension 64 or 128.

#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <type_traits>
#include <tuple>
#include <vector>

namespace {

constexpr int kMaxGrid = 65535;  // gridDim.y and gridDim.z limit
constexpr int kMaxSplits = 64;   // two per lane in the merge
constexpr float kLog2e = 1.4426950408889634f;
// v10 (see the top of the file).
constexpr float kAnchorHeadroom = 3.0f;                      // (a): c_i = m0_i + 3, base 2
constexpr float kLaneSumLimit = 32752.0f / (4.0f * 448.0f);  // (d): 4 * 448 * L_i <= 32752
constexpr int kSkipLog2 = 25;                                // (b): skip when every P is below 2^-(kSkipLog2 + 1)
constexpr float kNormMargin = 1.00390625f;                   // (b): 1 + 2^-8
// v15: fp8 P V (see the top of the file).
constexpr int kFp8PvMinKeys = 2560;      // default p.fp8_pv_min_keys: fewest keys a row must see
constexpr float kFp8PExtraLog2 = 3.0f;   // P' = 2^3 P: c_i - 3
constexpr float kFp8PMax = 448.0f;       // largest e4m3: (d) counts a row whose lane tile sum of P' exceeds it

using fp8 = __nv_fp8_e4m3;  // the only input type of v8

// ================================================================================================ PTX wrappers

// Q K^T: d += a * b for one 16 x 8 tile, k = 32 fp8 e4m3 values (QMMA). Fragment layouts: v3_mma.cu.
__device__ __forceinline__ void mma_e4m3(float (&d)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
    asm volatile("mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
// v10 (f): the same with an fp16 accumulator (QMMA.16832.F16, twice the rate). d[0] holds row g, columns 2c and 2c+1
// (fp16 pair); d[1] holds row g+8: the elements of d[0..1] and d[2..3] of mma_e4m3.
__device__ __forceinline__ void mma_e4m3_acc16(uint32_t (&d)[2], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
    asm volatile("mma.sync.aligned.m16n8k32.row.col.f16.e4m3.e4m3.f16 {%0,%1}, {%2,%3,%4,%5}, {%6,%7}, {%0,%1};\n"
                 : "+r"(d[0]), "+r"(d[1])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
// P V: d += a * b for one 16 x 8 tile, k = 16 fp16 values (HMMA).
__device__ __forceinline__ void mma_f16(float (&d)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
// P V with an fp16 accumulator (HMMA.16816.F16, twice the rate of the fp32 one on this GPU). d[0] holds row g,
// columns 2c and 2c+1 (fp16 pair); d[1] holds row g+8: the same elements as d[0..1] and d[2..3] of mma_f16.
__device__ __forceinline__ void mma_f16_acc16(uint32_t (&d)[2], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 {%0,%1}, {%2,%3,%4,%5}, {%6,%7}, {%0,%1};\n"
                 : "+r"(d[0]), "+r"(d[1])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

__device__ __forceinline__ void ldmatrix_x4(uint32_t (&r)[4], const unsigned char* row) {
    const auto addr = static_cast<uint32_t>(__cvta_generic_to_shared(row));
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
                 : "r"(addr));
}
__device__ __forceinline__ void ldmatrix_x4_trans(uint32_t (&r)[4], const unsigned char* row) {
    const auto addr = static_cast<uint32_t>(__cvta_generic_to_shared(row));
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
                 : "r"(addr));
}

// 16 bytes global -> shared memory without registers. valid = false reads nothing and writes 16 zero bytes.
// .cg: cached in L2 only (each tile is copied once per block).
__device__ __forceinline__ void cp_async_16(unsigned char* smem_dst, const void* gmem_src, bool valid) {
    const auto dst = static_cast<uint32_t>(__cvta_generic_to_shared(smem_dst));
    const int src_bytes = valid ? 16 : 0;
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(dst), "l"(gmem_src), "r"(src_bytes));
}
__device__ __forceinline__ void cp_async_commit() { asm volatile("cp.async.commit_group;\n" ::); }
// Wait for all of this thread's copies; __syncthreads() afterwards makes every thread's copies visible.
__device__ __forceinline__ void cp_async_wait_all() { asm volatile("cp.async.wait_group 0;\n" ::: "memory"); }

// v12: named barriers. bar.sync waits until `threads` threads have reached barrier `id` (with bar.sync or bar.arrive);
// bar.arrive counts this warp and goes on. Both order the shared-memory accesses made before them, for the threads
// that wait on the barrier. Barrier 0 is __syncthreads. Used by warp-uniform code only (.aligned).
constexpr int kGroupBar = 1;  // 1 + group: the 128 threads of one warp group
constexpr int kTokenBar = 3;  // 3 + group: group `group` waits there for the ping-pong token (256 threads)
__device__ __forceinline__ void named_bar_sync(int id, int threads) {
    asm volatile("bar.sync %0, %1;\n" ::"r"(id), "r"(threads) : "memory");
}
__device__ __forceinline__ void named_bar_arrive(int id, int threads) {
    asm volatile("bar.arrive %0, %1;\n" ::"r"(id), "r"(threads) : "memory");
}

// 2^x in one MUFU.EX2. ex2(-inf) = 0.
__device__ __forceinline__ float ex2(float x) {
    float y;
    asm("ex2.approx.ftz.f32 %0, %1;\n" : "=f"(y) : "f"(x));
    return y;
}

// ================================================================================================ conversions

// Two fp32 values rounded into one register of two fp16 values, lo in the low half.
__device__ __forceinline__ uint32_t pack_half2(float lo, float hi) {
    const __half2 h = __floats2half2_rn(lo, hi);
    return *reinterpret_cast<const uint32_t*>(&h);
}
__device__ __forceinline__ void store_half2(__half* dst, float lo, float hi) {
    *reinterpret_cast<uint32_t*>(dst) = pack_half2(lo, hi);
}
__device__ __forceinline__ void store_half4(__half* dst, float a, float b, float c, float d) {
    *reinterpret_cast<uint2*>(dst) = make_uint2(pack_half2(a, b), pack_half2(c, d));
}

// One register of two fp16 values -> two fp32 values (exact).
__device__ __forceinline__ float2 half2_to_float2(uint32_t h) {
    return __half22float2(*reinterpret_cast<const __half2*>(&h));
}

// Two fp8 e4m3 values (low byte first) -> two fp16 values in one register, low half first. Exact; one instruction.
__device__ __forceinline__ uint32_t e4m3x2_to_half2(uint32_t two_bytes) {
    const __half2_raw h = __nv_cvt_fp8x2_to_halfraw2(static_cast<__nv_fp8x2_storage_t>(two_bytes), __NV_E4M3);
    return static_cast<uint32_t>(h.x) | (static_cast<uint32_t>(h.y) << 16);
}

// v15: four fp32 values rounded to e4m3 (saturating at 448) in one register, a in the low byte.
// __nv_cvt_float2_to_fp8x2 puts .x in the low byte.
__device__ __forceinline__ uint32_t fp8x4(float a, float b, float c, float d) {
    const uint32_t lo = __nv_cvt_float2_to_fp8x2(make_float2(a, b), __NV_SATFINITE, __NV_E4M3);
    const uint32_t hi = __nv_cvt_float2_to_fp8x2(make_float2(c, d), __NV_SATFINITE, __NV_E4M3);
    return lo | (hi << 16);
}

__device__ __forceinline__ float quad_max(float x) {
    x = fmaxf(x, __shfl_xor_sync(0xffffffffu, x, 1));
    return fmaxf(x, __shfl_xor_sync(0xffffffffu, x, 2));
}
__device__ __forceinline__ float quad_sum(float x) {
    x += __shfl_xor_sync(0xffffffffu, x, 1);
    return x + __shfl_xor_sync(0xffffffffu, x, 2);
}
__device__ __forceinline__ float warp_max(float x) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) x = fmaxf(x, __shfl_xor_sync(0xffffffffu, x, off));
    return x;
}
__device__ __forceinline__ float warp_sum(float x) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) x += __shfl_xor_sync(0xffffffffu, x, off);
    return x;
}
__device__ __forceinline__ float warp_min(float x) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) x = fminf(x, __shfl_xor_sync(0xffffffffu, x, off));
    return x;
}

// v10 (b): the sum of the squares of the 16 fp8 e4m3 values of a 16-byte chunk, in fp32 (each square is exact).
__device__ __forceinline__ float e4m3x16_sum_sq(uint4 w) {
    const uint32_t words[4] = {w.x, w.y, w.z, w.w};
    float s = 0.0f;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            const float2 f = half2_to_float2(e4m3x2_to_half2((words[i] >> (16 * h)) & 0xffffu));
            s = fmaf(f.x, f.x, s);
            s = fmaf(f.y, f.y, s);
        }
    }
    return s;
}

// ================================================================================================ configuration

// v5: byte offset of 16-byte chunk `chunk` of row `row` in a swizzled tile with rows of kRowBytes bytes.
// An ldmatrix reads one chunk position from 8 consecutive rows; the XOR sends those 8 reads to 8 different
// 16-byte groups of banks. Rows of 64 bytes (fp8, d=64) put two rows in one 128-byte line: XOR with (row/2) % 4.
template <int kRowBytes>
__device__ __forceinline__ int swz(int row, int chunk) {
    constexpr int kChunks = kRowBytes / 16;
    static_assert(kChunks == 4 || kChunks >= 8, "rows of 64, 128 or 256 bytes");
    if constexpr (kChunks >= 8) {
        return row * kRowBytes + ((chunk ^ (row & 7)) << 4);
    } else {
        return row * kRowBytes + ((chunk ^ ((row >> 1) & 3)) << 4);
    }
}

// Main-loop forms (Cfg::kLoop), change 3.
//   kLoopPlain     one S in registers; per tile: S = Q K^T, softmax, P V (FlashAttention-2).
//   kLoopSAhead    S_{t+1} = Q K_{t+1}^T is issued between the softmax instructions of S_t (v4/v8): the tensor cores
//                  work during the softmax; costs a second S in fp32 registers.
//   kLoopPvBehind  P_{t-1} V_{t-1} is issued between the softmax instructions of S_t: the same overlap, but the extra
//                  state is P_{t-1} packed in fp16 (half the registers of an S) and a second V buffer.
//   kLoopFixedShift  v10: one S in registers, P = 2^(x - c_i) with the anchored shift of (a), Q K^T in fp16 (f) if
//                    kQkAcc16, the overflow counter (d), tiles skipped by (b) if asked. v11: P V one tile late (two V
//                    buffers). v12: two K buffers, and with kGroups = 2 the tensor phases of the block's two warp groups
//                    take turns (ping-pong). v13: one fp8 V buffer, widened into an fp16 tile once per group.
constexpr int kLoopPlain = 0, kLoopSAhead = 1, kLoopPvBehind = 2, kLoopFixedShift = 3;

template <int D_, int kWarps_, int kMTiles_, int kBlockN_, bool kPaged_, int kRegFloor_, int kLoop_, bool kQInRegs_,
          bool kPvAcc16_, bool kQkAcc16_ = false, int kGroups_ = 1>
struct Cfg {
    static constexpr int D = D_;
    static constexpr int kWarps = kWarps_;
    static constexpr int kThreads = kWarps * 32;  // threads of one warp group (the whole block when kGroups = 1)
    static constexpr int kGroups = kGroups_;      // v12: warp groups per block; 2: ping-pong (top of the file)
    static constexpr int kBlockThreads = kGroups * kThreads;
    static constexpr int kMTiles = kMTiles_;            // m16 tiles of query rows per warp (v3: 1)
    static constexpr int kWarpRows = 16 * kMTiles;      // query rows per warp
    static constexpr int kBlockM = kWarps * kWarpRows;  // query rows per block
    static constexpr int kBlockN = kBlockN_;            // keys per tile
    static constexpr bool kPaged = kPaged_;
    static constexpr int kLoop = kLoop_;          // kLoopPlain, kLoopSAhead or kLoopPvBehind
    static constexpr bool kQInRegs = kQInRegs_;  // Q fragments in registers, or read from shared memory every tile
    static constexpr bool kPvAcc16 = kPvAcc16_;  // P V accumulates in fp16 inside a tile (change 1)
    static constexpr bool kQkAcc16 = kQkAcc16_;  // v10 (f): the fixed-shift loop's Q K^T accumulates in fp16

    static constexpr int kRowBytes = D;             // one row of Q, K or V: D fp8 values
    static constexpr int kQKSteps = kRowBytes / 32;  // QMMA k-steps along d (Q fragments per row pair)
    static constexpr int kSTiles = kBlockN / 8;
    static constexpr int kPKSteps = kBlockN / 16;   // P V k-steps (16 keys each)
    static constexpr int kOTiles = D / 8;
    // V_{t-1} stays while V_t is copied (P V-behind; v11: the fixed-shift loop too)
    // (v13: the fixed-shift loop widens V_t into vh within its own tile, so one fp8 buffer was enough; v15: fp8 P V
    // reads the fp8 tile one tile late, so two again)
    static constexpr int kVBufs = (kLoop == kLoopPvBehind || kLoop == kLoopFixedShift) ? 2 : 1;
    // v12: K of the next tile is copied while this tile's K is read (fixed-shift loop): one group barrier per tile
    static constexpr int kKBufs = kLoop == kLoopFixedShift ? 2 : 1;

    // Byte offsets in one warp group's shared memory (v12: group g's starts at g * kGroupSmem). Q in registers:
    // K | Q, then V | flag (Q is only needed until each warp has its fragments, so the V buffers reuse its space).
    // Q read every tile: K | V | Q | flag. K and V: kKBufs and kVBufs tiles. v13: the fp16 V tile (vh) before flag.
    static constexpr int kTileBytes = kBlockN * kRowBytes;  // one K or V tile
    static constexpr int kVBytes = kVBufs * kTileBytes;
    static constexpr int kQBytes = kBlockM * kRowBytes;
    static constexpr int kK = 0;
    static constexpr int kV = kKBufs * kTileBytes;
    static constexpr int kQ = kQInRegs ? kV : kV + kVBytes;
    static constexpr int kVhBytes = kLoop == kLoopFixedShift ? kBlockN * 2 * kRowBytes : 0;  // v13 (1): fp16 V
    static constexpr int kVh = kQInRegs ? kV + (kQBytes > kVBytes ? kQBytes : kVBytes) : kQ + kQBytes;
    static constexpr int kFlag = kVh + kVhBytes;  // "last split" flag
    static constexpr int kScratch = kFlag + 16;  // v10 (b): two floats per warp for block reductions
    static constexpr int kClaim = kScratch + 64;  // v13 (2): the work item this group claimed
    static constexpr int kSmemBytes = kClaim + 16;                   // one warp group
    static constexpr int kGroupSmem = (kSmemBytes + 127) / 128 * 128;  // v12: 128-byte aligned for the swizzle
    static constexpr int kPingPong = kGroups * kGroupSmem;            // v12: pp_done[2] (ping-pong only)
    static constexpr int kBlockSmemBytes = kPingPong + (kGroups > 1 ? 16 : 0);

    // Register target for __launch_bounds__: as many blocks as fit in shared memory, but not so many that a
    // thread gets fewer than kRegFloor registers (see Tiles).
    static constexpr int kRegFloor = kRegFloor_;
    static constexpr int kSmemBlocks = (100 * 1024) / (kBlockSmemBytes + 1024);
    static constexpr int kRegBlocks = 65536 / (kBlockThreads * kRegFloor);
    static constexpr int kFitBlocks = kSmemBlocks < kRegBlocks ? kSmemBlocks : kRegBlocks;
    static constexpr int kMinBlocks = kFitBlocks < 1 ? 1 : kFitBlocks;

    static_assert(kBlockN % 32 == 0, "P V steps over 16 keys; the softmax splits S into quarters of 8-key tiles");
    static_assert(kBlockSmemBytes <= 101376, "more than the 99 KiB of shared memory a block can have on sm_89");
    // Change 1's overflow bound: a tile's fp16 partial sum is at most kBlockN * 448 (see the top of the file).
    static_assert(!kPvAcc16 || kBlockN * 448 <= 65504, "fp16 P V partial sums could overflow");
    // P V-behind adds P_{t-1} V_{t-1} to O after the softmax of S_t has computed alpha_t: only the fp16 partial
    // (folded in with its own alpha_{t-1}) keeps the order right.
    static_assert(kLoop != kLoopPvBehind || kPvAcc16, "the P V-behind loop needs fp16 P V accumulation");
    // v10: (d) bounds change 1's fp16 partial sums; (b) reads the metadata of contiguous K.
    static_assert(kLoop != kLoopFixedShift || (kPvAcc16 && !kPaged), "fixed shift: prefill with kPvAcc16");
    static_assert(2 * kWarps <= 16, "kScratch holds two floats per warp");
    // (f): an fp16 overflow of S is only counted by (d), not recomputed.
    static_assert(!kQkAcc16 || kLoop == kLoopFixedShift, "fp16 Q K^T only in the fixed-shift loop");
    // v12: the token has two sides, and only the fixed-shift loop takes and hands it over.
    static_assert(kGroups == 1 || (kGroups == 2 && kLoop == kLoopFixedShift), "ping-pong: 2 groups, fixed shift");
};

// Runtime arguments.
struct Params {
    const void* q;
    const void* k;
    const void* v;
    void* o;
    float* o_part;          // [num_splits, B, Hq, Nq, d]   (num_splits > 1 only)
    float* lse_part;        // [num_splits, B, Hq, Nq], base 2
    int* counters;          // one per (query tile, b, kv head); 0 between calls
    const int* block_table; // [B, max_pages] (paged only)
    const int* seq_lens;    // [B] (paged only)
    float* k_norm;          // v10 (b): [B * Hkv, meta_tiles] largest key norm of each key tile (skip only)
    int meta_tiles;         // v10 (b): key tiles of kBlockN keys per (sequence, KV head)
    int* stats;             // v10, optional: [tiles skipped, rows that failed the overflow check (d), blocks]
    bool skip;              // v10 (b): skip key tiles that provably contribute nothing (needs k_norm)
    int* work;              // v13 (2), persistent launch: [next work item, warp groups done]; 0 between calls
    bool persistent;        // v13 (2): the warp groups take query tiles from work[0] (prefill without split-KV)
    int fp8_pv_min_keys;    // v15: fp8 P V for a query tile whose rows all see at least this many keys; 0: never
    int batch, q_heads, kv_heads, group;
    int nq;                 // query tokens per sequence
    int nk;                 // keys per sequence (contiguous K/V only)
    int max_pages, page_size;
    int num_splits;
    float scale_log2;       // softmax scale * q_scale * k_scale * log2(e)
    float v_scale;
    bool causal;            // query token i sees keys j <= i + (L - nq)
};

// Rows and chunks a thread copies in a tile of kRows rows of kRowBytes bytes.
template <class C, int kRows, int kRowBytes>
struct TileCopy {
    static constexpr int kChunksPerRow = kRowBytes / 16;
    static constexpr int kChunks = kRows * kChunksPerRow;
    static constexpr int kIters = (kChunks + C::kThreads - 1) / C::kThreads;
    static constexpr int kRowStep = C::kThreads / kChunksPerRow;  // threads per row divide the block evenly
    static_assert(C::kThreads % kChunksPerRow == 0, "a thread keeps the same chunk column in every row");
    // v12: the thread's index inside its warp group (each group copies its own tiles)
    __device__ static int tid() {
        if constexpr (C::kGroups == 1) {
            return static_cast<int>(threadIdx.x);
        } else {
            return static_cast<int>(threadIdx.x) % C::kThreads;
        }
    }
    __device__ static bool active(int it) { return kChunks % C::kThreads == 0 || tid() + it * C::kThreads < kChunks; }
    __device__ static int row(int it) { return tid() / kChunksPerRow + it * kRowStep; }
    __device__ static int chunk() { return tid() % kChunksPerRow; }
};

// Where the keys of one (sequence, KV head) are: contiguous rows, or pages through the block table.
template <class C>
struct KVSource {
    using Copy = TileCopy<C, C::kBlockN, C::kRowBytes>;
    const fp8* k;
    const fp8* v;
    const int* table;
    int64_t token_stride;  // elements between keys j and j + 1 of a page (contiguous: d)
    int page_size;
    int len;               // keys of this sequence

    // Paged: the page id of every row this thread will copy in the tile starting at key j0.
    __device__ void fetch_pages(int (&pages)[Copy::kIters], int j0) const {
        if constexpr (C::kPaged) {
#pragma unroll
            for (int it = 0; it < Copy::kIters; ++it) {
                const int j = j0 + Copy::row(it);
                pages[it] = (Copy::active(it) && j < len) ? table[j / page_size] : 0;
            }
        }
    }

    // v14 (2), contiguous K/V (prefill): this thread's 16-byte chunks of a tile are rows Copy::row(0) + it kRowStep
    // of one chunk column, so they sit at it kRowStep D bytes from its first one in global memory, and (the swizzle
    // repeats every 8 rows) at it kRowStep kRowBytes in shared memory. src_off and dst_off (contig_offsets, once per
    // thread) and one pointer add per tile give every cp.async. A tile that runs past the last key takes copy().
    static_assert(Copy::kRowStep % 8 == 0, "the swizzle must repeat between a thread's rows");
    __device__ static void contig_offsets(int& src_off, int& dst_off) {
        src_off = Copy::row(0) * C::D + Copy::chunk() * 16;
        dst_off = swz<C::kRowBytes>(Copy::row(0), Copy::chunk());
    }
    __device__ void copy_contig(const fp8* base, unsigned char* dst, int j0, int src_off, int dst_off) const {
        static_assert(!C::kPaged, "contiguous K and V only");
        if (j0 + C::kBlockN <= len) {
            const fp8* from = base + static_cast<int64_t>(j0) * C::D + src_off;
            unsigned char* to = dst + dst_off;
#pragma unroll
            for (int it = 0; it < Copy::kIters; ++it) {
                if (!Copy::active(it)) break;
                cp_async_16(to + it * Copy::kRowStep * C::kRowBytes, from + it * Copy::kRowStep * C::D, true);
            }
        } else {
            const int no_pages[Copy::kIters] = {};
            copy(base, dst, j0, no_pages);
        }
    }

    // One K or V tile (keys j0 .. j0 + kBlockN - 1) -> shared memory, swizzled. Keys >= len become zeros.
    __device__ void copy(const fp8* base, unsigned char* dst, int j0, const int (&pages)[Copy::kIters]) const {
        constexpr int kValuesPerChunk = 16;
#pragma unroll
        for (int it = 0; it < Copy::kIters; ++it) {
            if (!Copy::active(it)) break;
            const int row = Copy::row(it);
            const int j = j0 + row;
            const bool valid = j < len;
            int64_t offset = 0;
            if (valid) {
                if constexpr (C::kPaged) {
                    const int page_index = j / page_size;
                    offset = (static_cast<int64_t>(pages[it]) * page_size + (j - page_index * page_size)) * token_stride;
                } else {
                    offset = static_cast<int64_t>(j) * token_stride;
                }
            }
            cp_async_16(dst + swz<C::kRowBytes>(row, Copy::chunk()),
                        base + offset + Copy::chunk() * kValuesPerChunk, valid);
        }
    }
};

// ================================================================================================ the kernel

// O += P V for 16 keys, fp8 V. ldmatrix.trans moves 16-bit values, so it is given pairs of fp8 values: thread
// (g, c) receives, for keys 2c, 2c+1 and the byte pair 2g, 2g+1 of a 16-column chunk,
//   [V(2c, 2g), V(2c, 2g+1), V(2c+1, 2g), V(2c+1, 2g+1)].
// One byte permutation regroups them by column: (V(2c, 2g), V(2c+1, 2g)) is the B register of an 8-column tile of
// the even columns 0, 2, ..., 14, and (V(2c, 2g+1), V(2c+1, 2g+1)) of the odd columns; one instruction each widens
// them to fp16. So acc[4j + 0..3] are the even and odd columns of 32j..32j+15, then of 32j+16..32j+31, and thread
// c holds columns 4c..4c+3 of each 16-column half (stored with one 8-byte write).
//
// One call does one 32-column block j of a whole key tile: the kPKSteps k-steps of 16 keys. Every widened V
// fragment feeds the kMTiles m tiles of the warp (change 2). With kPvAcc16 (change 1) the 4 accumulator tiles of
// block j sum the tile in fp16, starting from 0, then O = alpha O + partial in fp32 (alpha: this tile's rescale,
// so the softmax doesn't multiply O separately). Without it, P V accumulates straight into O in fp32 (O was
// already multiplied by alpha). j must be a compile-time constant after unrolling (it indexes registers).
template <class C>
__device__ __forceinline__ void pv_block(float (&acc)[C::kMTiles][C::kOTiles][4],
                                         const uint32_t (&p_frag)[C::kMTiles][C::kPKSteps][4],
                                         const float (&alpha)[C::kMTiles][2], const unsigned char* v_s, int a_row,
                                         int a_chunk, int j) {
    {
        uint32_t part[C::kMTiles][4][2];  // fp16 partial sums of accumulator tiles 4j..4j+3 (kPvAcc16 only)
        if constexpr (C::kPvAcc16) {
#pragma unroll
            for (int mt = 0; mt < C::kMTiles; ++mt) {
#pragma unroll
                for (int q = 0; q < 4; ++q) part[mt][q][0] = part[mt][q][1] = 0u;
            }
        }
#pragma unroll
        for (int kk = 0; kk < C::kPKSteps; ++kk) {
            uint32_t r[4];
            ldmatrix_x4_trans(r, v_s + swz<C::kRowBytes>(kk * 16 + a_row, 2 * j + a_chunk));
#pragma unroll
            for (int half = 0; half < 2; ++half) {
                const uint32_t keys_lo = __byte_perm(r[2 * half], 0, 0x3120);      // keys 2c, 2c+1
                const uint32_t keys_hi = __byte_perm(r[2 * half + 1], 0, 0x3120);  // keys 2c+8, 2c+9
                const uint32_t even0 = e4m3x2_to_half2(keys_lo & 0xffffu), even1 = e4m3x2_to_half2(keys_hi & 0xffffu);
                const uint32_t odd0 = e4m3x2_to_half2(keys_lo >> 16), odd1 = e4m3x2_to_half2(keys_hi >> 16);
#pragma unroll
                for (int mt = 0; mt < C::kMTiles; ++mt) {
                    if constexpr (C::kPvAcc16) {
                        mma_f16_acc16(part[mt][2 * half], p_frag[mt][kk], even0, even1);
                        mma_f16_acc16(part[mt][2 * half + 1], p_frag[mt][kk], odd0, odd1);
                    } else {
                        mma_f16(acc[mt][4 * j + 2 * half], p_frag[mt][kk], even0, even1);
                        mma_f16(acc[mt][4 * j + 2 * half + 1], p_frag[mt][kk], odd0, odd1);
                    }
                }
            }
        }
        if constexpr (C::kPvAcc16) {
#pragma unroll
            for (int mt = 0; mt < C::kMTiles; ++mt) {
#pragma unroll
                for (int q = 0; q < 4; ++q) {
                    float* o = acc[mt][4 * j + q];
                    const float2 top = half2_to_float2(part[mt][q][0]);     // row g
                    const float2 bottom = half2_to_float2(part[mt][q][1]);  // row g + 8
                    o[0] = fmaf(o[0], alpha[mt][0], top.x);
                    o[1] = fmaf(o[1], alpha[mt][0], top.y);
                    o[2] = fmaf(o[2], alpha[mt][1], bottom.x);
                    o[3] = fmaf(o[3], alpha[mt][1], bottom.y);
                }
            }
        }
    }
}

// O += P V for a whole key tile: the D / 32 column blocks.
template <class C>
__device__ __forceinline__ void pv_tile(float (&acc)[C::kMTiles][C::kOTiles][4],
                                        const uint32_t (&p_frag)[C::kMTiles][C::kPKSteps][4],
                                        const float (&alpha)[C::kMTiles][2], const unsigned char* v_s, int a_row,
                                        int a_chunk) {
#pragma unroll
    for (int j = 0; j < C::D / 32; ++j) pv_block<C>(acc, p_frag, alpha, v_s, a_row, a_chunk, j);
}

// v13 (1): the same as pv_block, from the fp16 V tile vh (rows of 2 D bytes, swizzled). Each 16-column group of vh
// holds the 8 even columns, then the 8 odd ones (widen_v in the kernel), so one ldmatrix.trans of 16 keys x 16
// columns gives the B fragments of the even accumulator tile (r[0], r[1]) and of the odd one (r[2], r[3]): the same
// accumulator layout as pv_block, without the byte permutations and conversions.
// v13 (B): in two parts, so that the kernel can place the folds: pv_mma_block_h, the mma of column block j into fp16
// partial sums (part, zeroed here), and pv_fold_block, the fold of accumulator tiles q0 .. q1 - 1 of block j into O.
// v14 (1): the block's first two V fragments (keys 0..15, even and odd columns of both 16-column halves) come from
// load_v_first, so that the caller can load them early.
template <class C>
__device__ __forceinline__ void load_v_first(uint32_t (&vf)[2][4], const unsigned char* vh, int a_row, int a_chunk,
                                             int j) {
#pragma unroll
    for (int half = 0; half < 2; ++half) {
        ldmatrix_x4_trans(vf[half], vh + swz<2 * C::kRowBytes>(a_row, 4 * j + 2 * half + a_chunk));
    }
}
template <class C>
__device__ __forceinline__ void pv_mma_block_h(uint32_t (&part)[C::kMTiles][4][2],
                                               const uint32_t (&p_frag)[C::kMTiles][C::kPKSteps][4],
                                               const unsigned char* vh, int a_row, int a_chunk, int j,
                                               const uint32_t (&vf)[2][4]) {
    static_assert(C::kPvAcc16, "the fp16 V tile is used with fp16 P V accumulation only");
#pragma unroll
    for (int mt = 0; mt < C::kMTiles; ++mt) {
#pragma unroll
        for (int q = 0; q < 4; ++q) part[mt][q][0] = part[mt][q][1] = 0u;
    }
#pragma unroll
    for (int kk = 0; kk < C::kPKSteps; ++kk) {
#pragma unroll
        for (int half = 0; half < 2; ++half) {
            uint32_t r[4];  // keys 16 kk .. 16 kk + 15; 16-byte chunk 4j + 2 half: even columns, + 1: odd columns
            if (kk == 0) {
#pragma unroll
                for (int e = 0; e < 4; ++e) r[e] = vf[half][e];
            } else {
                ldmatrix_x4_trans(r, vh + swz<2 * C::kRowBytes>(kk * 16 + a_row, 4 * j + 2 * half + a_chunk));
            }
#pragma unroll
            for (int mt = 0; mt < C::kMTiles; ++mt) {
                mma_f16_acc16(part[mt][2 * half], p_frag[mt][kk], r[0], r[1]);
                mma_f16_acc16(part[mt][2 * half + 1], p_frag[mt][kk], r[2], r[3]);
            }
        }
    }
}
template <class C>
__device__ __forceinline__ void pv_fold_block(float (&acc)[C::kMTiles][C::kOTiles][4],
                                              const uint32_t (&part)[C::kMTiles][4][2],
                                              const float (&alpha)[C::kMTiles][2], int j, int q0, int q1) {
#pragma unroll
    for (int mt = 0; mt < C::kMTiles; ++mt) {
#pragma unroll
        for (int q = q0; q < q1; ++q) {
            float* o = acc[mt][4 * j + q];
            const float2 top = half2_to_float2(part[mt][q][0]);     // row g
            const float2 bottom = half2_to_float2(part[mt][q][1]);  // row g + 8
            o[0] = fmaf(o[0], alpha[mt][0], top.x);
            o[1] = fmaf(o[1], alpha[mt][0], top.y);
            o[2] = fmaf(o[2], alpha[mt][1], bottom.x);
            o[3] = fmaf(o[3], alpha[mt][1], bottom.y);
        }
    }
}
template <class C>
__device__ __forceinline__ void pv_block_h(float (&acc)[C::kMTiles][C::kOTiles][4],
                                           const uint32_t (&p_frag)[C::kMTiles][C::kPKSteps][4],
                                           const float (&alpha)[C::kMTiles][2], const unsigned char* vh, int a_row,
                                           int a_chunk, int j) {
    uint32_t part[C::kMTiles][4][2];  // fp16 partial sums of accumulator tiles 4j..4j+3
    uint32_t vf[2][4];
    load_v_first<C>(vf, vh, a_row, a_chunk, j);
    pv_mma_block_h<C>(part, p_frag, vh, a_row, a_chunk, j, vf);
    pv_fold_block<C>(acc, part, alpha, j, 0, 4);
}
// v15: P V of one 32-column block j with fp8 P (p8, A fragments of m16n8k32 from pack_p8) and the fp8 V tile v, into
// fp16 partial sums (part, zeroed here; the same accumulator tiles as pv_block). load_v8: one ldmatrix.trans of keys
// 32 ks .. 32 ks + 31 (lane L addresses key 32 ks + L) of 16-byte chunk ch. vf: chunks 2j and 2j + 1 of k-step 0,
// loaded by the caller. Byte permutations: see the top of the file.
template <class C>
__device__ __forceinline__ void load_v8(uint32_t (&r)[4], const unsigned char* v, int lane, int ks, int ch) {
    ldmatrix_x4_trans(r, v + swz<C::kRowBytes>(32 * ks + lane, ch));
}
template <class C>
__device__ __forceinline__ void pv8_mma_block(uint32_t (&part)[C::kMTiles][4][2],
                                              const uint32_t (&p8)[C::kMTiles][C::kPKSteps][4],
                                              const unsigned char* v, int lane, int j, const uint32_t (&vf)[2][4]) {
#pragma unroll
    for (int mt = 0; mt < C::kMTiles; ++mt) {
#pragma unroll
        for (int q = 0; q < 4; ++q) part[mt][q][0] = part[mt][q][1] = 0u;
    }
#pragma unroll
    for (int ks = 0; ks < C::kBlockN / 32; ++ks) {
#pragma unroll
        for (int half = 0; half < 2; ++half) {
            uint32_t r[4];
            if (ks == 0) {
#pragma unroll
                for (int e = 0; e < 4; ++e) r[e] = vf[half][e];
            } else {
                load_v8<C>(r, v, lane, ks, 2 * j + half);
            }
            const uint32_t even_lo = __byte_perm(r[0], r[1], 0x6420);  // column 2g, keys 2c, 2c+1, 8+2c, 9+2c
            const uint32_t even_hi = __byte_perm(r[2], r[3], 0x6420);  // the same keys + 16
            const uint32_t odd_lo = __byte_perm(r[0], r[1], 0x7531);   // column 2g + 1
            const uint32_t odd_hi = __byte_perm(r[2], r[3], 0x7531);
#pragma unroll
            for (int mt = 0; mt < C::kMTiles; ++mt) {
                mma_e4m3_acc16(part[mt][2 * half], p8[mt][ks], even_lo, even_hi);
                mma_e4m3_acc16(part[mt][2 * half + 1], p8[mt][ks], odd_lo, odd_hi);
            }
        }
    }
}
template <class C>
__device__ __forceinline__ void load_v8_first(uint32_t (&vf)[2][4], const unsigned char* v, int lane, int j) {
    load_v8<C>(vf[0], v, lane, 0, 2 * j);
    load_v8<C>(vf[1], v, lane, 0, 2 * j + 1);
}
template <class C>
__device__ __forceinline__ void pv8_tile(float (&acc)[C::kMTiles][C::kOTiles][4],
                                         const uint32_t (&p8)[C::kMTiles][C::kPKSteps][4],
                                         const float (&alpha)[C::kMTiles][2], const unsigned char* v, int lane) {
#pragma unroll
    for (int j = 0; j < C::D / 32; ++j) {
        uint32_t part[C::kMTiles][4][2];
        uint32_t vf[2][4];
        load_v8_first<C>(vf, v, lane, j);
        pv8_mma_block<C>(part, p8, v, lane, j, vf);
        pv_fold_block<C>(acc, part, alpha, j, 0, 4);
    }
}

template <class C>
__device__ __forceinline__ void pv_tile_h(float (&acc)[C::kMTiles][C::kOTiles][4],
                                          const uint32_t (&p_frag)[C::kMTiles][C::kPKSteps][4],
                                          const float (&alpha)[C::kMTiles][2], const unsigned char* vh, int a_row,
                                          int a_chunk) {
#pragma unroll
    for (int j = 0; j < C::D / 32; ++j) pv_block_h<C>(acc, p_frag, alpha, vh, a_row, a_chunk, j);
}

template <class C>
__global__ void __launch_bounds__(C::kBlockThreads, C::kMinBlocks) myfa_v16_kernel(const Params p) {
    using KVCopy = TileCopy<C, C::kBlockN, C::kRowBytes>;
    using QCopy = TileCopy<C, C::kBlockM, C::kRowBytes>;
    constexpr int D = C::D;
    constexpr int kBlockM = C::kBlockM;
    constexpr int kBlockN = C::kBlockN;

    // v12: warp group `group` (kWarps warps, threads tid = 0 .. kThreads - 1) works like a whole v11 block: its own
    // query tile and its own shared memory. kGroups = 1: the block.
    extern __shared__ __align__(128) unsigned char smem_block[];
    const int group = C::kGroups > 1 ? static_cast<int>(threadIdx.x) / C::kThreads : 0;
    const int tid = C::kGroups > 1 ? static_cast<int>(threadIdx.x) % C::kThreads : static_cast<int>(threadIdx.x);
    unsigned char* const smem = smem_block + group * C::kGroupSmem;
    unsigned char* const k_s = smem + C::kK;
    unsigned char* const v_s = smem + C::kV;
    unsigned char* const q_s = smem + C::kQ;  // Q in registers: the same bytes as V (Q is read before V lands)
    unsigned char* const vh_s = smem + C::kVh;  // v13 (1): fp16 V tile (fixed-shift loop)
    int* last_flag = reinterpret_cast<int*>(smem + C::kFlag);

    const int warp = tid / 32;  // inside the group
    const int lane = tid % 32;
    const int g = lane / 4;
    const int c = lane % 4;

    // v12: the barrier of this warp group only; kGroups = 1: __syncthreads.
    auto group_sync = [&]() {
        if constexpr (C::kGroups > 1) {
            named_bar_sync(kGroupBar + group, C::kThreads);
        } else {
            __syncthreads();
        }
    };
    // v12 ping-pong (top of the file). The token goes group 0 -> 1 -> 0 -> ...: a tensor phase starts with pp_begin
    // (wait on barrier kTokenBar + group: this group's 128 threads plus the other group's 128 arrivals) and ends with
    // pp_end (arrive on the other group's barrier), as FlashAttention-3's warp_scheduler_barrier_sync / _arrive. A
    // group sets pp_done[group] in its last tensor phase. pp_done is read only while holding the token, when the other
    // group can't write it (its next tensor phase needs all of this group's arrivals), so all 128 threads read the same
    // value. With kGroups = 1 these do nothing.
    volatile int* const pp_done = reinterpret_cast<volatile int*>(smem_block + C::kPingPong);
    bool pp_other_done = false;  // read in this group's last tensor phase
    auto pp_begin = [&]() {
        if constexpr (C::kGroups > 1) named_bar_sync(kTokenBar + group, 2 * C::kThreads);
    };
    auto pp_end = [&](bool last) {
        if constexpr (C::kGroups > 1) {
            if (last) {
                if (tid == 0) {
                    pp_done[group] = 1;
                    __threadfence_block();  // before the arrival below (bar.arrive also orders it; belt and braces)
                }
                pp_other_done = pp_done[1 - group] != 0;
            }
            named_bar_arrive(kTokenBar + 1 - group, 2 * C::kThreads);
        }
    };
    // After the last pp_end: while the other group still has tensor phases, take the token and hand it straight back.
    // When the other group's last phase hands it over (pp_done set), it waits for no more tokens: stop. If the other
    // group was already done at this group's last phase, it was waiting for that last pp_end: nothing to do.
    // Every arrival on a token barrier is matched by one wait.
    auto pp_drain = [&]() {
        if constexpr (C::kGroups > 1) {
            if (pp_other_done) return;
            while (true) {
                named_bar_sync(kTokenBar + group, 2 * C::kThreads);
                if (pp_done[1 - group] != 0) break;
                named_bar_arrive(kTokenBar + 1 - group, 2 * C::kThreads);
            }
        }
    };
    if constexpr (C::kGroups > 1) {
        // Each group clears its own flag before its first arrival, so the other group reads it cleared.
        if (tid == 0) {
            pp_done[group] = 0;
            __threadfence_block();
        }
        if (group == 1) named_bar_arrive(kTokenBar + 0, 2 * C::kThreads);  // group 0 holds the token first
    }

    // ---- v13 (2): work items (see below). heads_total: (sequence, KV head) pairs.
    const int q_tiles = (p.nq * p.group + kBlockM - 1) / kBlockM;
    const int heads_total = p.batch * p.kv_heads;
    int* const claim = reinterpret_cast<int*>(smem + C::kClaim);
    for (int item = 0;; ++item) {
        // ---- which rows and keys this group owns
        // v6: with the causal mask, query tile i sees about i + 1 key tiles. Launching the longest tiles first leaves
        // the short ones to fill the SMs at the end.
        // v13 (2): work item w is query tile (launch order) w / (B Hkv) of (sequence, KV head) w % (B Hkv).
        // Persistent launch: the group claims items from p.work[0] until none is left (tid 0 claims, the group reads
        // it after a barrier; the next claim comes after the prologue's barrier, so every thread has read this one).
        // Otherwise (decode, split-KV) one item per group, as in v12: block x holds query tiles kGroups x .. kGroups x
        // + kGroups - 1, and with an odd number of query tiles the last block's second group has none (tile_active =
        // false): it only passes the token on (its rows start past the end and it has no key tile).
        int launch_tile, bh, split;  // query tile in launch order, b * Hkv + kv head, split
        if (p.persistent) {
            if (tid == 0) *claim = atomicAdd(p.work, 1);
            group_sync();
            const int w = *reinterpret_cast<volatile int*>(claim);
            if (w >= q_tiles * heads_total) break;
            launch_tile = w / heads_total;
            bh = w % heads_total;
            split = 0;
        } else {
            if (item > 0) break;
            launch_tile = static_cast<int>(blockIdx.x) * C::kGroups + group;
            bh = static_cast<int>(blockIdx.y);
            split = static_cast<int>(blockIdx.z);
        }
        const bool tile_active = launch_tile < q_tiles;
        const int q_tile = !tile_active ? q_tiles : (p.causal ? q_tiles - 1 - launch_tile : launch_tile);
        const int b = bh / p.kv_heads;
        const int kv_head = bh % p.kv_heads;
        const int rows_total = p.nq * p.group;  // v8: row = token * G + head in group
        const int row0 = q_tile * kBlockM;
        const int len = C::kPaged ? p.seq_lens[b] : p.nk;
        const int shift = len - p.nq;  // query token i is key i + shift (its new tokens are the last nq)
        const int min_token = row0 / p.group;
        const int max_token = (min(row0 + kBlockM, rows_total) - 1) / p.group;
        // v6: keys past the block's last visible key are never loaded.
        const int kv_needed = p.causal ? max(0, min(len, max_token + shift + 1)) : len;
        const int per_split = ((len + p.num_splits - 1) / p.num_splits + kBlockN - 1) / kBlockN * kBlockN;
        const int kv_begin = split * per_split;
        const int kv_end = min(kv_needed, kv_begin + per_split);
        const int n_tiles = tile_active && kv_end > kv_begin ? (kv_end - kv_begin + kBlockN - 1) / kBlockN : 0;
        const bool warp_has_rows = row0 + warp * C::kWarpRows < rows_total;

        KVSource<C> src;
        if constexpr (C::kPaged) {
            src.k = static_cast<const fp8*>(p.k) + static_cast<int64_t>(kv_head) * D;
            src.v = static_cast<const fp8*>(p.v) + static_cast<int64_t>(kv_head) * D;
            src.table = p.block_table + static_cast<int64_t>(b) * p.max_pages;
            src.token_stride = static_cast<int64_t>(p.kv_heads) * D;
        } else {
            const int64_t head_offset = (static_cast<int64_t>(b) * p.kv_heads + kv_head) * p.nk * D;
            src.k = static_cast<const fp8*>(p.k) + head_offset;
            src.v = static_cast<const fp8*>(p.v) + head_offset;
            src.table = nullptr;
            src.token_stride = D;
        }
        src.page_size = p.page_size;
        src.len = len;

        // ldmatrix lane addressing (v3_mma.cu): A-style for Q and V, B-style for K.
        const int a_row = (lane & 7) + ((lane >> 3) & 1) * 8;
        const int a_chunk = lane >> 4;
        const int b_row = (lane & 7) + (lane >> 4) * 8;
        const int b_chunk = (lane >> 3) & 1;

        // ---- prologue: the Q tile and K_0 together, then Q into registers
        int pages[KVCopy::kIters] = {};
        int next_pages[KVCopy::kIters] = {};
        src.fetch_pages(pages, kv_begin);
        {
            const fp8* q = static_cast<const fp8*>(p.q);
            constexpr int kValuesPerChunk = 16;
#pragma unroll
            for (int it = 0; it < QCopy::kIters; ++it) {
                if (!QCopy::active(it)) break;
                const int row = QCopy::row(it);
                const int r = row0 + row;
                const bool valid = r < rows_total;
                int64_t offset = 0;
                if (valid) {
                    const int token = r / p.group;
                    const int head = kv_head * p.group + r % p.group;
                    offset = ((static_cast<int64_t>(b) * p.q_heads + head) * p.nq + token) * D;
                }
                cp_async_16(q_s + swz<C::kRowBytes>(row, QCopy::chunk()), q + offset + QCopy::chunk() * kValuesPerChunk,
                            valid);
            }
        }
        if (n_tiles > 0) src.copy(src.k, k_s, kv_begin, pages);
        cp_async_commit();
        cp_async_wait_all();
        group_sync();

        // v10 (b): |q| of this thread's rows (g and g + 8 of each m tile), from the Q tile in shared memory, before V
        // may overwrite it. Each lane of a quad sums a quarter of the row's 16-byte chunks; the quad adds them. Rows
        // past the end were zero-filled: |q| = 0. The square root is rounded up. Only when skipping (p.skip is
        // uniform).
        float q_norm[C::kMTiles][2];
        if constexpr (C::kLoop == kLoopFixedShift) {
            if (p.skip) {
                constexpr int kChunks = C::kRowBytes / 16;  // 8 (d=128) or 4 (d=64)
#pragma unroll
                for (int mt = 0; mt < C::kMTiles; ++mt) {
#pragma unroll
                    for (int r = 0; r < 2; ++r) {
                        const int row = warp * C::kWarpRows + mt * 16 + g + 8 * r;
                        float sum_sq = 0.0f;
#pragma unroll
                        for (int ch = c; ch < kChunks; ch += 4) {
                            sum_sq += e4m3x16_sum_sq(*reinterpret_cast<const uint4*>(q_s + swz<C::kRowBytes>(row, ch)));
                        }
                        q_norm[mt][r] = __fsqrt_ru(quad_sum(sum_sq));
                    }
                }
            }
        }

        // Q fragments of m tile mt, k-step ks (rows warp * kWarpRows + 16 mt ...): loaded once into registers here, or
        // read from shared memory at every k-step of S (kQInRegs = false, Q keeps its own shared memory).
        uint32_t q_regs[C::kMTiles][C::kQKSteps][4];
        auto load_q = [&](uint32_t (&f)[4], int mt, int ks) {
            ldmatrix_x4(f, q_s + swz<C::kRowBytes>(warp * C::kWarpRows + mt * 16 + a_row, 2 * ks + a_chunk));
        };
        if constexpr (C::kQInRegs) {
#pragma unroll
            for (int mt = 0; mt < C::kMTiles; ++mt) {
#pragma unroll
                for (int ks = 0; ks < C::kQKSteps; ++ks) load_q(q_regs[mt][ks], mt, ks);
            }
            group_sync();  // every warp has its Q fragments: V may overwrite Q
        }

        float row_max[C::kMTiles][2];  // raw scores (v7: scale applied inside ex2)
        float row_sum[C::kMTiles][2];  // this thread's columns; the quad adds them up at the end
        float acc[C::kMTiles][C::kOTiles][4];
#pragma unroll
        for (int mt = 0; mt < C::kMTiles; ++mt) {
            row_max[mt][0] = row_max[mt][1] = -INFINITY;
            row_sum[mt][0] = row_sum[mt][1] = 0.0f;
#pragma unroll
            for (int ot = 0; ot < C::kOTiles; ++ot) {
#pragma unroll
                for (int e = 0; e < 4; ++e) acc[mt][ot][e] = 0.0f;
            }
        }

        // ---- the math of one key tile: S = Q K^T, then the online softmax and O += P V
        // One mma k-step of S = Q K^T: 32 d values (32 bytes) for every key of the tile. Each K fragment read from
        // shared memory feeds the kMTiles m tiles of the warp (change 2).
        constexpr int kSSteps = C::kQKSteps;
        using STile = float[C::kMTiles][C::kSTiles][4];
        auto s_step = [&](STile& s, const unsigned char* k_tile, int kc) {
            uint32_t q_mem[C::kMTiles][4];  // kQInRegs = false: this k-step's Q fragments, read now
            if constexpr (!C::kQInRegs) {
#pragma unroll
                for (int mt = 0; mt < C::kMTiles; ++mt) load_q(q_mem[mt], mt, kc);
            }
#pragma unroll
            for (int nt = 0; nt < C::kSTiles; nt += 2) {
                uint32_t r[4];
                ldmatrix_x4(r, k_tile + swz<C::kRowBytes>(nt * 8 + b_row, 2 * kc + b_chunk));
#pragma unroll
                for (int mt = 0; mt < C::kMTiles; ++mt) {
                    if constexpr (C::kQInRegs) {
                        mma_e4m3(s[mt][nt], q_regs[mt][kc], r[0], r[1]);
                        mma_e4m3(s[mt][nt + 1], q_regs[mt][kc], r[2], r[3]);
                    } else {
                        mma_e4m3(s[mt][nt], q_mem[mt], r[0], r[1]);
                        mma_e4m3(s[mt][nt + 1], q_mem[mt], r[2], r[3]);
                    }
                }
            }
        };
        auto zero_s = [&](STile& s) {
#pragma unroll
            for (int mt = 0; mt < C::kMTiles; ++mt) {
#pragma unroll
                for (int nt = 0; nt < C::kSTiles; ++nt) {
#pragma unroll
                    for (int e = 0; e < 4; ++e) s[mt][nt][e] = 0.0f;
                }
            }
        };
        auto compute_s = [&](STile& s, const unsigned char* k_tile) {
            zero_s(s);
            if (!warp_has_rows) return;
#pragma unroll
            for (int kc = 0; kc < kSSteps; ++kc) s_step(s, k_tile, kc);
        };
        // v10 (f): S = Q K^T with fp16 accumulation (QMMA.16832.F16) into fp16 pairs, [0] row g, [1] row g + 8, then
        // widened to fp32 (exact) in the layout of compute_s. v12: qk16 (the mma, tensor phase) and widen_s16 (softmax
        // phase) are separate. v13 (B): after_kstep(kc) runs after the mma of k-step kc (compile-time after unrolling),
        // so the caller can put independent work between the k-steps. v14 (1): the K fragments of k-step 0 come from
        // the caller (load_k_step), so that they can be loaded before the phase needs them.
        using S16 = uint32_t[C::kMTiles][C::kSTiles][2];
        using KStep = uint32_t[C::kSTiles / 2][4];  // the K fragments of one k-step: 16 keys each
        auto load_k_step = [&](KStep& kf, const unsigned char* k_tile, int kc) {
#pragma unroll
            for (int i = 0; i < C::kSTiles / 2; ++i) {
                ldmatrix_x4(kf[i], k_tile + swz<C::kRowBytes>(i * 16 + b_row, 2 * kc + b_chunk));
            }
        };
        auto qk16 = [&](S16& s16, const unsigned char* k_tile, auto&& after_kstep, const KStep& k_first) {
#pragma unroll
            for (int mt = 0; mt < C::kMTiles; ++mt) {
#pragma unroll
                for (int nt = 0; nt < C::kSTiles; ++nt) s16[mt][nt][0] = s16[mt][nt][1] = 0u;
            }
            if (!warp_has_rows) return;
            // v16 (2): k-step kc's K fragments in kb[kc % 2]; k-step kc + 1's are loaded before kc's mma.
            KStep kb[2];
#pragma unroll
            for (int i = 0; i < C::kSTiles / 2; ++i) {
#pragma unroll
                for (int e = 0; e < 4; ++e) kb[0][i][e] = k_first[i][e];
            }
#pragma unroll
            for (int kc = 0; kc < kSSteps; ++kc) {
                if (kc + 1 < kSSteps) load_k_step(kb[(kc + 1) & 1], k_tile, kc + 1);
                uint32_t q_mem[C::kMTiles][4];  // kQInRegs = false: this k-step's Q fragments, read now
                if constexpr (!C::kQInRegs) {
#pragma unroll
                    for (int mt = 0; mt < C::kMTiles; ++mt) load_q(q_mem[mt], mt, kc);
                }
#pragma unroll
                for (int nt = 0; nt < C::kSTiles; nt += 2) {
                    const uint32_t (&r)[4] = kb[kc & 1][nt / 2];
#pragma unroll
                    for (int mt = 0; mt < C::kMTiles; ++mt) {
                        if constexpr (C::kQInRegs) {
                            mma_e4m3_acc16(s16[mt][nt], q_regs[mt][kc], r[0], r[1]);
                            mma_e4m3_acc16(s16[mt][nt + 1], q_regs[mt][kc], r[2], r[3]);
                        } else {
                            mma_e4m3_acc16(s16[mt][nt], q_mem[mt], r[0], r[1]);
                            mma_e4m3_acc16(s16[mt][nt + 1], q_mem[mt], r[2], r[3]);
                        }
                    }
                }
                after_kstep(kc);
            }
        };
        auto widen_s16 =[&](STile& s, const S16& s16) {
#pragma unroll
            for (int mt = 0; mt < C::kMTiles; ++mt) {
#pragma unroll
                for (int nt = 0; nt < C::kSTiles; ++nt) {
                    const float2 top = half2_to_float2(s16[mt][nt][0]);     // row g
                    const float2 bottom = half2_to_float2(s16[mt][nt][1]);  // row g + 8
                    s[mt][nt][0] = top.x;
                    s[mt][nt][1] = top.y;
                    s[mt][nt][2] = bottom.x;
                    s[mt][nt][3] = bottom.y;
                }
            }
        };

        // v6: only tiles that contain a masked entry compute the mask.
        auto mask_s = [&](STile& s, int kv0) {
            const bool needs_mask = kv0 + kBlockN > len || (p.causal && kv0 + kBlockN - 1 > min_token + shift);
            if (!needs_mask) return;
#pragma unroll
            for (int mt = 0; mt < C::kMTiles; ++mt) {
#pragma unroll
                for (int r = 0; r < 2; ++r) {
                    // last visible key (causal)
                    const int limit = (row0 + warp * C::kWarpRows + mt * 16 + g + 8 * r) / p.group + shift;
#pragma unroll
                    for (int nt = 0; nt < C::kSTiles; ++nt) {
#pragma unroll
                        for (int e = 0; e < 2; ++e) {
                            const int j = kv0 + nt * 8 + 2 * c + e;
                            if (j >= len || (p.causal && j > limit)) s[mt][nt][2 * r + e] = -INFINITY;
                        }
                    }
                }
            }
        };

        // The online softmax of one tile, in 8 slices (sl is a compile-time constant after unrolling), so that the
        // overlap loop can put mma instructions of the next tile between them:
        //   0: row max, new m, alpha    1-4: p = 2^(x c - m c) and its sum, a quarter of the columns each
        //   5: l = alpha l + sum         6-7: O *= alpha, half of the accumulators each (not with kPvAcc16: P V
        //                                     applies alpha when it adds the tile's partial sum, change 1)
        float m_scaled[C::kMTiles][2], alpha[C::kMTiles][2], tile_sum[C::kMTiles][2];
        auto softmax_slice = [&](STile& s, int sl) {
            constexpr int kNtPerSlice = C::kSTiles / 4;
            constexpr int kOtPerSlice = C::kOTiles / 2;
            if (sl == 0) {
#pragma unroll
                for (int mt = 0; mt < C::kMTiles; ++mt) {
#pragma unroll
                    for (int r = 0; r < 2; ++r) {
                        float tile_max = -INFINITY;
#pragma unroll
                        for (int nt = 0; nt < C::kSTiles; ++nt) {
                            tile_max = fmaxf(tile_max, fmaxf(s[mt][nt][2 * r], s[mt][nt][2 * r + 1]));
                        }
                        tile_max = quad_max(tile_max);
                        const float m_new = fmaxf(row_max[mt][r], tile_max);
                        // With splits, a row may have seen no visible key yet (m_new = -inf): use 0 as the offset so
                        // nothing computes -inf - (-inf). Its p values are all 0 anyway.
                        m_scaled[mt][r] = (m_new == -INFINITY ? 0.0f : m_new) * p.scale_log2;
                        // v7: exp(scale * (x - m)) = 2^(x * scale*log2(e) - m * scale*log2(e)): one FFMA + one EX2.
                        alpha[mt][r] = ex2(row_max[mt][r] * p.scale_log2 - m_scaled[mt][r]);  // row_max = -inf: 0
                        row_max[mt][r] = m_new;
                        tile_sum[mt][r] = 0.0f;
                    }
                }
            } else if (sl <= 4) {
#pragma unroll
                for (int i = 0; i < kNtPerSlice; ++i) {
                    const int nt = (sl - 1) * kNtPerSlice + i;
#pragma unroll
                    for (int mt = 0; mt < C::kMTiles; ++mt) {
#pragma unroll
                        for (int r = 0; r < 2; ++r) {
#pragma unroll
                            for (int e = 0; e < 2; ++e) {
                                float& x = s[mt][nt][2 * r + e];
                                x = ex2(fmaf(x, p.scale_log2, -m_scaled[mt][r]));  // masked: ex2(-inf) = 0
                                tile_sum[mt][r] += x;
                            }
                        }
                    }
                }
            } else if (sl == 5) {
#pragma unroll
                for (int mt = 0; mt < C::kMTiles; ++mt) {
#pragma unroll
                    for (int r = 0; r < 2; ++r) row_sum[mt][r] = alpha[mt][r] * row_sum[mt][r] + tile_sum[mt][r];
                }
            } else {
                if constexpr (!C::kPvAcc16) {
#pragma unroll
                    for (int mt = 0; mt < C::kMTiles; ++mt) {
#pragma unroll
                        for (int i = 0; i < kOtPerSlice; ++i) {
                            const int ot = (sl - 6) * kOtPerSlice + i;
                            acc[mt][ot][0] *= alpha[mt][0];
                            acc[mt][ot][1] *= alpha[mt][0];
                            acc[mt][ot][2] *= alpha[mt][1];
                            acc[mt][ot][3] *= alpha[mt][1];
                        }
                    }
                }
            }
        };

        // P straight from S's registers (v3): two neighbouring S tiles, rounded to fp16, are one A fragment of the
        // P V mma.
        using PFrag = uint32_t[C::kMTiles][C::kPKSteps][4];
        auto pack_p = [&](STile& s, PFrag& p_frag) {
#pragma unroll
            for (int mt = 0; mt < C::kMTiles; ++mt) {
#pragma unroll
                for (int kk = 0; kk < C::kPKSteps; ++kk) {
                    p_frag[mt][kk][0] = pack_half2(s[mt][2 * kk][0], s[mt][2 * kk][1]);
                    p_frag[mt][kk][1] = pack_half2(s[mt][2 * kk][2], s[mt][2 * kk][3]);
                    p_frag[mt][kk][2] = pack_half2(s[mt][2 * kk + 1][0], s[mt][2 * kk + 1][1]);
                    p_frag[mt][kk][3] = pack_half2(s[mt][2 * kk + 1][2], s[mt][2 * kk + 1][3]);
                }
            }
        };
        // v15: P as fp8 A fragments of m16n8k32, k-step ks = keys 32 ks .. 32 ks + 31 in the logical order of
    // pv8_mma_block: register 0 (row g) = keys 2c, 2c+1 of S tile 4 ks and of S tile 4 ks + 1, register 1 the same for
    // row g + 8, registers 2 and 3 the same for S tiles 4 ks + 2 and 4 ks + 3. Rounded to e4m3, saturating at 448.
    auto pack_p8 = [&](STile& s, PFrag& p8) {
#pragma unroll
        for (int mt = 0; mt < C::kMTiles; ++mt) {
#pragma unroll
            for (int ks = 0; ks < C::kBlockN / 32; ++ks) {
                const int n0 = 4 * ks;
                p8[mt][ks][0] = fp8x4(s[mt][n0][0], s[mt][n0][1], s[mt][n0 + 1][0], s[mt][n0 + 1][1]);
                p8[mt][ks][1] = fp8x4(s[mt][n0][2], s[mt][n0][3], s[mt][n0 + 1][2], s[mt][n0 + 1][3]);
                p8[mt][ks][2] = fp8x4(s[mt][n0 + 2][0], s[mt][n0 + 2][1], s[mt][n0 + 3][0], s[mt][n0 + 3][1]);
                p8[mt][ks][3] = fp8x4(s[mt][n0 + 2][2], s[mt][n0 + 2][3], s[mt][n0 + 3][2], s[mt][n0 + 3][3]);
            }
        }
    };
    // O += P V_t for the tile whose softmax just ran.
        auto pv = [&](STile& s, const unsigned char* v_tile) {
            uint32_t p_frag[C::kMTiles][C::kPKSteps][4];
            pack_p(s, p_frag);
            pv_tile<C>(acc, p_frag, alpha, v_tile, a_row, a_chunk);
        };

        // ---- v10: state of the fixed-shift loop (a), (d), (b); see the top of the file. At function scope so the main
        // loop and the epilogue can use it; the other loop forms leave it unused.
        float cshift[C::kMTiles][2];    // c_i = m0_i + h, base 2: P = 2^(S scale_log2 - c_i); set by the first tile
        bool has_keys[C::kMTiles][2];   // a real row that sees a key of [kv_begin, kv_end)
        float lane_max[C::kMTiles][2];  // (d): largest sum of one tile's P held by this lane
        float q_max = 0.0f;             // (b): largest |q_i| over the block's rows that see a key
        float m0_min = 0.0f;            // (b): smallest m0_i over the same rows
        const float* kn_meta = nullptr;  // (b): kn_meta[t] = largest key norm of the block's tile t
        int skipped_tiles = 0;
        bool fixed_shift_used = false;  // true: the epilogue's log-sum-exp uses cshift instead of the row max
        if constexpr (C::kLoop == kLoopFixedShift) {
            if (p.skip) kn_meta = p.k_norm + static_cast<int64_t>(bh) * p.meta_tiles + kv_begin / kBlockN;
#pragma unroll
            for (int mt = 0; mt < C::kMTiles; ++mt) {
#pragma unroll
                for (int r = 0; r < 2; ++r) {
                    const int row = row0 + warp * C::kWarpRows + mt * 16 + g + 8 * r;
                    int last_key = kv_end - 1;
                    if (p.causal) last_key = min(last_key, row / p.group + shift);
                    has_keys[mt][r] = row < rows_total && last_key >= kv_begin;
                    cshift[mt][r] = 0.0f;
                    lane_max[mt][r] = 0.0f;
                }
            }
            fixed_shift_used = true;
        }
        // (b): the first tile at or after `from` that can't be skipped (n_tiles if none); without p.skip, `from`. Every
        // thread reads the same metadata and block-wide values, so the loop and its barriers stay uniform.
        auto next_tile = [&](int from) -> int {
            if (!p.skip) return from;
            for (int t = from; t < n_tiles; ++t) {
                if (p.scale_log2 * q_max * kn_meta[t] * kNormMargin <=
                    m0_min + kAnchorHeadroom - static_cast<float>(kSkipLog2 + 2)) {
                    ++skipped_tiles;
                    continue;
                }
                return t;
            }
            return n_tiles;
        };

        // ---- main loop over this block's key tiles (change 3: three forms)
        if constexpr (C::kLoop == kLoopSAhead) {
            // S is computed one tile ahead: while the softmax of S_t runs, the tensor cores already work on
            // S_{t+1} = Q K_{t+1}^T (FlashAttention-3's intra-warpgroup overlap, done with mma.sync). K_{t+1} must be
            // resident during tile t, so it is copied during P V_{t-1}, and V_t during S_{t+1} and the softmax of S_t.
            // One K and one V buffer, two barriers per tile.
            float s_cur[C::kMTiles][C::kSTiles][4], s_next[C::kMTiles][C::kSTiles][4];
            if (n_tiles > 1) src.fetch_pages(next_pages, kv_begin + kBlockN);
            if (n_tiles > 0) compute_s(s_cur, k_s);  // K_0 landed in the prologue
            group_sync();                          // every warp is done reading K_0
            if (n_tiles > 1) {
                src.copy(src.k, k_s, kv_begin + kBlockN, next_pages);
                cp_async_commit();
            }
            for (int t = 0; t < n_tiles; ++t) {
                const int kv0 = kv_begin + t * kBlockN;
                cp_async_wait_all();
                group_sync();  // K_{t+1} has landed, and every warp is done reading V_{t-1}
                src.copy(src.v, v_s, kv0, pages);
                cp_async_commit();
#pragma unroll
                for (int it = 0; it < KVCopy::kIters; ++it) pages[it] = next_pages[it];  // tile t+1
                if (t + 2 < n_tiles) src.fetch_pages(next_pages, kv0 + 2 * kBlockN);
                if (warp_has_rows) {
                    mask_s(s_cur, kv0);
                    if (t + 1 < n_tiles) {
                        // The k-steps of S_{t+1} and slices 0-4 of the softmax of S_t (max, exponentials, sums),
                        // interleaved. Slices 5-7 (l, O *= alpha) stay next to P V below: ptxas already slides them
                        // between the P V mma, and moving them here left P V with nothing to overlap (measured).
                        zero_s(s_next);
#pragma unroll
                        for (int kc = 0; kc < kSSteps; ++kc) {
                            s_step(s_next, k_s, kc);
#pragma unroll
                            for (int sl = kc * 5 / kSSteps; sl < (kc + 1) * 5 / kSSteps; ++sl) softmax_slice(s_cur, sl);
                        }
                    } else {
#pragma unroll
                        for (int sl = 0; sl < 5; ++sl) softmax_slice(s_cur, sl);
                    }
                }
                cp_async_wait_all();
                group_sync();  // V_t has landed, and every warp is done reading K_{t+1}
                if (t + 2 < n_tiles) {
                    src.copy(src.k, k_s, kv0 + 2 * kBlockN, next_pages);
                    cp_async_commit();
                }
                if (warp_has_rows) {
#pragma unroll
                    for (int sl = 5; sl < 8; ++sl) softmax_slice(s_cur, sl);
                    pv(s_cur, v_s);
                }
#pragma unroll
                for (int mt = 0; mt < C::kMTiles; ++mt) {
#pragma unroll
                    for (int nt = 0; nt < C::kSTiles; ++nt) {
#pragma unroll
                        for (int e = 0; e < 4; ++e) s_cur[mt][nt][e] = s_next[mt][nt][e];
                    }
                }
            }
        } else if constexpr (C::kLoop == kLoopFixedShift) {
            // v10 + v12 + v13 (top of the file): P = 2^(S scale_log2 - c_i) with the anchors of the first tile (a);
            // every P V adds into O with alpha = 1, so the P V of computed tile i runs one tile late (v11), in the
            // tensor phase of computed tile i + 1. Tensor phases are bracketed by pp_begin / pp_end (the token). K of
            // computed tile i is in K buffer i % 2; V_t lands in v_s during its tile and is widened into vh_s after its
            // softmax (v13 (1)). Two group barriers per computed tile, both outside the tensor phase.
            float ones[C::kMTiles][2];
#pragma unroll
            for (int mt = 0; mt < C::kMTiles; ++mt) ones[mt][0] = ones[mt][1] = 1.0f;
            uint32_t p_prev[C::kMTiles][C::kPKSteps][4];  // P of the previous computed tile, fp16
            int computed = 0;                             // computed tiles so far
            int t = 0;                                    // the first tile always runs: it gives the anchors
            auto k_buf = [&](int i) { return k_s + (i & 1) * C::kTileBytes; };
            // Tensor phase: Q K^T of a K buffer, into s16 (fp16 accumulation, (f)) or straight into s (fp32);
            // after_kstep(kc) after each k-step (v13 (B)), only in warps with rows.
            auto tile_qk = [&](STile& s, S16& s16, const unsigned char* k_tile, auto&& after_kstep,
                               const KStep& k_first) {
                if constexpr (C::kQkAcc16) {
                    qk16(s16, k_tile, after_kstep, k_first);
                } else {
                    compute_s(s, k_tile);
                    if (warp_has_rows) {
#pragma unroll
                        for (int kc = 0; kc < kSSteps; ++kc) after_kstep(kc);
                    }
                }
            };
            auto no_work = [](int) {};
            // v14 (2): this thread's offsets for copy_contig, the same for every K and V tile.
            int copy_src_off, copy_dst_off;
            KVSource<C>::contig_offsets(copy_src_off, copy_dst_off);
            // v13 (B): P V's 32-column blocks; the folds of the last kLateBlocks of them go between Q K^T's k-steps.
            constexpr int kVBlocks = D / 32;
            constexpr int kLateBlocks = kVBlocks < 2 ? kVBlocks : 2;
            constexpr int kLateUnits = 4 * kLateBlocks;  // accumulator tiles q (each over the m tiles) folded late
            // Softmax phase: S in fp32 (the exact widening of (f)), masked.
            auto tile_s = [&](STile& s, const S16& s16, int kv0) {
                if constexpr (C::kQkAcc16) widen_s16(s, s16);
                if (warp_has_rows) mask_s(s, kv0);
            };
            // The exponentials of S tiles nt0 .. nt0 + count - 1 (compile-time after unrolling), and this lane's sums.
            auto exps = [&](STile& s, int nt0, int count, float (&lane_sum)[C::kMTiles][2]) {
#pragma unroll
                for (int mt = 0; mt < C::kMTiles; ++mt) {
#pragma unroll
                    for (int i = 0; i < count; ++i) {
#pragma unroll
                        for (int r = 0; r < 2; ++r) {
#pragma unroll
                            for (int e = 0; e < 2; ++e) {
                                float& x = s[mt][nt0 + i][2 * r + e];
                                x = ex2(fmaf(x, p.scale_log2, -cshift[mt][r]));  // masked: ex2(-inf) = 0
                                lane_sum[mt][r] += x;
                            }
                        }
                    }
                }
            };
            // A tile's lane sums: into l_i, and into L_i for the overflow counter (d).
            auto fold_sums = [&](const float (&lane_sum)[C::kMTiles][2]) {
#pragma unroll
                for (int mt = 0; mt < C::kMTiles; ++mt) {
#pragma unroll
                    for (int r = 0; r < 2; ++r) {
                        row_sum[mt][r] += lane_sum[mt][r];
                        lane_max[mt][r] = fmaxf(lane_max[mt][r], lane_sum[mt][r]);
                    }
                }
            };
            // v13 (1): the fp8 V tile in v_s -> fp16 in vh_s, once per warp group. Each thread widens the 16-byte
            // chunks it copied (16 columns of one key; keys past the end were zero-filled): one byte permutation per 4
            // bytes puts the even bytes in the low half and the odd ones in the high half, one conversion each gives
            // two fp16. The 8 even columns go to fp16 chunk 2 ch, the 8 odd ones to chunk 2 ch + 1 (see pv_block_h).
            // v14 (2): all of the thread's loads first (each load used to wait for the previous chunk's stores: v_s and
            // vh_s are both smem to the compiler). A thread whose chunk has bit 2 set converts and stores the odd
            // columns first (selector 0x2031: bytes 1, 3 | 0, 2), so that each store of the 8 threads of a quarter warp
            // hits 8 different 16-byte bank groups.
            auto widen_v = [&]() {
                uint4 w[KVCopy::kIters];
#pragma unroll
                for (int it = 0; it < KVCopy::kIters; ++it) {
                    if (!KVCopy::active(it)) break;
                    w[it] = *reinterpret_cast<const uint4*>(v_s + swz<C::kRowBytes>(KVCopy::row(it), KVCopy::chunk()));
                }
                const int ch = KVCopy::chunk();
                const int odd_first = (ch >> 2) & 1;
                const uint32_t selector = odd_first ? 0x2031u : 0x3120u;
#pragma unroll
                for (int it = 0; it < KVCopy::kIters; ++it) {
                    if (!KVCopy::active(it)) break;
                    const int row = KVCopy::row(it);
                    const uint32_t words[4] = {w[it].x, w[it].y, w[it].z, w[it].w};
                    uint32_t first[4], second[4];
#pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        const uint32_t x = __byte_perm(words[i], 0, selector);  // the first half to store: low 16 bits
                        first[i] = e4m3x2_to_half2(x & 0xffffu);
                        second[i] = e4m3x2_to_half2(x >> 16);
                    }
                    *reinterpret_cast<uint4*>(vh_s + swz<2 * C::kRowBytes>(row, 2 * ch + odd_first)) =
                        make_uint4(first[0], first[1], first[2], first[3]);
                    *reinterpret_cast<uint4*>(vh_s + swz<2 * C::kRowBytes>(row, 2 * ch + 1 - odd_first)) =
                        make_uint4(second[0], second[1], second[2], second[3]);
                }
            };

            // v15 (top of the file): fp8 P V when the tile's first row, the one that sees the fewest keys, sees at
            // least p.fp8_pv_min_keys keys (in all splits together). The same for every thread of the group.
            const int min_keys = p.causal ? min(len, min_token + shift + 1) : len;
            const bool fp8_pv = p.fp8_pv_min_keys > 0 && min_keys >= p.fp8_pv_min_keys;
            // The loop, instantiated for fp16 P V (v14's: V_t widened into vh_s after its softmax) and for fp8 P V
            // (V of computed tile i in fp8 buffer i % 2, read one tile late; the first computed tile's P is fp16 and
            // its P V widens V in registers, v12's pv_tile).
            auto run_tiles = [&](auto fp8_tag) {
                constexpr bool kFp8 = decltype(fp8_tag)::value;
                auto v_buf = [&](int i) { return kFp8 ? v_s + (i & 1) * C::kTileBytes : v_s; };
                if (n_tiles > 0) {
                    // ---- the first tile (K_0 landed in the prologue, in K buffer 0): S, the anchors (a), the
                    // exponentials. Its P V runs in the next tensor phase.
                    src.copy_contig(src.v, v_buf(0), kv_begin, copy_src_off, copy_dst_off);  // V_0
                    cp_async_commit();
                    float s[C::kMTiles][C::kSTiles][4];
                    uint32_t s16[C::kMTiles][C::kSTiles][2];
                    KStep k_first;  // v14 (1): before the token (K_0 landed in the prologue)
                    if (warp_has_rows) load_k_step(k_first, k_buf(0), 0);
                    // v16: this phase has no P V, so with fp8 P V the token goes straight back and Q K^T runs beside
                    // the other group's tensor phase; fp16 P V keeps v15's order (v16 (1)).
                    pp_begin();
                    if constexpr (kFp8) pp_end(false);
                    tile_qk(s, s16, k_buf(0), no_work, k_first);
                    if constexpr (!kFp8) pp_end(false);
                    tile_s(s, s16, kv_begin);
                    // (a): each row's exact max over the first tile (masked keys are -inf; a row with keys sees
                    // kv_begin). v15, fp8 P V: c_i 3 lower, P' = 8 P (the first tile's P' stays <= 1).
                    constexpr float kHeadroom = kAnchorHeadroom - (kFp8 ? kFp8PExtraLog2 : 0.0f);
                    float my_m0_min = INFINITY;
                    float my_q_max = 0.0f;
#pragma unroll
                    for (int mt = 0; mt < C::kMTiles; ++mt) {
#pragma unroll
                        for (int r = 0; r < 2; ++r) {
                            float m = -INFINITY;
#pragma unroll
                            for (int nt = 0; nt < C::kSTiles; ++nt) {
                                m = fmaxf(m, fmaxf(s[mt][nt][2 * r], s[mt][nt][2 * r + 1]));
                            }
                            const float m0 = quad_max(m) * p.scale_log2;
                            cshift[mt][r] = has_keys[mt][r] ? m0 + kHeadroom : 0.0f;
                            if (has_keys[mt][r]) {
                                my_m0_min = fminf(my_m0_min, m0);
                                if (p.skip) my_q_max = fmaxf(my_q_max, q_norm[mt][r]);
                            }
                        }
                    }
                    if (p.skip) {  // (b): the group's m0_min and q_max (p.skip is uniform: every warp takes it)
                        my_m0_min = warp_min(my_m0_min);
                        my_q_max = warp_max(my_q_max);
                        float* scratch = reinterpret_cast<float*>(smem + C::kScratch);
                        if (lane == 0) {
                            scratch[warp] = my_m0_min;
                            scratch[C::kWarps + warp] = my_q_max;
                        }
                        group_sync();  // the scratch is written
                        m0_min = scratch[0];
                        q_max = scratch[C::kWarps];
#pragma unroll
                        for (int w = 1; w < C::kWarps; ++w) {
                            m0_min = fminf(m0_min, scratch[w]);
                            q_max = fmaxf(q_max, scratch[C::kWarps + w]);
                        }
                    }
                    t = next_tile(1);
                    if (t < n_tiles) {
                        // K buffer 1 is not read in this tile
                        src.copy_contig(src.k, k_buf(1), kv_begin + t * kBlockN, copy_src_off, copy_dst_off);
                        cp_async_commit();
                    }
                    if (warp_has_rows) {
                        float lane_sum[C::kMTiles][2] = {};
                        exps(s, 0, C::kSTiles, lane_sum);
                        fold_sums(lane_sum);
                        pack_p(s, p_prev);  // fp16 in both forms (v15: the first key tile keeps fp16 P)
                    }
                    cp_async_wait_all();
                    group_sync();  // V_0 and the next K have landed; every warp is done reading K buffer 0
                    if constexpr (!kFp8) {
                        widen_v();
                        group_sync();  // V_0 in fp16 is complete
                    }
                    computed = 1;
                }
                // ---- the other tiles. Tensor phase: P V of the previous computed tile, then S = Q K^T of this one.
                // Then this tile's exponentials (and, fp16 P V, V_t widened).
                while (t < n_tiles) {
                    const int kv0 = kv_begin + t * kBlockN;
                    const int t_next = next_tile(t + 1);
                    // The next computed tile's K -> K buffer (computed + 1) % 2 (last read by Q K^T of computed tile
                    // computed - 1); V_t -> v_buf(computed) (fp16 P V: last read by the previous tile's widen_v; fp8
                    // P V: by the P V of computed tile computed - 2); all before the barrier that ended the previous
                    // tile.
                    // (v16 (3) and (3b) moved these into the tensor phase; both were slower, see the top of the file.)
                    if (t_next < n_tiles) {
                        src.copy_contig(src.k, k_buf(computed + 1), kv_begin + t_next * kBlockN, copy_src_off,
                                        copy_dst_off);
                    }
                    src.copy_contig(src.v, v_buf(computed), kv0, copy_src_off, copy_dst_off);
                    cp_async_commit();
                    float s[C::kMTiles][C::kSTiles][4];
                    uint32_t s16[C::kMTiles][C::kSTiles][2];
                    // fp8 P V, but the P of the first computed tile is fp16: v12's P V with V widened in registers.
                    const bool pv16_regs = kFp8 && computed == 1;
                    const unsigned char* v_prev = v_buf(computed - 1);  // fp8 P V: landed at the last barrier
                    // v14 (1): P V's first V fragments before the token (fp16 P V: vh_s complete since the last
                    // barrier; fp8 P V: V of the previous tile landed at it).
                    uint32_t v_first[2][4];
                    if (warp_has_rows) {
                        if constexpr (kFp8) {
                            if (!pv16_regs) load_v8_first<C>(v_first, v_prev, lane, 0);
                        } else {
                            load_v_first<C>(v_first, vh_s, a_row, a_chunk, 0);
                        }
                    }
                    pp_begin();
                    // P V first, then Q K^T. v16: the token goes to the other group right after P V's mma (pp_end
                    // below), so that its P V overlaps this Q K^T.
                    // v13 (B): the mma of P V's column block j, then the fold of block j - 1; the last kLateBlocks
                    // blocks are folded between Q K^T's k-steps (late_folds), over all but the last k-step.
                    // v14 (1): Q K^T's first K fragments before the mma of P V's last column block.
                    uint32_t part[kVBlocks][C::kMTiles][4][2];  // fp16 partial sums of every column block
                    KStep k_first;
                    if (warp_has_rows) {
                        if (pv16_regs) {
                            load_k_step(k_first, k_buf(computed), 0);
                            pv_tile<C>(acc, p_prev, ones, v_prev, a_row, a_chunk);  // folds included
                        } else {
#pragma unroll
                            for (int j = 0; j < kVBlocks; ++j) {
                                if (j == kVBlocks - 1) load_k_step(k_first, k_buf(computed), 0);
                                if constexpr (kFp8) {
                                    if (j == 0) {
                                        pv8_mma_block<C>(part[0], p_prev, v_prev, lane, 0, v_first);
                                    } else {
                                        uint32_t vf[2][4];
                                        load_v8_first<C>(vf, v_prev, lane, j);
                                        pv8_mma_block<C>(part[j], p_prev, v_prev, lane, j, vf);
                                    }
                                } else {
                                    if (j == 0) {
                                        pv_mma_block_h<C>(part[0], p_prev, vh_s, a_row, a_chunk, 0, v_first);
                                    } else {
                                        uint32_t vf[2][4];
                                        load_v_first<C>(vf, vh_s, a_row, a_chunk, j);
                                        pv_mma_block_h<C>(part[j], p_prev, vh_s, a_row, a_chunk, j, vf);
                                    }
                                }
                                if (j >= 1 && j - 1 < kVBlocks - kLateBlocks) {
                                    pv_fold_block<C>(acc, part[j - 1], ones, j - 1, 0, 4);
                                }
                            }
                        }
                    }
                    // v16: every warp, with or without rows, hands the token over once per phase; v16 (1): here only
                    // with fp8 P V, after Q K^T with fp16 P V.
                    if constexpr (kFp8) pp_end(false);
                    auto late_folds = [&](int kc) {
                        if (pv16_regs) return;  // pv_tile folded everything
#pragma unroll
                        for (int u = 0; u < kLateUnits; ++u) {
                            if (u * (kSSteps - 1) / kLateUnits != kc) continue;  // after k-step u (kSSteps-1) / units
                            const int jj = kVBlocks - kLateBlocks + u / 4;
                            pv_fold_block<C>(acc, part[jj], ones, jj, u % 4, u % 4 + 1);
                        }
                    };
                    tile_qk(s, s16, k_buf(computed), late_folds, k_first);
                    if constexpr (!kFp8) pp_end(false);
                    tile_s(s, s16, kv0);
                    if (warp_has_rows) {
                        float lane_sum[C::kMTiles][2] = {};
                        exps(s, 0, C::kSTiles, lane_sum);
                        fold_sums(lane_sum);
                        if constexpr (kFp8) {
                            pack_p8(s, p_prev);
                        } else {
                            pack_p(s, p_prev);
                        }
                    }
                    cp_async_wait_all();
                    group_sync();  // V_t and the next K have landed; every warp is done with the V it read and this K
                    if constexpr (!kFp8) {
                        widen_v();
                        group_sync();  // V_t in fp16 is complete
                    }
                    t = t_next;
                    ++computed;
                }
                // The last computed tile's P V, in a tensor phase of its own (run empty by a group without a tile: it
                // still takes the token and hands it over).
                pp_begin();
                if (warp_has_rows && computed > 0) {
                    if constexpr (kFp8) {
                        if (computed == 1) {
                            pv_tile<C>(acc, p_prev, ones, v_buf(0), a_row, a_chunk);  // fp16 P of the first tile
                        } else {
                            pv8_tile<C>(acc, p_prev, ones, v_buf(computed - 1), lane);
                        }
                    } else {
                        pv_tile_h<C>(acc, p_prev, ones, vh_s, a_row, a_chunk);
                    }
                }
                pp_end(false);
            };
            if (fp8_pv) {
                run_tiles(std::true_type{});
            } else {
                run_tiles(std::false_type{});
            }
            // (d), counted only by forward_with_stats (p.stats is the same for every thread, so the quad shuffles run
            // in every lane or in none). fp16 P V: a row that sees a key needs 4 * 448 * L_i <= 32752 and a finite l_i.
            // v15, fp8 P V: L_i <= 448 (no P' can have saturated), a finite l_i and a finite O (no fp16 partial sum and
            // no S overflowed). NaN fails every comparison. Lane c = 0 of each quad counts the quad's rows.
            if (p.stats != nullptr) {
                int overflowed_rows = 0;
#pragma unroll
                for (int mt = 0; mt < C::kMTiles; ++mt) {
#pragma unroll
                    for (int r = 0; r < 2; ++r) {
                        const float l = quad_sum(row_sum[mt][r]);
                        const float big = quad_max(lane_max[mt][r]);
                        bool ok;
                        if (fp8_pv) {
                            float bad = 0.0f;
#pragma unroll
                            for (int ot = 0; ot < C::kOTiles; ++ot) {
                                if (!isfinite(acc[mt][ot][2 * r]) || !isfinite(acc[mt][ot][2 * r + 1])) bad = 1.0f;
                            }
                            ok = l < INFINITY && big <= kFp8PMax && quad_max(bad) == 0.0f;
                        } else {
                            ok = l < INFINITY && big <= kLaneSumLimit;
                        }
                        if (has_keys[mt][r] && !ok && c == 0) ++overflowed_rows;
                    }
                }
                if (overflowed_rows > 0) atomicAdd(&p.stats[1], overflowed_rows);
                if (tid == 0 && tile_active) {  // v12: one count per warp group with a query tile
                    atomicAdd(&p.stats[0], skipped_tiles);
                    atomicAdd(&p.stats[2], 1);
                }
            }
        } else if constexpr (C::kLoop == kLoopPvBehind) {
            // P_{t-1} V_{t-1} runs while the softmax of S_t does, so the tensor cores work during the softmax. The
            // extra state is P_{t-1} packed in fp16 with its alpha_{t-1}, and a second V buffer: V_t is copied into
            // buffer t % 2 while V_{t-1} is read from the other one. Two barriers per tile, as in the plain loop. At
            // the top of tile t: K_t and V_{t-1} have landed and every warp can see them (the wait and barrier ending
            // tile t-1, or the prologue for K_0), and every warp is done with V_{t-2}, which buffer t % 2 held.
            uint32_t p_prev[C::kMTiles][C::kPKSteps][4];  // P_{t-1}, fp16
            float alpha_prev[C::kMTiles][2];              // alpha_{t-1}: its fold O = alpha_{t-1} O + P_{t-1} V_{t-1}
            constexpr int kBlocks = D / 32;               // 32-column blocks of P V
            for (int t = 0; t < n_tiles; ++t) {
                const int kv0 = kv_begin + t * kBlockN;
                src.copy(src.v, v_s + (t & 1) * C::kTileBytes, kv0, pages);
                cp_async_commit();
                if (t + 1 < n_tiles) src.fetch_pages(next_pages, kv0 + kBlockN);
                float s[C::kMTiles][C::kSTiles][4];
                compute_s(s, k_s);
                group_sync();  // every warp is done reading K_t
                if (t + 1 < n_tiles) {
                    src.copy(src.k, k_s, kv0 + kBlockN, next_pages);
                    cp_async_commit();
                }
                if (warp_has_rows) {
                    mask_s(s, kv0);
                    if (t > 0) {
                        // The column blocks of P_{t-1} V_{t-1} and slices 0-5 of the softmax of S_t, interleaved
                        // (slices 6-7 are empty: kPvAcc16 folds alpha into P V).
                        const unsigned char* v_prev = v_s + ((t - 1) & 1) * C::kTileBytes;
#pragma unroll
                        for (int j = 0; j < kBlocks; ++j) {
                            pv_block<C>(acc, p_prev, alpha_prev, v_prev, a_row, a_chunk, j);
#pragma unroll
                            for (int sl = j * 6 / kBlocks; sl < (j + 1) * 6 / kBlocks; ++sl) softmax_slice(s, sl);
                        }
                    } else {
#pragma unroll
                        for (int sl = 0; sl < 6; ++sl) softmax_slice(s, sl);
                    }
                    pack_p(s, p_prev);
#pragma unroll
                    for (int mt = 0; mt < C::kMTiles; ++mt) {
                        alpha_prev[mt][0] = alpha[mt][0];
                        alpha_prev[mt][1] = alpha[mt][1];
                    }
                }
                cp_async_wait_all();
                group_sync();  // K_{t+1} and V_t have landed; every warp is done with V_{t-1}
#pragma unroll
                for (int it = 0; it < KVCopy::kIters; ++it) pages[it] = next_pages[it];
            }
            // The last tile's P V (V_{n-1} landed at the last wait and barrier).
            if (warp_has_rows && n_tiles > 0) {
                pv_tile<C>(acc, p_prev, alpha_prev, v_s + ((n_tiles - 1) & 1) * C::kTileBytes, a_row, a_chunk);
            }
        } else {
            // One K and one V buffer, two barriers per tile (v4, as in FlashAttention-2): V_t travels while
            // S = Q K_t^T is computed, K_{t+1} while the softmax and P V_t run. One S in registers.
            for (int t = 0; t < n_tiles; ++t) {
                const int kv0 = kv_begin + t * kBlockN;
                src.copy(src.v, v_s, kv0, pages);
                cp_async_commit();
                if (t + 1 < n_tiles) src.fetch_pages(next_pages, kv0 + kBlockN);
                float s[C::kMTiles][C::kSTiles][4];
                compute_s(s, k_s);
                cp_async_wait_all();
                group_sync();  // V_t has landed, and every warp is done reading K_t
                if (t + 1 < n_tiles) {
                    src.copy(src.k, k_s, kv0 + kBlockN, next_pages);
                    cp_async_commit();
                }
                if (warp_has_rows) {
                    mask_s(s, kv0);
#pragma unroll
                    for (int sl = 0; sl < 8; ++sl) softmax_slice(s, sl);
                    pv(s, v_s);
                }
                cp_async_wait_all();
                group_sync();  // K_{t+1} has landed, and every warp is done reading V_t
#pragma unroll
                for (int it = 0; it < KVCopy::kIters; ++it) pages[it] = next_pages[it];
            }
        }

        // ---- epilogue: O = acc / l (rows with no visible key: 0), times v_scale
        const bool split_mode = p.num_splits > 1;
        const int64_t rows_all = static_cast<int64_t>(p.batch) * p.q_heads * p.nq;  // stride between splits
#pragma unroll
        for (int mt = 0; mt < C::kMTiles; ++mt) {
#pragma unroll
            for (int r = 0; r < 2; ++r) {
                const float l = quad_sum(row_sum[mt][r]);
                const int row = row0 + warp * C::kWarpRows + mt * 16 + g + 8 * r;
                if (row >= rows_total) continue;
                const int token = row / p.group;
                const int head = kv_head * p.group + row % p.group;
                const int64_t row_id = (static_cast<int64_t>(b) * p.q_heads + head) * p.nq + token;
                const float inv_l = l > 0.0f ? p.v_scale / l : 0.0f;
                if (split_mode) {
                    // Partial result of this split, fp32, and its log-sum-exp in base 2 (-inf if the row saw no key).
                    float* out = p.o_part + (split * rows_all + row_id) * D;
#pragma unroll
                    for (int j = 0; j < D / 32; ++j) {
#pragma unroll
                        for (int half = 0; half < 2; ++half) {
                            const float* even = acc[mt][4 * j + 2 * half];
                            const float* odd = acc[mt][4 * j + 2 * half + 1];
                            *reinterpret_cast<float4*>(out + 32 * j + 16 * half + 4 * c) =
                                make_float4(even[2 * r] * inv_l, odd[2 * r] * inv_l, even[2 * r + 1] * inv_l,
                                            odd[2 * r + 1] * inv_l);
                        }
                    }
                    if (c == 0) {
                        p.lse_part[split * rows_all + row_id] =
                            l > 0.0f ? (fixed_shift_used ? cshift[mt][r] : row_max[mt][r] * p.scale_log2) + __log2f(l)
                                     : -INFINITY;
                    }
                } else {
                    __half* out = static_cast<__half*>(p.o) + row_id * D;
#pragma unroll
                    for (int j = 0; j < D / 32; ++j) {
#pragma unroll
                        for (int half = 0; half < 2; ++half) {
                            const float* even = acc[mt][4 * j + 2 * half];
                            const float* odd = acc[mt][4 * j + 2 * half + 1];
                            store_half4(out + 32 * j + 16 * half + 4 * c, even[2 * r] * inv_l, odd[2 * r] * inv_l,
                                        even[2 * r + 1] * inv_l, odd[2 * r + 1] * inv_l);
                        }
                    }
                }
            }
        }
        if (!split_mode || !tile_active) continue;  // v12: a spare warp group has no partial result to merge

        // ---- v8: the last split of this query tile to finish merges all of them
        __threadfence();  // this thread's partial results are visible to the whole GPU ...
        group_sync();     // ... for every thread of the group, before the group reports
        const int tile_id = bh * (gridDim.x * C::kGroups) + q_tile;
        if (tid == 0) {
            const int done_before = atomicAdd(&p.counters[tile_id], 1);
            *last_flag = done_before == p.num_splits - 1;
            if (*last_flag) p.counters[tile_id] = 0;  // ready for the next call
        }
        group_sync();
        if (!*last_flag) continue;
        __threadfence();

        // One row per warp at a time: the lanes read the splits' lse (2 per lane), then each lane merges D/32 columns.
        // __ldcg reads from L2: the other blocks' results never were in this SM's L1.
        constexpr int kCols = D / 32;
        for (int rl = warp; rl < kBlockM; rl += C::kWarps) {
            const int row = row0 + rl;
            if (row >= rows_total) break;
            const int token = row / p.group;
            const int head = kv_head * p.group + row % p.group;
            const int64_t row_id = (static_cast<int64_t>(b) * p.q_heads + head) * p.nq + token;
            const float lse_a = lane < p.num_splits ? __ldcg(p.lse_part + lane * rows_all + row_id) : -INFINITY;
            const float lse_b =
                lane + 32 < p.num_splits ? __ldcg(p.lse_part + (lane + 32) * rows_all + row_id) : -INFINITY;
            const float big_m = warp_max(fmaxf(lse_a, lse_b));
            const float w_a = lse_a == -INFINITY ? 0.0f : ex2(lse_a - big_m);
            const float w_b = lse_b == -INFINITY ? 0.0f : ex2(lse_b - big_m);
            const float total = warp_sum(w_a + w_b);
            const float inv_total = total > 0.0f ? 1.0f / total : 0.0f;  // a row that sees no key at all: o = 0
            float out[kCols] = {};
            for (int s = 0; s < p.num_splits; ++s) {
                const float w = __shfl_sync(0xffffffffu, s < 32 ? w_a : w_b, s & 31);
                if (w == 0.0f) continue;  // the same for every lane: no divergence
                const float* part = p.o_part + (s * rows_all + row_id) * D + lane * kCols;
                if constexpr (kCols == 4) {
                    const float4 x = __ldcg(reinterpret_cast<const float4*>(part));
                    out[0] += w * x.x;
                    out[1] += w * x.y;
                    out[2] += w * x.z;
                    out[3] += w * x.w;
                } else {
                    const float2 x = __ldcg(reinterpret_cast<const float2*>(part));
                    out[0] += w * x.x;
                    out[1] += w * x.y;
                }
            }
            __half* dst = static_cast<__half*>(p.o) + row_id * D + lane * kCols;
            if constexpr (kCols == 4) {
                store_half4(dst, out[0] * inv_total, out[1] * inv_total, out[2] * inv_total, out[3] * inv_total);
            } else {
                store_half2(dst, out[0] * inv_total, out[1] * inv_total);
            }
        }
    }  // work items

    // v12/v13: this group's last tensor phase, empty: it tells the other group that this one is done (pp_drain).
    pp_begin();
    pp_end(true);
    pp_drain();
    // v13 (2): the last warp group to finish resets the counters for the next call. Every group claimed for the last
    // time before it counted itself done (the fence orders the two atomics), so no claim of this launch follows the
    // reset.
    if (p.persistent && tid == 0) {
        __threadfence();
        const int done_before = atomicAdd(p.work + 1, 1);
        if (done_before == static_cast<int>(gridDim.x) * C::kGroups - 1) {
            p.work[0] = 0;
            p.work[1] = 0;
        }
    }
}

// v10 (b): the largest key norm of every key tile (square root rounded up), for skipping. One block per key tile of
// kBlockN keys of one (sequence, KV head); the tiles line up with the attention kernel's (its split ranges start at
// multiples of kBlockN). Keys >= nk are left out. Thread t reads 16-byte chunks t, t + kThreads, ...: chunk ch is
// bytes 16 (ch % kChunksPerKey) of key ch / kChunksPerKey, so a key's chunks are consecutive lanes of one warp.
template <class C>
__global__ void __launch_bounds__(C::kThreads) myfa_v16_meta_kernel(const Params p) {
    constexpr int kChunksPerKey = C::kRowBytes / 16;  // 8 (d=128) or 4 (d=64)
    constexpr int kTileChunks = C::kBlockN * kChunksPerKey;
    static_assert(kTileChunks % C::kThreads == 0, "every thread loops the same number of times (shuffles)");
    static_assert(32 % kChunksPerKey == 0, "a key's chunks are lanes of one warp");
    const int tile = blockIdx.x;
    const int64_t head = blockIdx.y;  // b * kv_heads + kv_head
    const unsigned char* k = static_cast<const unsigned char*>(p.k) + head * p.nk * C::D;
    float key_sq = 0.0f;
#pragma unroll
    for (int i = 0; i < kTileChunks / C::kThreads; ++i) {
        const int chunk = static_cast<int>(threadIdx.x) + i * C::kThreads;
        const int key = tile * C::kBlockN + chunk / kChunksPerKey;
        float sq = 0.0f;
        if (key < p.nk) {
            const int64_t offset = static_cast<int64_t>(key) * C::D + (chunk % kChunksPerKey) * 16;
            sq = e4m3x16_sum_sq(*reinterpret_cast<const uint4*>(k + offset));
        }
#pragma unroll
        for (int off = 1; off < kChunksPerKey; off <<= 1) sq += __shfl_xor_sync(0xffffffffu, sq, off);
        key_sq = fmaxf(key_sq, sq);
    }
    __shared__ float warp_sq[C::kWarps];
    key_sq = warp_max(key_sq);
    if (threadIdx.x % 32 == 0) warp_sq[threadIdx.x / 32] = key_sq;
    __syncthreads();
    if (threadIdx.x == 0) {
#pragma unroll
        for (int w = 1; w < C::kWarps; ++w) key_sq = fmaxf(key_sq, warp_sq[w]);
        p.k_norm[head * p.meta_tiles + tile] = __fsqrt_ru(key_sq);
    }
}

// ================================================================================================ host side

// v7: tile sizes and register targets, from a sweep on this laptop (2026-11-28, guide section 0.4). fp16 prefill,
// % of SDPA at N=4096 without / with the causal mask:
//   d=128: 4 warps x 64 keys, up to 255 registers (2 blocks/SM)  95.8 / 98.0   <- chosen
//          the same, capped at 168 registers (3 blocks/SM)       93.9 / 95.5   (spills 72 bytes)
//          4 warps x 32 keys                                     93.5 / 95.6
//          4 warps x 128 keys                                    80.5 / 83.4
//          8 warps x 64 keys / x 32 keys                         84.2 / 82.3,  78.5 / 76.9
//   d=64:  4 warps x 128 keys                                    97.4 / 109.3  <- chosen
//          4 warps x 64 keys                                     96.4 / 107.8
// (That sweep was made with fp16 inputs, before the overlap loop; v8 has taken fp8 e4m3 only since.) Decode
// (kPaged) keeps v3's 64-key tiles.
//
// The overlap loop keeps a second S in registers (about 32 more), so every configuration may use up to 255
// registers: no spills, 2 blocks per SM at most. Paired measurements of the overlap, 2026-11-28, made while v8
// still took fp16 and bf16 (7 rounds per shape, both builds timed back to back in each round; speedup over the
// loop without overlap, median range over N = 4096, 8192 and both masks; guide section 0.6):
//   fp16 / bf16, d=128                                 +0.7 .. +1.2%
//   fp16 / bf16, d=64                                  +0.4 .. +3.0%
//   fp8 prefill, d=128 / d=64                          -1.8 .. +0.6% / -0.6 .. -2.7%
// Two other ideas were measured and removed: widening fp8 V once per block into an fp16 copy, and double K and V
// buffers (one barrier per tile). Alone, no gain beyond the run-to-run spread; together with the overlap, 56-64
// KiB per block left 1 block per SM: 13-31% slower prefill, 44-55% slower decode at d=128.
//
// v9: the configuration of each case. Cfg's arguments after D: warps per block (v12: per warp group), m16 tiles of
// query rows per warp, keys per tile, paged cache, register floor (255: 2 blocks of 4 warps per SM; 168: 3; 128: 4),
// main-loop form, Q in registers, fp16 P V accumulation, fp16 Q K^T accumulation (v10), warp groups per block (v12).
// Prefill d=128 non-causal: the configuration measured fastest so far (1.39x
// v8_unified, top of the file). The other prefill cases: v8_unified's tiles plus change 1, to be confirmed with
// tune_v9.py. Decode: v8_unified's configuration, unchanged (memory-bound, a few query rows per block).
template <bool kPaged, int D, bool kCausal>
struct Tiles {
    using Decode = Cfg<D, 4, 1, 64, true, 255, kLoopSAhead, true, false>;
    // v10: prefill uses the fixed-shift loop with v9's tiles (the causal and d=64 ones in their plain-loop form).
    // v12: two warp groups per block (last argument), ping-pong. v13 (A): non-causal d=128 takes the causal tiles
    // (64 query rows per group, 64-key tiles, Q in registers; top of the file), no longer 128 x 32.
    using Prefill128 = Cfg<128, 4, 1, 64, false, 255, kLoopFixedShift, true, true, true, 2>;
    using Prefill128Causal = Cfg<128, 4, 1, 64, false, 255, kLoopFixedShift, true, true, true, 2>;
    using Prefill64 = Cfg<64, 4, 1, 128, false, 255, kLoopFixedShift, true, true, true, 2>;
    using C = std::conditional_t<
        kPaged, Decode, std::conditional_t<D == 64, Prefill64, std::conditional_t<kCausal, Prefill128Causal, Prefill128>>>;
};

// FlashAttention-2's split heuristic: no split if the blocks already fill the GPU; otherwise the smallest number
// of splits whose last wave is at least 85% as full as the best choice.
int choose_splits(int64_t blocks, int slots, int key_tiles) {
    if (blocks >= 0.8 * slots) return 1;
    const int max_splits = std::min({kMaxSplits, slots, std::max(key_tiles, 1)});
    auto ceil_div = [](int a, int b) { return (a + b - 1) / b; };
    auto eligible = [&](int s) { return s == 1 || ceil_div(key_tiles, s) != ceil_div(key_tiles, s - 1); };
    std::vector<float> efficiency(max_splits + 1, 0.0f);
    float best = 0.0f;
    for (int s = 1; s <= max_splits; ++s) {
        if (!eligible(s)) continue;
        const float waves = static_cast<float>(blocks * s) / slots;
        efficiency[s] = waves / std::ceil(waves);
        best = std::max(best, efficiency[s]);
    }
    for (int s = 1; s <= max_splits; ++s) {
        if (eligible(s) && efficiency[s] >= 0.85f * best) return s;
    }
    return 1;
}

// One counter per (query tile, b, kv head), kept at 0 between calls by the merging block. Allocated once per
// device and grown when needed. Calls on two streams at the same time would share them: don't.
// v13 (2): the persistent launch's [next work item, warp groups done], kept at 0 between calls by the last warp
// group to finish. One pair per device; calls on two streams at the same time would share it: don't.
int* work_counters(const torch::Device& device) {
    static std::vector<torch::Tensor> per_device(64);
    auto& buf = per_device.at(device.index());
    if (!buf.defined()) buf = torch::zeros({2}, torch::dtype(torch::kInt32).device(device));
    return buf.data_ptr<int>();
}

int* split_counters(int64_t count, const torch::Device& device) {
    static std::vector<torch::Tensor> per_device(64);
    auto& buf = per_device.at(device.index());
    if (!buf.defined() || buf.numel() < count) {
        buf = torch::zeros({std::max<int64_t>(count, 4096)}, torch::dtype(torch::kInt32).device(device));
    }
    return buf.data_ptr<int>();
}

template <bool kPaged, int D, bool kCausal>
void run(Params p, int max_keys, const torch::Tensor& q, int num_splits) {
    using C = typename Tiles<kPaged, D, kCausal>::C;
    const int q_tiles = (p.nq * p.group + C::kBlockM - 1) / C::kBlockM;
    const int grid_x = (q_tiles + C::kGroups - 1) / C::kGroups;  // v12: kGroups query tiles per block
    const int64_t blocks = static_cast<int64_t>(q_tiles) * p.batch * p.kv_heads;  // query tiles to compute
    TORCH_CHECK(static_cast<int64_t>(p.batch) * p.kv_heads <= kMaxGrid, "B * Hkv must be <= ", kMaxGrid);
    TORCH_CHECK(blocks < INT32_MAX, "too many query tiles");  // v13 (2): work items are int
    const int sms = at::cuda::getCurrentDeviceProperties()->multiProcessorCount;
    if (num_splits <= 0) {
        // slots: query tiles that run at the same time (v12: kGroups per block)
        num_splits = choose_splits(blocks, sms * C::kMinBlocks * C::kGroups, (max_keys + C::kBlockN - 1) / C::kBlockN);
    }
    p.num_splits = std::min(num_splits, kMaxSplits);

    torch::Tensor o_part, lse_part;
    if (p.num_splits > 1) {
        const auto f32 = q.options().dtype(torch::kFloat32);
        const int64_t rows_all = static_cast<int64_t>(p.batch) * p.q_heads * p.nq;
        o_part = torch::empty({p.num_splits, rows_all, D}, f32);
        lse_part = torch::empty({p.num_splits, rows_all}, f32);
        p.o_part = o_part.data_ptr<float>();
        p.lse_part = lse_part.data_ptr<float>();
        // tile_id = blockIdx.y * (grid_x * kGroups) + q_tile
        p.counters = split_counters(static_cast<int64_t>(grid_x) * C::kGroups * p.batch * p.kv_heads, q.device());
    }
    // v10 (b): the key norms, only when skipping, on the same stream just before the attention kernel. The tensor is
    // freed when run() returns; the caching allocator only reuses its memory for work queued after both kernels.
    torch::Tensor k_norm;
    if constexpr (C::kLoop == kLoopFixedShift) {
        p.meta_tiles = (p.nk + C::kBlockN - 1) / C::kBlockN;
        if (p.skip && p.meta_tiles > 0) {
            k_norm = torch::empty({static_cast<int64_t>(p.batch) * p.kv_heads * p.meta_tiles},
                                  q.options().dtype(torch::kFloat32));
            p.k_norm = k_norm.data_ptr<float>();
            const dim3 meta_grid(p.meta_tiles, p.batch * p.kv_heads);
            myfa_v16_meta_kernel<C><<<meta_grid, C::kThreads, 0, at::cuda::getCurrentCUDAStream()>>>(p);
            C10_CUDA_KERNEL_LAUNCH_CHECK();
        } else {
            p.skip = false;
        }
    }
    auto kernel = &myfa_v16_kernel<C>;
    C10_CUDA_CHECK(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, C::kBlockSmemBytes));
    dim3 grid(grid_x, p.batch * p.kv_heads, p.num_splits);
    // v13 (2): ping-pong prefill without split-KV: one block per slot, and the warp groups take query tiles from
    // p.work (the counters start and end at 0).
    p.persistent = C::kGroups > 1 && p.num_splits == 1;
    if (p.persistent) {
        const int64_t slots = static_cast<int64_t>(sms) * C::kMinBlocks;
        grid = dim3(static_cast<unsigned>(std::min<int64_t>(slots, (blocks + C::kGroups - 1) / C::kGroups)), 1, 1);
        p.work = work_counters(q.device());
    }
    kernel<<<grid, C::kBlockThreads, C::kBlockSmemBytes, at::cuda::getCurrentCUDAStream()>>>(p);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

// Prefill picks its configuration from the head dimension and the mask; decode has one configuration.
template <bool kPaged>
void run_for_head_dim(const Params& p, int max_keys, const torch::Tensor& q, int num_splits, int64_t d) {
    if constexpr (kPaged) {
        if (d == 64) {
            run<true, 64, false>(p, max_keys, q, num_splits);
        } else {
            run<true, 128, false>(p, max_keys, q, num_splits);
        }
    } else if (d == 64) {
        if (p.causal) {
            run<false, 64, true>(p, max_keys, q, num_splits);
        } else {
            run<false, 64, false>(p, max_keys, q, num_splits);
        }
    } else if (p.causal) {
        run<false, 128, true>(p, max_keys, q, num_splits);
    } else {
        run<false, 128, false>(p, max_keys, q, num_splits);
    }
}

// The only input type of v8. The message names the other types so that every rejection explains itself.
void check_e4m3(const torch::Tensor& t, const char* name) {
    TORCH_CHECK(t.scalar_type() == torch::kFloat8_e4m3fn, name,
                " must be float8_e4m3fn: v8_unified takes fp8 e4m3 only (no fp16, bf16, fp32 or e5m2), got ",
                t.scalar_type());
}

Params base_params(const torch::Tensor& q, const torch::Tensor& k, const torch::Tensor& v, torch::Tensor& o) {
    Params p{};
    p.q = q.data_ptr();
    p.k = k.data_ptr();
    p.v = v.data_ptr();
    p.o = o.data_ptr();
    p.num_splits = 1;
    p.v_scale = 1.0f;
    return p;
}

}  // namespace

torch::Tensor forward_impl(torch::Tensor q, torch::Tensor k, torch::Tensor v, bool causal, int* stats, bool skip,
                           int64_t fp8_pv_min_keys) {
    check_e4m3(q, "q");
    check_e4m3(k, "k");
    check_e4m3(v, "v");
    for (const auto& t : {q, k, v}) {
        TORCH_CHECK(t.is_cuda(), "q, k, v must be CUDA tensors");
        TORCH_CHECK(t.dim() == 4 && t.is_contiguous(), "q, k, v must be contiguous [B, H, N, d]");
        // 16-byte copies (cp.async and the v10 metadata kernel) need 16-byte aligned rows.
        TORCH_CHECK(reinterpret_cast<uintptr_t>(t.data_ptr()) % 16 == 0, "q, k, v must be 16-byte aligned");
    }
    TORCH_CHECK(v.sizes() == k.sizes(), "k and v must have the same shape");
    TORCH_CHECK(k.size(0) == q.size(0) && k.size(2) == q.size(2) && k.size(3) == q.size(3),
                "q [B, Hq, N, d] and k, v [B, Hkv, N, d] must agree on B, N and d");
    TORCH_CHECK(k.size(1) > 0 && q.size(1) % k.size(1) == 0, "Hq must be a multiple of Hkv");
    TORCH_CHECK(q.size(3) == 64 || q.size(3) == 128, "head dimension must be 64 or 128, got ", q.size(3));
    const at::cuda::OptionalCUDAGuard device_guard(q.device());

    auto o = torch::empty_like(q, q.options().dtype(torch::kHalf));
    if (o.numel() == 0) return o;
    Params p = base_params(q, k, v, o);
    p.batch = static_cast<int>(q.size(0));
    p.q_heads = static_cast<int>(q.size(1));
    p.kv_heads = static_cast<int>(k.size(1));
    p.group = p.q_heads / p.kv_heads;
    p.nq = static_cast<int>(q.size(2));
    p.nk = p.nq;
    p.page_size = 1;
    p.scale_log2 = kLog2e / std::sqrt(static_cast<float>(q.size(3)));
    p.causal = causal;
    p.stats = stats;
    p.skip = skip;
    TORCH_CHECK(fp8_pv_min_keys >= 0, "fp8_pv_min_keys must be >= 0 (0: no fp8 P V)");
    p.fp8_pv_min_keys = static_cast<int>(std::min<int64_t>(fp8_pv_min_keys, INT32_MAX));
    run_for_head_dim<false>(p, p.nk, q, 0, q.size(3));
    return o;
}

torch::Tensor forward(torch::Tensor q, torch::Tensor k, torch::Tensor v, bool causal) {
    return forward_impl(q, k, v, causal, nullptr, false, kFp8PvMinKeys);
}

// v10: forward, plus the counters of the new softmax, int32 summed over the blocks of the call: [tiles skipped by (b),
// rows that failed the overflow check (d) (their output is not trustworthy), blocks]. skip=True turns on (b) (one extra
// pass over K).
std::tuple<torch::Tensor, torch::Tensor> forward_with_stats(torch::Tensor q, torch::Tensor k, torch::Tensor v,
                                                            bool causal, bool skip, int64_t fp8_pv_min_keys) {
    TORCH_CHECK(q.is_cuda(), "q, k, v must be CUDA tensors");
    auto stats = torch::zeros({3}, q.options().dtype(torch::kInt32));
    auto o = forward_impl(q, k, v, causal, stats.data_ptr<int>(), skip, fp8_pv_min_keys);
    return {o, stats};
}

torch::Tensor decode(torch::Tensor q, torch::Tensor k_cache, torch::Tensor v_cache, torch::Tensor block_table,
                     torch::Tensor seq_lens, int64_t num_splits, double k_scale, double v_scale, double q_scale) {
    check_e4m3(q, "q");
    check_e4m3(k_cache, "k_cache");
    check_e4m3(v_cache, "v_cache");
    for (const auto& t : {q, k_cache, v_cache, block_table, seq_lens}) {
        TORCH_CHECK(t.is_cuda() && t.is_contiguous(), "all inputs must be contiguous CUDA tensors");
    }
    TORCH_CHECK(q.dim() == 3 || q.dim() == 4, "q must be [B, Hq, d] or [B, Hq, Nq, d], got ", q.sizes());
    TORCH_CHECK(k_cache.dim() == 4 && v_cache.sizes() == k_cache.sizes(),
                "k_cache and v_cache must be [num_pages, page_size, Hkv, d], the same shape");
    const int64_t batch = q.size(0);
    const int64_t d = q.size(-1);
    TORCH_CHECK(d == 64 || d == 128, "head dimension must be 64 or 128, got ", d);
    TORCH_CHECK(k_cache.size(3) == d, "q and the cache must have the same head dimension");
    TORCH_CHECK(block_table.scalar_type() == torch::kInt32 && block_table.dim() == 2 && block_table.size(0) == batch,
                "block_table must be int32 [B, max_pages]");
    TORCH_CHECK(seq_lens.scalar_type() == torch::kInt32 && seq_lens.dim() == 1 && seq_lens.size(0) == batch,
                "seq_lens must be int32 [B]");
    TORCH_CHECK(k_cache.size(2) > 0 && q.size(1) % k_cache.size(2) == 0, "Hq must be a multiple of Hkv");
    const at::cuda::OptionalCUDAGuard device_guard(q.device());

    auto o = torch::empty_like(q, q.options().dtype(torch::kHalf));
    if (o.numel() == 0) return o;
    Params p = base_params(q, k_cache, v_cache, o);
    p.block_table = block_table.data_ptr<int>();
    p.seq_lens = seq_lens.data_ptr<int>();
    p.batch = static_cast<int>(batch);
    p.q_heads = static_cast<int>(q.size(1));
    p.kv_heads = static_cast<int>(k_cache.size(2));
    p.group = p.q_heads / p.kv_heads;
    p.nq = q.dim() == 4 ? static_cast<int>(q.size(2)) : 1;
    p.nk = 0;
    p.max_pages = static_cast<int>(block_table.size(1));
    p.page_size = static_cast<int>(k_cache.size(1));
    p.scale_log2 = static_cast<float>(q_scale * k_scale) * kLog2e / std::sqrt(static_cast<float>(d));
    p.v_scale = static_cast<float>(v_scale);
    p.causal = true;  // the new tokens are the last nq of each sequence; for nq = 1 every key is visible
    // Longest possible sequence, from the block table's width: no device-to-host copy of seq_lens.
    const int max_keys = static_cast<int>(std::min<int64_t>(block_table.size(1) * k_cache.size(1), INT32_MAX));
    const int splits = static_cast<int>(num_splits);

    run_for_head_dim<true>(p, max_keys, q, splits, d);
    return o;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    // bench.py and test_flash.py read this to give v8 fp8 inputs.
    m.attr("INPUT_DTYPE") = "fp8_e4m3";
    m.def("forward", &forward,
          "v16_ppend prefill, fp8 e4m3 (fp8 P V for rows that see enough keys): "
          "forward(q [B, Hq, N, d], k, v [B, Hkv, N, d], causal) -> o (fp16)",
          py::arg("q"), py::arg("k"), py::arg("v"), py::arg("causal"));
    m.def("forward_with_stats", &forward_with_stats,
          "forward, plus int32 [tiles skipped, rows that failed the overflow check, blocks]; "
          "skip=True skips key tiles that provably contribute nothing (an extra pass over K)",
          py::arg("q"), py::arg("k"), py::arg("v"), py::arg("causal"), py::arg("skip") = false,
          py::arg("fp8_pv_min_keys") = kFp8PvMinKeys);
    // v15: the default threshold of fp8 P V (top of the file).
    m.attr("FP8_PV_MIN_KEYS") = kFp8PvMinKeys;
    m.def("decode", &decode,
          "v16_ppend decode, fp8 e4m3: decode(q [B, Hq, d] or [B, Hq, Nq, d], k_cache, v_cache [pages, page_size, "
          "Hkv, d], block_table [B, max_pages] int32, seq_lens [B] int32, num_splits (0: automatic), k_scale, v_scale, "
          "q_scale) -> o (fp16)",
          py::arg("q"), py::arg("k_cache"), py::arg("v_cache"), py::arg("block_table"), py::arg("seq_lens"),
          py::arg("num_splits") = 0, py::arg("k_scale") = 1.0, py::arg("v_scale") = 1.0, py::arg("q_scale") = 1.0);
}
