# CUDA & kernels (Training lessons 05–11): review and rewrite

Date: 2026-11-24. File changed: `llm-inference-course.html`. The original is kept as
`llm-inference-course.before-cuda-rewrite.html`. To revert, copy it back over the course file.

## Why the section was hard

The same six problems showed up in all seven lessons (the per-lesson reviews below quote examples):

1. **Density.** Most sentences carried 2–4 facts, a measured number and a bracketed caveat. Across the seven
   lessons, 171 visible sentences were over 30 words.
2. **Advanced before basic.** Generation-specific detail (clusters, DSMEM, Volta scheduling, tcgen05, TMEM, PTX
   names) sat in the main path right after a concept was introduced.
3. **Jargon before definition.** TMA, mbarrier, GPC, SASS, warpgroup, epilogue and others appeared undefined, or
   were defined only in hover tooltips.
4. **Evidence interrupted explanation.** Measured figures were woven into the sentences meant to build intuition.
5. **Rules before reasons.** Formulas and API steps came before the problem they solve.
6. **No map.** Each lesson had about 20 concepts and nothing showing how they connect.

## What changed

- **A map of the whole section** at the top of Lesson 05. It covers the one idea behind the section (compute is
  cheap, bytes are not), what each lesson answers in one line, and how to read the section.
- **A "Start here" box in every lesson.** It gives the big idea, how the lesson is built, the questions you will be
  able to answer, and the terms the lesson assumes.
- **An "In short" line at the top of all 59 sections.** It states the section's takeaway in plain words.
- **A plain-language rewrite of the visible text.**
  - The mechanism comes first, then the name.
  - Every term is defined where it first appears.
  - There are tiny worked examples before formulas, and an "In words" reading after each formula.
  - Long sentences in the visible text went from 171 to 1, and that one is a row of widget checkbox labels.
- **99 collapsible "Going deeper" blocks.** They hold the exact measurements, generation history, API and PTX
  detail, and edge cases. Recap links that point inside one open it automatically.
- **A "Short answer" line on each of the 56 interview model answers.** It is the 15-second version, so you lead
  with the answer.
- **Nothing was deleted.** A checker confirmed that every number, every `<code>` term, link, id, figure, code block
  and interactive widget of the original is still in the lesson. All 7 lessons render with zero JS errors.
- **The visible text is about 30% longer** (44k → 57k words). That is because it now defines its terms and works
  examples. The fast path is the section map, then each lesson's Start-here box and In-short lines, then its recap.

## Technical errors found and fixed

- **L05:** the coalescing caption said the stride sweep used 64 MiB. It uses 512 MiB (`coalesce.cu`); 64 MiB is the
  vector-width test.
- **L05:** the 22 ms "pageable copy blocks the host" figure is mostly waiting for a busy stream (`streams.cu`), not
  copy time. This is now clarified.
- **L06:** "one thread keeps the tensor core busy" said this of `wgmma`. Hopper's `wgmma` is issued by a whole
  warpgroup; only Blackwell's `tcgen05.mma` is issued by one thread.
- **L06:** the Triton register drop (232 → 160 → 146 on sm_89/90/100) was credited to Tensor Memory. Most of it
  happens on Hopper, which has no TMEM: `wgmma` reads its input tiles from shared memory.
- **L07:** "settles near 1.4 GHz, so the ceiling is 1,439 TFLOP/s" does not add up. 148 × 8,192 × 1.4 GHz =
  1.70 PFLOP/s, and 1,439 is about 85% of that.
- **L07:** the B11 answer implied that TF32 and FP16 run at the FP8 rate.
- **L08:** FA4's lazy rescaling threshold read "the max jumps by more than 2⁸". It is a rise of 8 in log₂ units,
  which is a factor of 2⁸ in the exponentials.
- **L09:** three fixes:
  - Norm-chain caption: kernel 9 reads n, not y, and the 42 B includes the residual add (the norm alone is 36 B).
  - "800" and "about 850" optimizer tensors are unified.
  - Lesson 15's figures are estimates, not measurements.
- **L10:** three fixes:
  - The recap's "lowest rung" contradicted the ladder.
  - "A *perfect* hand kernel at 90%" was self-contradictory: a perfect kernel saves about 13 ms, not 7.
  - The `BLOCK` constexpr and power-of-two reasons are separated.
- **L11:** four fixes:
  - The step-saving example used Lesson 15's ceiling-rate GEMM time as measured time. The gain is about 5.4%, not
    4.5%.
  - The Speed-of-Light rule table had overlapping rows in the wrong order. It is now fixed against the installed
    `SpeedOfLight.py`.
  - Parentheses were missing in the B18 formula.
  - It now says where the stall data comes from: counters, not sampling.

## In your hands-on code (not changed, please check)

- `Training/T09_fusion/kolibri_ledger.py` and `test_t09_ledger.py` count 7 eager kernels per HF RMSNorm. It is 8:
  `+ eps` and `rsqrt` are separate launches. That gives 90 launches per sliding-window layer, not 84, and the L09
  widget shows 84 too. Bytes and times are unaffected.
- `Training/T06_occupancy`: the L06 caption says the calculator matched the CUDA API on "294 configurations", but
  the JS comment says "111/111 + 330/330". Running `test_t06_occupancy.py` on the GPU would show the current count.

## Flagged "to verify" (left unchanged; details in the per-lesson sections)

- **HBM latency is quoted differently across lessons.** L03 gives about 470 cycles (A100/H800). L06 gives about 650
  cycles (Hopper, 374 ns) and 600 ns (B200, second-hand). L05 assumes 0.5 µs. The section map now states the range,
  0.3–0.6 µs.
- **L05:** "99 ms vs 1.5 ms (68×)" is 66× from the rounded numbers. FA4 determinism "75% / 85–90%" and "CUDA Tile C++
  (13.3)" were not checked against a source.
- **L07:** not checked against a source:
  - Hazy Research's "quarter rate" for 64×64×64 tiles.
  - L2 ≈ 21 TB/s.
  - Tri Dao's 7–15%.
  - Whether PyTorch's 1.42–2.62× grouped-GEMM speedup is end-to-end or kernel-level.
- **L08:**
  - FA4's warp-role list accounts for 15 of its 16 warps.
  - The LPT +4–8% / +7–14% provenance.
  - Post-cutoff version facts: PyTorch 2.13/2.14 SDPA order, cuDNN versions, flash-attn-4 4.0.0b38, DASH 37.9%.
- **L09:** three claims:
  - Lesson 25's "≈ 88 B/param foreach" uses the theoretical 432 GB/s. At the achieved 388 GB/s it is about 79 B.
  - Inductor combo kernels "since 2.10".
  - Liger FLCE gradient work under `no_grad`.
- **L10:** the `triton.autotune` arguments allowed under torch.compile, and the `do_bench` default `return_mode`.
- **L11:** the Compute Triage guide claims (nsys vs ncu durations differ by about 2×, and similar).
- **Outside this section:**
  - L01–02 use an "illustrative" 2,048-token CE chunk, while L09 derives 1,024 from Liger's rule.
  - Interview question B16 is answered in both L06 and L11.

---

# Per-lesson reviews


## Lesson 05 review: The CUDA programming model

### Why it was hard (top reasons, each with a short quoted example from the original)

1. **Advanced before basic in the very first section.** Two paragraphs after the grid/block/warp idea, the
   reader meets clusters, GPCs, DSMEM latencies, TMA multicast and Volta's program counters:
   "A cluster's CTAs are scheduled at the same time on SMs of one GPC, and `cg::this_cluster().map_shared_rank(ptr, r)`
   turns a shared-memory pointer into one that addresses CTA r's shared memory." The entry point of the whole
   CUDA section asked for Hopper/Blackwell details before the reader could launch a kernel.
2. **Measured numbers woven into explanatory sentences.** Nearly every rule carried its benchmark:
   "When enough warps are resident, scalar and vector loads reach similar bandwidth (374 vs 388 GB/s here)...
   With 4 warps per SM, scalar loads reached 172 GB/s, float2 298 and float4 378." The intuition (Little's law)
   arrived only at the end of the paragraph.
3. **Too many concepts with no map.** About 20 ideas (divergence, coalescing, alignment, vector loads, Little's
   law, banks, swizzling, shuffles, reductions, scans, atomics, determinism, 7 barrier scopes, mbarriers, fences,
   grid sync, streams, events, pinned memory, unified memory), and the lede listed five failure modes in one
   40-word sentence. Nothing told the reader how they group.
4. **The synchronisation section started with its densest object.** It opened with a 7-row table mixing PTX
   (`bar.sync id, n`), mbarrier transaction counts and cluster rules, before saying why threads ever wait.
   mbarriers were explained in PTX terms: "A producer thread announces "expect 32 KiB" (`mbarrier.expect_tx`)...
   then its phase bit flips and waiters (`mbarrier.try_wait.parity`) proceed."
5. **Jargon before (or without) definition.** GPC, TMA, CUTLASS, CUB, Cooperative Groups, warpgroup, PTX,
   LDG.E.128/SASS, HMM, ATS, "occupancy", "wave", "resident", "persistent kernel", and even `__syncthreads()` (used
   in the divergence trap, explained four sections later) appeared undefined in the main text.
6. **Long, multi-fact sentences.** 30 visible sentences over 30 words, e.g. the 60-word "Worse, a "step" in
   which the GPU scales the buffer and the CPU then peeks at one float per 64 KiB, the kind of thing a logging
   line or a debug check does, took 99 ms instead of 1.5 ms (68×), because..."

### What changed

- **Structure.** New 3-sentence lede (the old list of failure modes moved into the map). Start-here box (~230
  words): big idea, a four-part map (threads organised and run 1–2; touching memory 3–4; cooperating 5–7; the CPU
  feeding the GPU 8–9), four questions, six assumed words from Foundations only (SM, shared memory, HBM/L2,
  latency/bandwidth, bf16, Kolibri-1). Headings numbered 1–9 (ids and key terms unchanged; section 1 gained
  "grids, blocks and warps"). Every teaching section opens with an "In short" line. The analogy now also maps
  atomics and the CPU. 15 `details.more` blocks; the one `.deep` box (old→new table) is now a `details.more`.
- **Section 1** rebuilt around "write one thread, launch thousands": kernel, what the two launch numbers mean, the
  built-in variables, the global index with a numeric example (thread 3 of block 2 → 515), warps and lanes, then
  the three rules as a list (spec Example A). Clusters/DSMEM/GPC and Volta's independent thread scheduling now get
  one plain sentence each in Layer 1; their full paragraphs are in a Going-deeper block. The RMSNorm example has a
  goal, defines a wave, shows 320/32 = 10, and ends with a takeaway.
- **Section 2**: SIMT → "what happens at a split branch" → active mask → name "divergence"; the machine is named
  at its first measurement; `__syncthreads()` and "barrier" are defined inside the trap box.
- **Section 3** follows spec Example B (sectors first, two concrete cases), a plain reading of the formula with a
  stride-2 example, strides with their fixes, misalignment, vector loads through occupancy and Little's law
  (both defined inline), TMA defined in the bytes-in-flight takeaway; SASS names and the full bandwidth list moved
  to Going deeper.
- **Section 4**: why 32 banks, a concrete word→bank mapping, a plain reading of the gcd formula, the transpose as
  the worked case, the rule "conflicts matter only when shared memory is the bottleneck", a concrete XOR-swizzle
  example, three reasons as a list; microbenchmark ratios, Ada's half-rate caveat and TMA swizzle modes moved to
  Going deeper.
- **Section 5**: why shuffles (registers instead of shared memory + barrier), the mask rule tied back to Volta,
  the warp sum walked through step by step, ballot/popc explained with a three-lane example, stream compaction
  defined, scans split into warp/block/device; compiler auto-aggregation moved to Going deeper.
- **Section 6**: "one tally sheet" picture, "aggregate first" stated as the fix, a concrete fp32
  non-associativity example (10⁸ + 1 rounds back to 10⁸); extra run-to-run counts and the FA2/FA4 numbers moved
  to Going deeper.
- **Section 7 (most rewritten)**: built up from "why wait at all" → `__syncthreads()` (the everyday case) →
  `__syncwarp` → the ladder table (PTX defined just before it) → named barriers (producer/consumer, FA3
  ping-pong, warpgroup defined) → mbarriers in plain words ("a counter of expected arrivals that also counts bytes
  that have landed", full/empty pairs) → fences ("not a barrier: it fixes an order, waits for nobody", one per
  scope as a list) → grid sync with the co-residency deadlock spelled out. PTX detail (expect_tx, phase/parity,
  tcgen05.commit), release/acquire atomics and the grid-sync measurements are in Going-deeper blocks.
- **Section 8/9**: host/device and "the host's job is to keep the queue full" first; stream, event, blocking
  stream, DMA, page-locked memory defined; hidden syncs as a list; page-fault steps as a list; exact timings, the
  PyTorch flag check and HMM/ATS moved to Going deeper.
- **Drill**: a 1–2 sentence "Short answer" added to all 10 model answers; long enumerations (B3 fixes, B5
  reasons, B7 overlap recipe, B8 scopes, B10 options, B19 reasons, R13 reduction steps and tests) are now lists.
  No fact removed; ids, summaries and qids unchanged.
- **Recap**: each point is two plain sentences with at most one number; all 26 links kept. "Words to know" keeps
  all 16 entries (bank conflict and swizzling sharpened) and adds 15: kernel, grid, lane, thread-block cluster,
  warp-uniform, predication, sector, TMA, prefix sum, barrier, memory fence, cooperative launch, event, legacy
  default stream, page fault.
- **JS-side text**: one player caption "local GPU" → "laptop GPU"; CU_BAR code caption "local Ada GPU" → "laptop
  GPU (Ada)". Nothing else in the JS touched.

### Technical issues

- [fixed] Coalescing figure caption said the stride patterns were measured on "64 MiB". In
  `Training/T05_cuda/coalesce.cu` the stride and offset sweeps read a 512 MiB span (`span = 1 << 27` floats);
  64 MiB is the size of the separate float/float2/float4 copy test. Caption now says "the strided reads sweep a
  512 MiB span".
- [fixed, clarification] "scalar and vector loads reach similar bandwidth (374 vs 388 GB/s)" sat next to
  "stride 1: 417 GB/s" with no explanation. coalesce.cu measures 374/388/172/298/378 with a *copy* kernel
  (read + write, 64 MiB) and the stride sweep with a read-only kernel; the Going-deeper text now says so.
- [fixed, clarification] "from pageable memory the host was blocked for 22 ms" read like a copy time. In
  streams.cu the 16 MiB copy is issued while the stream is still busy with a long spin kernel; a pinned call
  returns at once, a pageable one may wait for the stream first. A 16 MiB copy at 10.5 GB/s takes only ~1.6 ms,
  so the 22 ms is host time lost waiting. Going-deeper text explains this.
- [to verify] "took 99 ms instead of 1.5 ms (68×)": 99 / 1.5 = 66×. unified.cu prints only the two medians, so
  68× presumably comes from unrounded values; left unchanged.
- [to verify] FA4 deterministic mode "up to about 75% (paper) / 85–90% (blog)" and "CUDA Tile C++ (13.3)":
  not checked against a source; left unchanged (both in Layer 2).
- Checked and correct: RMSNorm launch (5,120 B rows, 10 vectors per lane, 6,144 CTAs, 5.2 waves, 503 MB, 63 µs);
  bytes in flight (4 MB, 27 KB/SM, 3.3 loads, 13 float4 loads); 35 TB/s and 1.1 TB/s shared-memory figures (same
  1.856 GHz clock as Lesson 03); 294,912 assignments, 768 and 6,144 rows per expert; checkpoint 0.63 TB (matches
  Lesson 02) / 768 = 820 MB, 13 ms at 64 GB/s; 197 KB token batch; gcd examples; nanoGPT 100,514-byte row; Kolibri
  rows as 128-byte multiples; 190× atomic contention; 55× managed read, 5.5 and 21.8 GB/s; 125× PCIe vs HBM; 2.7×
  swizzle; 4% transpose loss; ceil(148/48) = 4 dQ copies; 348 and 1,184 co-resident blocks; the streams model is
  within 6% of all four measured times (recomputed 14.0 / 9.4 / 18.1 / 13.4 ms vs 14.17 / 9.47 / 17.18 / 13.25).
  All measured values match `Training/T05_cuda/README.md`.

### Cross-lesson notes

- Lesson 03 already introduces warp, CTA, cluster, DSMEM, GPC, TMA and Little's law; Lesson 05 now re-defines
  them inline in plain words, since it is the entry point of the CUDA section. Lessons 06–11 can rely on Lesson 05
  for: kernel, grid, lane, warp-uniform, predication, sector, coalescing, bank conflict, swizzle, shuffle, prefix
  sum, barrier, named barrier, mbarrier ("a counter of expected arrivals that also counts bytes that have
  landed"), memory fence, cooperative launch, stream, event, pinned memory, PTX (one-line definition), CUTLASS,
  CUB, Cooperative Groups, warpgroup.
- Lesson 05 defines occupancy ("share of an SM's warp slots in use") and wave ("the set of CTAs the whole GPU
  holds at once") only briefly and points to Lesson 06; Lesson 06 should use the same wording and go deeper.
- Lesson 07 should reuse Lesson 05's plain mbarrier wording and give the PTX (expect_tx, phase/parity) there.
- Unit label: Lesson 03's table writes shared memory as "≤ 227 KB" (with a note that NVIDIA's KB are KiB);
  Lesson 05 writes "227 KiB". Same quantity, different label.
- Lesson 05's headings are now numbered 1–9, like Lessons 08 and 09; the orchestrator's section map can refer to
  them by number.

### Final checker line

```
visible words 6312 -> 8460 | collapsed words (details) 2093 -> 3873 | details.more blocks 15 | .deep boxes left 0
visible sentences: avg 15.5 -> 12.9 words | >30 words: 30 -> 0
PASS (no blocking errors)
```
(No WARN lines: no lost numbers, no lost code tokens, one Start-here box, an "In short" line on every teaching
section.)

## Lesson 06 review: Occupancy & latency hiding

### Why it was hard (top reasons, each with a short quoted example from the original)

1. **No spine.** The lede lists four separate topics ("how many warps fit on an SM (occupancy), why the fastest
   kernels deliberately run with few of them, how to tell a latency-bound kernel from a bandwidth-bound or
   compute-bound one, and how to get a plain elementwise kernel to 90% of HBM bandwidth"). The idea that ties
   them together (bytes in flight = bandwidth × latency) only appears in section 3. Launch overhead and waves
   read as unrelated topics instead of "the other two ways an SM sits idle".
2. **Advanced before basic.** Section 2 opens with allocation granularity and a nested-floor formula before any
   simple case: "They are split into 4 pools of 16,384 (one per sub-partition) and handed out per warp in chunks
   of 256. So 37 registers per thread are allocated as 40", then
   "⌊4·⌊16,384 / R<sub>w</sub>⌋ / W<sub>b</sub>⌋".
3. **Density: several facts, a measurement and a caveat per sentence.** "An HBM load about 650 cycles unloaded on
   Hopper (374 ns at 1.75 GHz), and on B200 about 600 ns has been reported (second-hand, treat as approximate),
   which is 850–1,200 cycles depending on the clock." The "Remedies" sentence of section 7 is 113 words long.
4. **Jargon before definition.** The first figure caption uses TLP and ILP before they are defined; CTA, TMA,
   wgmma, tcgen05.mma, setmaxnreg, Long Scoreboard, LG Throttle, ptxas and local memory appear without a plain
   definition ("wgmma (Hopper) and tcgen05.mma (Blackwell) run in the background").
5. **Evidence interrupts explanation.** The low-occupancy argument is followed by a paragraph of five kernels'
   register budgets ("FlashAttention-4 on B200 launches 512 threads, one CTA per SM (25%), then uses setmaxnreg
   to give the softmax warpgroups 192 registers each, the correction warpgroup 80 and the rest 48…"), and the
   launch-overhead section puts a seven-row measurement table in the main path.
6. **Enumerations written as run-on prose.** "Fixes, roughly in order: (1) … (2) … (3) … (4) …"; the ncu
   thresholds paragraph; the hands-on sentence listing what the tests check.

### What changed

- **One spine, stated and revisited.** New lede: "SMs sit idle for three reasons" (memory, launches, half-empty
  waves). Start-here box gives the spine (bytes in flight = bandwidth × latency, from many warps or many loads per
  warp). The analogy now maps all three idle reasons (148 kitchens: oven = memory latency, cooks = warps, pizzas =
  loads in flight, waiter = launch path, last trays = tail). The spine is named again at the end of §1, at the start
  of §2, in §3 ("Back to the spine" for low-occupancy GEMMs), in §4 (latency-bound = the idle SM of §1–3) and in §8
  (recipe steps 2–3). The In-short lines of §6 and §7 call them the second and third idle reasons.
- **Structure:** every teaching h3 has an In-short line; every worked example starts with "Goal:" and most end with a
  Takeaway; long enumerations became lists (fixes, remedies, ncu regimes, hands-on test list). No h3 moved or renamed.
- **§1:** latency ladder as a list; TLP and ILP defined before the figure (the caption used them undefined); the busy
  formula gets a plain reading and a plugged-in line; exact latency provenance moved to a Going-deeper block.
- **§2 (most rewritten):** a tiny case comes first (256 threads × 64 registers → 4 blocks, 50%), then the four
  limiters in plain form. The worked examples were redone with simple per-block arithmetic. Register granularity
  (4 pools, 256-register chunks, 37 → 40), the exact `cuda_occupancy.h` formula (#t06-occ-formula) and the original
  per-warp arithmetic moved into one Going-deeper block. That block also gains a new illustrative case where
  granularity changes the answer (33 registers: naive 7 blocks, really 6). Added a code lead-in explaining
  `__launch_bounds__` / `__maxnreg__`; the causes of a theoretical/achieved gap became a list.
- **§3:** conveyor-belt picture before Little's law. Running Little's law backwards (265 ns) is now a visible teaching
  paragraph. The SemiAnalysis 1.3 µs derivation went to Going deeper, and the `.deep` box became a `details.more`.
  TMA and MMA are defined; FA3/FA4/CUTLASS/Triton register budgets went to Going deeper; the key box is a checklist.
- **§4:** the three regimes as a list; Speed of Light and stall reasons defined. NVIDIA's thresholds, the other
  stall names (plain definitions added) and the tcgen05 trap moved to Going deeper. The "ncu cannot see launch gaps"
  blind spot stays visible.
- **§5:** PTX → SASS as a two-step list with plain definitions; "why ship PTX" moved to Going deeper; spill defined
  plainly first; fixes as a numbered list; the trap now says *why* dynamic indexing forces local memory.
- **§6:** the two exposure cases as a list; the formula gets a reading and a plugged example (40% busy). The
  measurement table moved to Going deeper, with one visible summary sentence. The Kolibri step 4 is a nested list.
- **§7:** tiny example first (150 tiles on 148 SMs → 51%); Stream-K and split-K defined; the 113-word Remedies
  sentence became a list.
- **§8:** recipe items split; vector loads tied back to bytes in flight. Micro-optimisation version details (PTX 8.6,
  CC 8.0+, sm_100a, FP64 ratios, `__frcp_rn`) moved to Going deeper; the main idea of each stays visible.
- **Drill:** a Short answer in all 8 answers; long enumerations became lists; no facts removed; ids, summaries and
  qids untouched.
- **Recap:** 9 points rewritten (≤ 2 sentences, ≤ 1 number each), every href kept. Words to know uses British
  spelling, and 7 terms were added: eligible warp, TLP, TMA, register spill, launch overhead, tile quantisation,
  Stream-K/split-K.
- **JS:** only `WS_LABELS` and `LO_LABELS` text lightly simplified (same `${…}`, quoting, lengths). Verified by
  script: everything outside the html and those two arrays is byte-identical, and the multiset of `${…}`
  expressions is unchanged.
- Visible words grew 6,844 → 8,628 (definitions, tiny examples, Goal/Takeaway lines, Start-here), while ~1,400 words
  of evidence moved to Layer 2 (collapsed 1,509 → 2,935). The largest h3 section (§8 with drill and hands-on) is
  ~18,500 characters of text, under the chat cap.

### Technical issues

- [fixed] "`wgmma` (Hopper) and `tcgen05.mma` (Blackwell) run in the background; one thread keeps the tensor core
  busy" → `wgmma` is a warpgroup-level instruction (all 4 warps issue it); only `tcgen05.mma` is issued by a single
  thread. Now: "A few warps keep the tensor core busy; on Blackwell, a single thread can", with the detail in Going
  deeper. Evidence: PTX ISA (`wgmma.mma_async` is warpgroup-wide); the lesson's own §4 note that `tcgen05.mma` is
  single-thread.
- [fixed] Words to know used American spelling ("Warp specialization", "Wave quantization"), unlike the rest of the
  course → specialisation, quantisation.
- [fixed, clarification] Formula note "a 4-cycle FMA latency needs 4 independent FMAs in flight". That is right by
  Little's law (4 cycles × 1 FMA/cycle). But plugging w = 1, L = 4 into the lesson's own busy formula gives 5 warps,
  so the note now says it follows from Little's law.
- [verified] Recomputed every derived number; all correct:
  - occupancy examples, also run through the lesson's `occ6`: 64 regs → 4 blocks; 72 → 3; 63 → 4; 113/114 KiB → 2/1;
    75 KiB → 3; FA4-like → 1; 1,024 × 72 fails; 37 regs × 1,024 → 1 block on B200 and on Ada;
  - Little's law: 4.8 MB, 32,432 B/SM, 8,108 threads, 2.02 TB/s, 2,027 threads, 1.35 µs; H100 1.25 MB / 9.5 KB;
    54 vs 25.4 GB/s per SM;
  - 29.7 KB / 112 GB/s = 265 ns;
  - Kolibri Q projection 1.546 TFLOP, 887 MB, 1,743 FLOP/B, 1.07 ms; RMSNorm 503 MB, 63/70 µs;
  - all six wave-table rows and Stream-K 99.8%; down-projection intensity 399 FLOP/B at M = 6,144, 427 as M → ∞,
    matching "400–430";
  - SwiGLU 906 MB, 113/126 µs, 4.2 µs per instruction, ~30 instructions/element, 60 µs of MUFU;
  - launch player 52 / 31.5 / 8 / 414 / 540 µs; Kolibri launches 18.75 ms = 0.63%;
  - scheduler simulation 13 / 52 / 100 / 92%, and 5 warps at ILP 4 = 100%.
- [to verify] Triton tile "232 / 160 / 146 registers on sm_89 / 90 / 100: on Blackwell the accumulator moved into
  Tensor Memory". Most of the drop is sm_89 → sm_90, where wgmma reads operands from shared memory. Hopper → Blackwell
  is only 160 → 146, probably because the epilogue loads the accumulator from TMEM back into registers. The TMEM
  statement is true; as the explanation of the counts it is incomplete. Kept as is, in Layer 2.
- [to verify] The calculator caption says the Python port matched the CUDA API on 294 configurations. The JS comment
  above `occ6` says "111/111 + 330/330". One of them is stale.
- [to verify, minor] "fused kernel ran 55–67× faster than even the graph": 80 × 1.16 µs = 92.8 µs ÷ 1.4–1.7 µs =
  55–66×. 67× needs a fused time ≤ 1.385 µs, which is plausible only through rounding.
- [to verify, minor] "At 8% occupancy, adding warps or bytes per thread made the copy 3.4× faster". Bytes give 3.4×
  (112 → 383), warps up to 3.6× (112 → 400).
- [to verify] Hopper HBM latency "about 650 cycles unloaded (374 ns at 1.75 GHz)". See the cross-lesson note: Lesson
  03 gives ~470 cycles.

### Cross-lesson notes (inconsistencies with other lessons, terms other lessons must define)

- **HBM latency, three values for one quantity:**
  - L06 uses 374 ns ≈ 650 cycles (Hopper, unloaded) and 600 ns on B200.
  - L03 says "about 470 cycles on both A100 and H800" and gives a 273–374 ns unloaded range.
  - L05's bytes-in-flight example assumes 0.5 µs (27 KB/SM), where L06 uses 600 ns (32.4 KB/SM).

  Each value is defensible. Suggest one shared sentence, e.g. "measured values span about 0.3–0.6 µs unloaded; these
  lessons use 0.5–0.6 µs".
- **GPT-2 vocabulary padding:** L05 quotes nanoGPT's "about 25%" end to end; L06 quotes a local 1.36× for the LM-head
  GEMMs alone. The scopes differ, so it is not a contradiction, but one clause would prevent confusion.
- **Terms L06 assumes from L05**, via the Start-here box: warp, block, registers, shared memory, coalescing, vector
  (16-byte) loads, Little's law. L05 must define all of them; L06 re-explains Little's law at first use anyway.
- **Terms L06 defines only briefly; L07 owns them:** TMA, MMA, wgmma / tcgen05.mma, warpgroup, setmaxnreg, Tensor
  Memory.
- L06 links to #t13 (CUDA graphs), #t29 (Nsight Systems) and #t03-A10, all unchanged from the original.

### Final checker line

```
visible words 6844 -> 8628 | collapsed words (details) 1509 -> 2935 | details.more blocks 9 | .deep boxes left 0
visible sentences: avg 13.9 -> 12.1 words | >30 words: 26 -> 0
PASS (no blocking errors)
```

## Lesson 07 review: Tensor cores & fast GEMMs

### Why it was hard (top 3–6 reasons, each with a short quoted example from the original)

1. **No ladder, no map.** Eight sections and about forty new terms, but nothing says that TMA, swizzle, mbarriers,
   pipelines, warp specialisation, persistence and CTA pairs all answer one question: how do we keep the tensor
   core fed? The lede was a 57-word list: "This lesson takes a fast GEMM apart: what the tensor core instruction looks
   like on each GPU generation, how TMA and mbarriers feed it, why kernels are split into specialised warps, how
   tiles, waves and epilogues decide the last 30%, …".
2. **Advanced before basic.** Section 1 already needed sections 2 and 3: "The tensor core only executes fixed
   shapes: m16n8k16 per warp on Ampere, m64nNk16 per warpgroup on Hopper, m128nNk16 per CTA on Blackwell" and "BK
   follows the swizzle width" came before the tensor core or swizzling were introduced. The analogy ended on "(a CTA
   pair)" before CTA was defined.
3. **Jargon before definition.** TMA, mbarrier, descriptor, warpgroup, epilogue, GPC, DSMEM, K-major, UE8M0, MaxVio
   and "proxy fence" appeared undefined or only as hover tooltips. "Epilogue staging" was used in the ring formula
   (section 3), but the epilogue was only explained in sections 4 and 6.
4. **Evidence interrupts explanation.** Measurements from different sources and baselines were woven into the
   teaching paragraphs: "gau-nernst's persistent kernel reached 1,475.9 TFLOP/s, 98% of his cuBLAS baseline
   (1,506.7). Modular's CLC-persistent kernel reached 1,772.9 TFLOP/s, "100.6% of cuBLAS"…". The tile-order
   paragraph ended with three separate speedups (220 → 245, 640 → 660, 758 → 764).
5. **Rule before reason.** The arithmetic-intensity box (two formulas at once) came before any concrete picture of
   reuse. The full/empty mbarrier protocol was given as four API steps before the problem it solves (load latency
   versus compute time) was shown in numbers.
6. **Density.** Sentences routinely carried 3–4 facts: "Clusters are not free: they must fit in one GPC, and on a
   B200 the number of usable SMs drops from 148 (cluster of 2) to 132 (4), 120 (8) and 112 (16)." 32 visible
   sentences were over 30 words.

### What changed

- **Opening.** Lede cut to three plain sentences. New Start-here box (about 235 words): the big idea ("feeding the
  tensor core, not the math, is the bottleneck"), a three-part map (sections 1–3 ladder, 4–5 kernel organisation
  and Blackwell, 6–8 whole GEMM / MoE / cuBLAS), five questions and six assumed terms linked to Lessons 03, 05, 06.
  Analogy rewritten as one kitchen story (fast chef = tensor core, cold store = HBM, runner = TMA, counter = shared
  memory, counter spaces = stages, ticket helper = MMA thread, plating team = epilogue, two kitchens = CTA pair),
  called back in sections 3 and 4.
- **A ladder of tldrs.** Every section opens with one rung: (1) reuse via tiles, (2) bigger and more asynchronous
  MMAs, (3) feeding: TMA, swizzle, a ring of stages with mbarriers, (4) warp roles and persistent kernels,
  (5) Blackwell "what is new", clearly labelled generation-specific, (6) scheduling the whole GEMM, (7) MoE grouped
  GEMM, (8) cuBLAS heuristics.
- **Section 1 (most rewritten).** New "why reuse is everything" (naive 0.5 FLOP/B against the 281 ridge); a tiny
  128×128 example (32 KiB, 2.1 MFLOP, 64 FLOP/B) before the formula; a plain reading of both AI formulas; Kolibri
  shapes as a list; worked example with Goal and Takeaway; a new bridge explaining why a tile's 64–128 FLOP/B, below
  the ridge, needs L2 ("the gap the ladder fills"). Atom shapes, Hazy Research's measurement, Kolibri's width list,
  the FP8 borderline case and rung fine print moved to Going deeper.
- **Section 2.** Plain per-generation list (Ampere `mma.sync`, Hopper `wgmma`, Blackwell `tcgen05`) plus "why move
  the accumulator". The full generation table (with Volta) and the `.kind` table (storage bits, scale-factor path,
  K-major) moved to Going deeper. Sustained-vs-peak now its own paragraph (causality fixed, see below). Sparse trap
  now explains 2:4.
- **Section 3.** Three parts: a copy engine, a layout, a pipeline. TMA's job as a short list; the tensor-map field
  list to Going deeper. Swizzle gets a concrete 8-chunk XOR example. Multicast in plain words (cluster defined);
  ctaMask, GPC and usable-SM counts to Going deeper. The pipeline is motivated with numbers (512 clocks of math vs
  about 1,100 clocks of latency, idle two thirds of the time) before full/empty barriers; the four steps are an
  ordered list; the phase bit and CUTLASS names went to Going deeper. Ring worked example has Goal and Takeaway.
- **Section 4.** Epilogue defined where first needed. Hopper's register budget and FA3's ping-pong gain to Going
  deeper. Persistent-kernel benefits as a list; static vs dynamic scheduling explained; CLC mechanism stated
  visibly; the try_cancel API and the four measurement sources to Going deeper.
- **Section 5.** Labelled Blackwell-only. The checklist is in plain words; every `tcgen05.*` instruction name and
  the fine print moved to Going deeper. The asymmetric-scaling formula is read in words with one plugged-in tile.
  The old `.deep` box became a `details.more`. gau-nernst's ladder is shown visibly as per-step gains (×2.7, +35%,
  +29%, +8%, +13%), with the exact TFLOP/s in Going deeper. A one-line intro tells the reader the PTX listing is a
  sketch to recognise.
- **Section 6.** Wave formula read in words; split-K example as a list; stream-K paper statistics and CUTLASS's
  hybrid rule to Going deeper; tile order explained (shared panels) before the bandwidth arithmetic, with the extra
  tile-order measurements in Going deeper; the laptop benchmark table and cuBLAS kernel name to Going deeper, the
  insight ("Triton matches cuBLAS on Ada; Hopper/Blackwell need TMA, warp specialisation, persistence") kept
  visible. "The last 30%" from the old lede now introduces this section.
- **Section 7.** MaxVio defined; a prefix-sum mini example (3 + 5 tiles); CUTLASS's search, descriptor publishing,
  PyTorch-blog numbers and who-pads-how-much to Going deeper; the sync fix as three steps.
- **Section 8.** The heuristic explained in two short paragraphs; the full list of heuristic inputs and the
  measurement table to Going deeper; framework inputs as a sub-list; cross-version algorithm storage to Going deeper.
- **Drill.** A "Short answer" added to all seven model answers; long sentences split; enumerations turned into
  lists in B15, C3 and C21. No fact removed; summaries and ids unchanged.
- **Recap.** Ten plain points (old point 9 split in two), at most one number each, every href kept. Eight terms added
  to "Words to know" (warpgroup, TMA, swizzle, mbarrier, pipeline stage, CTA pair, grouped GEMM, cuBLASLt
  heuristic); American spellings there changed to British.
- **JS.** Player step captions (`PIPE_LABELS`) simplified, still 12 entries, backslash count unchanged. Code
  constants, code embeds, figures, controls, ids, `css`, `init`, `draw` untouched. Captions now open with what to
  look at.
- **Coordinator request.** TMEM, CTA pair (`cta_group::2`, 2-SM / 2-CTA MMA), Cluster Launch Control and TMA
  multicast are each defined in visible text where introduced (sections 1/5, 2/5, 4, 3). `id="t07-sync"` kept.
- **Size.** Visible words grew (7,354 → 8,939) because of the Start box, tldrs, plain definitions and Goal/Takeaway
  lines; about 2,400 words of evidence moved into 24 Going-deeper blocks.

### Technical issues

- [fixed] "Under a full matmul load the B200 hits its 1,000 W cap and settles near 1.4 GHz, **so** the measured
  sustained ceiling is 1,439 TFLOP/s" (peak-formula note) and B12's "runs at about 1.4 GHz at 1 kW, **so** expect
  ~1.44 PF". The causal "so" is arithmetically loose: 148 × 8,192 × 1.4 GHz = 1.70 PFLOP/s, so 1,439 is about 85%
  of the clock-limited peak. Rewritten as two separate facts; the arithmetic is now in a Going-deeper block.
- [fixed] B11 "TF32, FP16/BF16, INT8, and unscaled FP8/FP6/FP4 (all at the FP8 rate, 4.5 PF)" could be read as TF32
  and FP16 running at the FP8 rate. Reworded so the FP8 rate applies only to the unscaled FP8/FP6/FP4 kinds (the
  `.kind` table gives 4,096 / 8,192 / 16,384 FLOP/clk/SM for tf32 / f16 / f8f6f4).
- [fixed] TMEM squeeze: "Two such accumulators need 524 columns" now shows 2 × 256 + 12 (scales counted once),
  matching the lesson's own model (`tmemDouble = 2·bn + scaleCols`).
- [checked, unchanged] Every worked example and derived number recomputed: query projection 1.55 TFLOP, AI 1,743,
  1.07 ms; ridges 281/180 (BF16), 563/348 (FP8); expert down AI 399, bound 427, FP8 448; 48 experts 2.32 TFLOP ≈
  1.6 / 1.9 ms; tile AI 32/64/85/128; ring 32 KiB, 512 clocks, 1,114 clocks, 4 stages, 144 KiB, max 6; H100 48 KiB /
  1,024 clocks; t_SMEM/t_MMA 1.50/1.00/0.75, pair 0.75/0.50, Hopper factor 32; waves 240 → 81%, 11,520 → 99.8%;
  split-K 16 tiles → 22%, 64 → 86%, 33.6 MB ≈ 4 µs; SwiGLU 604 MB / 1.51 GB / 1.21 GB / 0.151 ms / 14%; padding
  half-tile 1.04 / 2.08 / 8.3 / 16.7% against measured 1.0 / 2.1 / 8.5 / 17.8%; MaxVio 8,049 and 20,828 rows;
  register budget 64,512; 512× instruction ratio. I ran the lesson's `gemmModel` and grouped scheduler: explorer
  default 1,436.0 TFLOP/s, split-K 311.1 → 1,071.6, non-persistent epilogue bar 64.5%, schedule-figure 2.21 / 1.21 µs,
  grouped "one launch per expert" in the forward pass 78.6% efficient (so "more than 20%" lost holds).
- [checked] NVIDIA's wave-quantisation example (NVIDIA matrix-multiplication background guide): A100, 108 SMs,
  9 × 13 = 117 tiles, one full wave plus a 9-tile tail, "duration roughly doubles". Matches the lesson.
- [checked] Cursor's MXFP8 blog: "a 16,384x16,384x16,384 FP8 matrix multiplication drops from 3,200 TFLOP/s to 3,040
  TFLOP/s" because of TMEM capacity once scale factors share TMEM, and "2-CTA mode delivers about a 15~20% speedup".
  Matches. Two nuances, no change: Cursor phrases the cause as "only a single 256x32x256 tcgen05.mma at a time using
  just a 128x256 region of TMEM", which the lesson (and Lesson 03) paraphrase as "cannot double-buffer the
  accumulator"; and 3,200 TFLOP/s is above the course's FP8 sustained ceiling (MSMF 2,788) but below the FP8 burst
  figure (MAMF 3,350). Cursor itself reports about 2,750 TFLOP/s for MXFP8 with L2 clearing. Different
  methodology, not an error.
- [to verify] "Hazy Research measured a 64×64×64 GEMM at a quarter of the rate of 128×128×64" (kept, Layer 2). Not
  checked.
- [to verify] "L2 … about 21 TB/s measured": no source is given in the lesson.
- [to verify] "Tri Dao measured 7–15% from fusing SwiGLU into the GEMM on H100": no source cited.
- [to verify] PyTorch persistent Triton grouped GEMM "1.50× over a baseline … and 1.42–2.62× end-to-end over a
  for-loop": whether 1.42–2.62× is end-to-end or kernel-level was not re-checked against the PyTorch blog.

### Cross-lesson notes (inconsistencies with other lessons, terms other lessons must define)

- Done for the coordinator: TMEM (section 1 ladder, section 5 item 1), CTA pair / `cta_group::2` / 2-SM MMA
  (section 2 Blackwell bullet, section 5 item 3), CLC (section 4, two visible sentences on the mechanism) and TMA
  multicast (section 3) are defined in visible text. `id="t07-sync"` is kept. Lesson-level links into this lesson
  (`#t07`) are unaffected.
- Lesson 06 §7 "Waves and tails" overlaps this lesson's section 6, which now points to Lesson 06 for the idea of
  waves. Please check that L06's examples do not contradict L07's (NVIDIA's 117 tiles on 108 SMs; one Kolibri
  expert = 240 tiles → 81% on 74 pairs; 48 experts = 11,520 tiles → 99.8%).
- Lesson 03 gives the same 1.4 GHz / 1,439 TFLOP/s pair without a causal "so" (fine). If any lesson implies the
  clock drop alone explains 1,439, note 148 × 8,192 × 1.4 GHz = 1.70 PFLOP/s.
- Lesson 03's TMEM example ("512 + 12 > 512", Cursor 3,200 → 3,040) agrees with this lesson's Going-deeper box.
- Terms this lesson assumes: SM, memory ladder, arithmetic intensity and ridge (L03); warp, CTA (L05); Little's law
  (L06). It re-defines inline, in case L05/L06 change: bank conflict and swizzle (section 3), mbarrier (section 3,
  links L05), waves (section 6, links L06), warpgroup (section 2; also an L03 tooltip).
- Lesson 08 relies on the "16 exp2/clk" exponential-unit fact; still stated in section 5 (visible) and the B12
  answer.
- Recap "Words to know" now uses British spellings ("specialisation", "quantisation") like the body; other lessons'
  recap terms may still use American spellings.

### Final checker line (paste the "visible words…", "visible sentences…" and PASS lines)

```
visible words 7354 -> 8939 | collapsed words (details) 1589 -> 3984 | details.more blocks 24 | .deep boxes left 0
visible sentences: avg 14.0 -> 11.8 words | >30 words: 32 -> 0
PASS (no blocking errors)
```
(no WARN lines: no lost numbers or code tokens, every section has a tldr, backslash count unchanged)

## Lesson 08 review: FlashAttention end to end

### Why it was hard (top 3–6 reasons, each with a short quoted example from the original)

1. **The spine is never stated, so nine sections feel like nine topics.** The lede mixes the idea with
   version history and a measured share ("each version since (FA2, FA3, FA4) has re-fitted the same idea to the GPU
   of its day. On Kolibri-1, attention is about 27% of the training FLOPs at 16k tokens and 83% at 262k (derived from
   the official shapes, causal count)"). Nothing tells the reader that masks, SDPA dispatch and the 262k memory are
   all consequences of "never write the s × s matrix". There is no map of the lesson.
2. **Formula before example, for the conceptual crux.** Online softmax arrives as a three-line update formula
   ("ℓ_new = e^(m_old − m_new) · ℓ_old + Σ e^(s_k − m_new)") and a stability argument; the tiny numeric example comes
   only afterwards, and it never shows the output accumulator Õ, which the formula and the code both use.
3. **The backward pass is all formulas, no words.** "Given the upstream gradient dO, the chain rule gives, step by
   step:" is followed by four lines of algebra. What dP, dS and D *are*, and why P is recomputed instead of stored,
   is never said in plain words before the maths.
4. **Jargon and generation minutiae in the main path.** FA4's list puts PTX and register details in the first
   sentences a reader sees: "16 warps: two softmax warpgroups (one per Q tile, one thread per row, so the row max and
   sum need no shuffles), a correction warpgroup, and single warps for MMA issue, loads and the epilogue.
   setmaxnreg gives softmax 192 registers per thread, correction 80, the rest 48". Cody–Waite, tcgen05, M = 256 MMA,
   DSMEM, CuTe-DSL compile times, package beta numbers ("4.0.0b38, 4 November 2026") all sit in Layer 1.
5. **Evidence and provenance interrupt explanations.** e.g. SDPA: "A runtime check, check_prefer_cudnn_attention
   (present in the 2.13 binary; conditions as read in the main-branch source), moves cuDNN to the front when the cuDNN
   version is above 9.15…". The actual rules a user needs are never given as a short decision list.
6. **Very long sentences inside worked examples.** 36 visible sentences over 30 words, up to 55 ("The prologue (TMEM
   allocation, barrier setup, the first Q, K, V loads, each waiting ≈ 0.3–0.6 µs of HBM latency) and the epilogue
   (normalise, write O and LSE) are a significant fraction of that, unless …").

### What changed

- **Structure.** New Start-here box whose "big idea" is the spine (math is cheap, the s × s traffic is the problem,
  FlashAttention never writes it); a 3-part plan (idea / three GPU generations + backward / practice); 5 questions;
  5 grouped prerequisite reminders linking Lessons 01, 03, 05, 07. Lede cut to 3 sentences (the 27%/83% share moved
  to the box). An "In short" line opens all 9 sections. All h3s, ids, hrefs, figures, code embeds and JS untouched.
- **Section 2 (online softmax), most rewritten.** Order is now: the problem → a hand-worked row of 4 scores in two
  tiles of 2 (running max, running sum, one rescale; now also tracks Õ with values [1, 2, 3, 4] → O = 2.897; all
  numbers recomputed) → the general rule in words → the formula (with the example's numbers plugged in, L = 5.0722)
  → stability as a 4-point list → lazy rescaling. Hands-on skip counts and the FP8 threshold went to Going deeper.
- **Section 6 (backward), most rewritten.** Before any formula: what dO, dP and dS are; why P is recomputed (storing
  it brings back the s × s matrix; L rebuilds it exactly for one extra matmul); why D = dO·O removes the row-wide
  dependency. Atomics explained in words (many CTAs add into the same dQ rows; a plain read-add-write loses updates).
  Determinism: the price of each option is visible (memory, speed, 7 vs 5 matmuls), exact figures in Going deeper.
- **Sections 4–5 (FA2/FA3/FA4).** A "one line per version" list (A100 work split, H100 asynchrony + FP8, B200 new
  bottlenecks). FA2's four changes and FA3's two ideas as lists. Section 5 counts one 128 × 128 tile (1,024 vs 1,024
  cycles) before the ratio formula, which now has a plain reading. FA4's six answers in plain words; TMEM map, warp
  roles and register split, Cody–Waite/Horner details, 2-CTA mechanics, compile times, the backward cycle table, exact
  results and the package state moved to two Going-deeper blocks. The version table also moved to Going deeper.
- **Section 8 (SDPA).** Backends as a list plus a new 5-step decision list in Layer 1 (order, flash, efficient, math,
  deterministic mode), built only from rules already in the lesson. Context.h order, the cuDNN-preference rule and
  versions, `set_priority`, `can_use_flash_attention`, plug-in status → Going deeper.
- **Section 7 (masks).** Tile classes and the 5-tile derivation as lists; a visible 3-point summary of why SWA layers
  can be memory-/launch-bound, with the full worked example (id kept) wrapped in Going deeper; "What to fuse" as a
  list; perplexity studies, BlockMask timings, mask overheads and imbalance numbers → Going deeper.
- **Sections 1, 3, 9.** Lists for enumerations; worked examples start with "Goal:" and end with a takeaway; the FA1
  GPT-2 measurement, the I/O-bound assumptions and the lower bound → Going deeper (Layer 1 keeps "about 9× fewer bytes,
  almost 6× faster"); `.deep` box converted to `details.more` (plus FA1's loop-order note and why LPT helps).
- **Captions** now start with what to look at. **Drill:** a "Short answer" in all 10 answers; long sentences split;
  enumerations turned into lists; all facts kept. **Hands-on:** files and expected outputs listed, commands
  unchanged. **Recap:** ≤ 2 sentences and ≤ 1 number per point, every href kept; "Words to know" gets British
  spelling and 8 new core terms (online softmax, recomputation, asymmetric scaling, MUFU, lazy rescaling,
  deterministic mode, tile skipping, varlen/cu_seqlens).

### Technical issues

- [fixed] "Rescale O only when the max jumps by more than 2⁸" (Section 5, FA4 answer 4; drill B13 "(4) lazy
  rescaling only when the max jumps by more than 2⁸") → "when the max grows by more than 8 in log₂ units (a factor of
  2⁸)". Evidence: the threshold is on the max itself, in log₂ units: the lesson's own code (`thresh = tau *
  math.log(2)  # tau is in log2 units`, `TAU_E = 8*Math.LN2` = 5.545), its figure caption ("jumps by more than 8 in
  log₂ units (a factor of 256)") and its Section 2 text ("bounds each weight by 2⁸"). A jump of 256 in the max would
  be a different (wrong) rule.
- [verified, no change] Every derived number was recomputed with a script using the course's own HW/KOL constants
  and `trainFlopsPerToken`: attention share 26.6% / 82.6% of training FLOPs (16k / 262k); S = 3.87·10¹⁰ entries =
  77.3 GB; 309 GB = 38.7 ms; 9.9 TFLOP = 4.4 / 6.2 ms; 773 GB = 4.3× HBM; 9.4 MB and 8,192×; d/4 = 32 vs 281 (8.8×);
  FA bytes 1.318 GB → 235× and 7,508 FLOP/B; online-softmax example (1.3679, 0.0681, 1.0748; new Õ steps 1.7358,
  3.1134, O = 2.8966); ln-overflow thresholds 88.72 / 11.09; SWA: 630 / 8,256 tiles, 13.1× tiles, 16.2× pairs,
  505 keys, 12.41 MFLOP, 26,816 B, 463 FLOP/B, 80.2% useful, 0.61 / 0.76 TFLOP, 1.31 GB = 0.164 ms, 2.77 µs;
  per-SM ratios 0.5 / 1.0 / 2.0 / 0.5, tile cycles 1,024 / 1,024 / 768, backward 2,560 (+30% / +5%), register split
  256·192 + 128·80 + 128·48 = 65,536, TMEM 128 × 512 × 4 B = 256 KiB; 262k: 137 GB/head, 6.6 TB (36.7× HBM), 50 MB,
  131,072×, 512 MiB KV, 40 MiB, 351 GB (with LSE), 67 GB; FA2 grid 15% / 4.7 waves / 18,432 tiles; ⌈148/48⌉ = 4;
  separate-pass backward 7 / 5 matmuls = +40%.
- [verified] The highlighted lines of the backward code embed are D, dS and the dQ update (checked against `code()`'s
  line numbering), so the new caption "Highlighted: D, dS and the dQ update" is accurate.
- [to verify] FA4 warp roles: "16 warps: two softmax warpgroups, a correction warpgroup, and single warps for MMA issue,
  loads and the epilogue" accounts for 15 warps. The register split ("the rest 48", 128 threads) implies 4 such warps,
  so one warp is unaccounted for (probably an idle/spare warp in the sm100 forward kernel). Left unchanged.
- [to verify] Provenance of "+4–8% from LPT … +7–14% … (on H200)" attributed to the FA4 paper, a Blackwell paper.
  Plausible (the scheduler is shared with Hopper kernels) but worth a check.
- [to verify] Post-cutoff facts I could not check and left unchanged: PyTorch 2.13/2.14 SDPA order and cuDNN
  9.15/9.20/9.24 versions, `flash-attn-4` 4.0.0b38 (4 Nov 2026), DASH (ICLR 2026) 37.9%, FA4 blog "85–90%".

### Cross-lesson notes

- Ridge point: this lesson cites "Lesson 4" (`#t04`) for 281 FLOP/B, but the roofline/ridge is defined in Lesson 03
  (`#t03-roof-formula`). The `#t04` link was kept; the Start-here box points to Lesson 03.
- Consistent with Lesson 01: s_eff and GQA are defined there; L01's "FlashAttention backward = +0.5× forward,
  14·n_q·d_h·s_eff" matches this lesson's "backward = 2.5× forward".
- Lessons 05–07 must define what this lesson now only reminds: warp, CTA, shared memory (05); atomics and determinism
  (05, "Atomic operation" and "Deterministic mode" here should match); MUFU and `setmaxnreg` (06, which also quotes
  FA4's 192/80/48 split, consistent); tile, tensor core, MMA, TMA, warp specialisation, ping-pong, persistent kernels,
  TMEM, tcgen05, CTA pair / 2-CTA MMA (07). Distributed shared memory appears only in Layer 2 here.
- Lesson 09 is cited for "eager RMSNorm ~9× the bytes of a fused one, eager RoPE ~5×"; worth checking L09 still says so.
- Hardware numbers agree with the course: B200 148 SMs, 8 TB/s, 2.25 PF, 180 GB, 228 KiB SMEM, 126 MB L2; H100 989 TF;
  laptop GPU RTX 4080 Laptop (Ada, sm_89), now named at its first Layer-1 mention (Section 8).

### Final checker line

```
visible words 6809 -> 7719 | collapsed words (details) 2300 -> 4657 | details.more blocks 13 | .deep boxes left 0
visible sentences: avg 15.7 -> 12.0 words | >30 words: 36 -> 0
PASS (no blocking errors)
```
No WARN lines (no lost numbers, no lost `<code>` tokens, Start-here present, all 9 sections open with a tldr).
Visible words rose by ~900 because of the Start-here box, nine tldr lines, the extended online-softmax example and
the plain-words backward explanation; ~2,350 words moved into Going-deeper blocks.

## Lesson 09 review: Fusion, kernel by kernel

### Why it was hard (top 3–6 reasons, each with a short quoted example from the original)

1. **No tiny example before the big numbers.** The idea of a "pass" lived only in a formula note ("a *pass* =
   reading or writing one full tensor once. A chain of k unary elementwise ops moves 2k tensors unfused and 2
   fused"), and the first concrete example was already Kolibri-sized ("45.0 B × 125.8 M = 5.67 GB → 0.79 ms").
   The reader never counted the bytes of a two-op chain by hand.
2. **Ledger rows were never computed in front of the reader.** "The ledger lists each kernel … then estimates its
   time on a B200 as max(FLOPs ÷ matmul rate, bytes ÷ bandwidth)", then straight to "64.1 GB of HBM traffic, 84
   launches, 12.36 ms … of which 7.66 ms is memory-bound". Where one row's 18.3 GB / 2.5 ms came from was never
   shown, and the per-row numbers existed only inside a canvas.
3. **Numbers before the plain idea in the LM-head sections.** Section 5 opened with "6.29 billion … 12.6 GB … 25.2
   GB … 12 bytes per logit … 63–75 GB … ~42 B per logit: ≈ 264 GB" before saying in words why logits are
   tokens × vocabulary, why storing them hurts, or what chunking is.
4. **Evidence woven into the explanation.** "On the local RTX 4080, SwiGLU's elementwise part on a [4,096 × 14,336]
   bf16 tensor took 1,541 µs written as F.silu(g) * u (5 passes), 2,439 µs as g * sigmoid(g) * u (8 passes) and
   927 µs compiled (3 passes): 1.66× and 2.63× against predicted 1.67× and 2.67×, at 376–385 GB/s in every case."
   Similar: "packs up to 36 tensors and 320 chunks per launch (252 and 2,240 when built with CUDA 13, which uses
   the larger kernel-argument space CUDA 12.1 introduced)".
5. **Jargon before (or without) definition.** EP8, permute/unpermute, all-to-all/dispatch/combine, NoPE, LEI/EQB,
   DeepEP, RoPE, MXFP8, SRAM, TP, epilogue/prologue, multi_tensor_apply, host sync, latency-bound, megakernels
   appeared with no plain gloss (some only as tooltips). "Horizontal" vs "vertical" was a one-line list item; the
   optimizer section relied on it without an example.
6. **Run-on sentences and enumerations in prose.** 23 visible sentences over 30 words, e.g. the 66-word test recipe
   ("Compare loss and both gradients … ; run gradcheck …; check …; and prove the memory claim twice …") and the
   58-word "The step becomes visible when …" list.

### What changed (bullets: structure, sections most rewritten, what moved to Going deeper)

- **Structure.** 3-sentence lede; new Start-here box (big idea = "every kernel round-trips HBM; for cheap ops that
  IS the cost; fusion deletes the round trips", 3-part map, 5 questions tied to C9/C10/R9/K1/M6, 7 assumed terms
  with links to Lessons 03/05/06/07/08). Analogy kept, split in two, with an explicit mapping (fridge = HBM,
  counter = registers/shared memory, step = kernel, walking = traffic, crate = horizontal fusion). Every h3 has a
  tldr; h3 ids, numbers, codes (M6, C10, R9, K1) unchanged; no section reordered.
- **Section 1 (most rewritten).** Opens with a worked example `x * 2 + 1` as two kernels vs one (8 vs 4 B per
  element, 800 vs 400 MB, 0.11 vs 0.06 ms for 100 M elements), then "pass", then arithmetic intensity / ridge, a
  plain reading of the t_kernel formula with numbers (residual add: <0.1 µs of arithmetic vs ~0.1 ms of traffic),
  and the four kinds of fusion in plain words. Trap box turned into a 4-item list.
- **Section 2.** Plain definitions of RMSNorm and MXFP8; new kernel-by-kernel byte table (reads / writes / bytes per
  element, 45 vs 7.03); worked example restructured (Goal → steps, sandwich site explained).
- **Section 3 (most rewritten).** Explains what a ledger row is (FLOPs, bytes, time = max(...)); MoE set-up
  defined in plain words (router, EP8, expert rows, permute/unpermute, dispatch/combine all-to-all); new worked
  example computing two rows by hand (QK-norm + RoPE: 327 M elements × 56 B = 18.3 GB → 2.5 ms; QKV GEMM: 1.8
  TFLOP → 1.25 ms, ~1 GB → 0.14 ms); per-layer total made explicit (12.36 + 2.17 = 14.52 ms). The old `.deep` box
  became a `details.more` right after that example. New collapsed table of all 18 ledger rows (eager launches/GB/ms
  vs fused GB/ms), generated from the chunk's own `ledgerOps`/`ledger` functions.
- **Sections 5–6.** Plain-words "why logits are huge / why storing them hurts / chunking" before any number;
  generations of fused CE as a plain list before the table; Liger chunk rule with a plain reading; the CE formula
  gets a plain reading plugged with the figure's own token (LSE ≈ 4.65, loss ≈ 0.65, gradient −0.48); test recipe
  and design choices split into lists.
- **Section 7.** Plain definitions of vertical vs horizontal + worked example (two-op update on three tensors: 6 vs
  2 vs 1 launches, where m round-trips); for-loop / foreach / fused mapped onto it.
- **Drill.** Short answer added to all five; long answers split into paragraphs and lists, every fact kept
  (R9's "subtract it at the label" disambiguated, M6 expands LEI/EQB).
- **Recap** rewritten (≤ 2 sentences, ≤ 1 number per point, every href kept, links added to the new examples);
  7 terms added to Words to know (pass, vertical/horizontal/epilogue fusion, kernel ledger, logits, multi-tensor
  apply).
- **Moved to Going deeper (8 blocks):** SwiGLU/Megatron measurements; Llama-3-8B 537 MB copy + Lesson 15's
  1.06×/1.13×; eager byte-count derivations (old .deep); the full ledger table (+ the 480 vs 494 ms note); QK-norm
  measurement provenance (8,192 tokens, 11.6×, 56 B); recompute-GEMM cost (3.2e13 FLOP, +33%, 0.75% at GA = 2);
  multi_tensor_apply limits (36/320, 252/2,240) + laptop 13.8/13.7/4.85 ms; Inductor versions (2.10, NVGEMM 2.14) +
  MLPerf 1,298 → 1,648 TFLOP/s.
- **JS caption:** one Player-1 step label corrected (see below). No other JS, code constant, id or href changed.

### Technical issues

- [fixed] Player 1, kernel-9 caption: "Read y, write y" → "Read n, write y = w · n". Evidence: `NP_STEPS[9]` is
  `weight * n` with `rd:[7]` (slot n) and `wr:[8]` (slot y).
- [fixed] Same caption: "After nine kernels the norm alone has moved 42 bytes per element" → "the add and the norm
  together". 42 = residual add 6 + RMSNorm 36 (kernels 2–9); the norm alone is 36 (as the old .deep box says).
- [fixed] Section 1 said "800 optimizer tensors"; Section 7 derives ≈ 850 (about 17 per layer × 50, plus
  embedding/head/final norm). Unified to "about 850". (The checker does not flag "800" because "800 MB" now appears
  in the new tiny example.)
- [fixed] "Lesson 15 measures what fusing the quantiser is worth (… derived)" → "estimates": Lesson 15's 1.06× /
  1.13× are model estimates.
- [clarified] "Hugging Face-style reference code writes RMSNorm as five lines: [six operations]. Each line launches a
  kernel" → "a few lines of PyTorch … Each operation launches its own kernel" (one line such as
  `torch.rsqrt(variance + eps)` launches two kernels).
- [clarified] "A chain of k simple elementwise ops makes 2k passes" holds for one-input ops only (the formula note
  already said "unary"); wording now says so.
- [clarified] R9 model answer: "g = exp(z − LSE)·grad_out/N, subtract it at the label" → "subtract grad_out/N at
  the label" (matches `g.scatter_add_(1, col, -w_tok * hit)` in SRC_BWD).
- [clarified] Liger fused CE "in one pass over the logits" → "in one kernel": Liger's CE kernel sweeps each row
  twice (online max/sum, then the gradient).
- [clarified] The reading-the-ledger example's 494 ms is with the shared-expert overlap unticked; the widget's
  "fuse everything" also ticks the overlap and shows ≈ 480 ms (0.29 ms per layer hidden; recomputed with the
  chunk's own `ledger()`). Both numbers now stated.
- [verified] Every derived number in the lesson was recomputed: ridge 281; residual add 0.17 FLOP/B (~1,700× below);
  QKV 1.80 TFLOP, ~1,800 FLOP/B (single GEMM); norm chain 45.03 / 7.03 B, 5.67 / 0.88 GB, 0.79 / 0.12 ms; sandwich
  78 / 8 B, 9.8 / 1.0 GB, 1.36 / 0.14 ms, 122 ms per micro-step; the whole ledger (64.09 GB, 84 launches, 12.356 ms,
  7.657 ms memory-bound; fused 20.93 GB, 16, 6.431 ms, 4.70 ms GEMM+attention, 1.73 ms glue = 27%, permute +
  unpermute 1.12 ms, expert GEMMs 1.61 ms; global 9.9 TFLOP / 6.88 ms, 17.9 / 12.9 ms; 782 / 494 ms; ×6 ≈ 4.7 /
  3.0 s); logits 6.29 G, 12.6 / 25.2 GB, 63–75 GB, 264 GB, 37 ms, 67 ms of GEMMs (9.66e13 FLOP), 262k → 67 GB;
  Liger chunk 984 → 1,024, 48 chunks, 524 MB, dW 1.31 GB; recompute GEMM 3.22e13 FLOP, 22.4 ms, 33%, 0.75%;
  SwiGLU passes and 376–385 GB/s; optimizer 17.1 GB → 2.67 ms (0.045%), 225 GB → 35 ms (11.7%), 8,500 launches
  → 21–42 ms; 4 × 16.8 M × 28 B / 4.85 ms = 388 GB/s; PCIe Gen5 125×; MLPerf 1,648 / 1,298 = 1.27.
- [to verify] Eager launch count per RMSNorm. `kolibri_ledger.py` (mirrored in the widget) counts 7 eager kernels
  per HF RMSNorm (sandwich site 15 = 7 + 1 + 7; global QK-norm 14 = 2 × 7). HF `LlamaRMSNorm` launches 8 (to fp32,
  pow, mean, + eps, rsqrt, mul, to bf16, weight mul), which is what Section 2's player counts ("kernels 5–6: two
  tiny launches"). With 8, a sliding-window layer is 90 eager launches, not 84 (global 80, not 74). Bytes and
  times are unchanged (eps/rsqrt touch one value per row). `test_t09_ledger.py` pins `(84, 16)`, so a fix needs
  the ledger, the test and the text together; left as is.
- [to verify] Foreach "≈ 88 B per parameter (measured in Lesson 25)". Lesson 25's table derives 88 B at the 432 GB/s
  theoretical peak. At the 388 GB/s the fused kernel actually reached on the same GPU, the 13.7 ms foreach time
  implies ~79 B. A count of the passes in torch's `_multi_tensor_adamw` (lerp_, mul_, addcmul_, weight-decay mul_,
  sqrt, div_, add_, addcdiv_) gives ~80 B. So 88 is an upper bound; kept for cross-lesson consistency.
- [to verify] "Since PyTorch 2.10 [Inductor] can also fuse independent kernels horizontally (combo kernels)": as far
  as I know `torch._inductor.config.combo_kernels` existed as an experimental flag well before 2.10 (around
  2.4–2.5). The claim may mean "usable for general kernels since 2.10"; check the release notes. Kept in Going
  deeper unchanged.
- [to verify] Liger FLCE "gradient work happens even under `torch.no_grad()`" is version-dependent. Newer Liger skips
  grad_input when the input does not require grad, but grad_weight still depends on `weight.requires_grad`, which
  stays True under no_grad, so the claim probably still holds for dW.
- [note] "0.6 FLOP/B, 470× below the ridge" uses the rounded 0.6 (281 / 0.6 = 468); with 16/28 = 0.57 it is ~490×.
  Within the "about 16 FLOPs" approximation; unchanged.

### Cross-lesson notes (inconsistencies with other lessons, terms other lessons must define)

- **Lesson 07:** this lesson now links `#t07-sync` ("Lesson 7 measured three such syncs": bincount 2 + .tolist() 1
  in L07's grouped-GEMM code). The L07 rewrite must keep that id (the spec requires it anyway).
- **Lessons 01–02 vs 09, chunk size:** L01's memory player and L02 (table, text, C10 answer) use an "illustrative" /
  "assumed" 2,048-token chunk (~1.6 GB). L09 derives 1,024 tokens from Liger's rule (524 MB fp32 logits per chunk +
  1.31 GB fp32 dW ≈ 1.8 GB peak). Not a contradiction (L02 says illustrative), but the orchestrator may want L02 to
  point to L09's derivation.
- **Lesson 25:** the "~88 B/param foreach" figure (see "to verify" above) is quoted from L25; if L25 is corrected to
  ~80 B, update L09's Section 7 bullet, the t_opt note, the Section 8 table and the K1 answer together.
- **Terms L09 assumes and links in Start here:** HBM, registers/shared memory (L03, L05), ridge point (L03), launch
  overhead (L06), GEMM epilogue (L07), online softmax (L08), micro-step. L06 should also define register spills /
  local memory (L09's trap box points to it), and L07 should define "epilogue" plainly, since L09 relies on both.
- Hardware numbers agree with the course: B200 281 FLOP/B ridge, 8 TB/s, 7.2 TB/s achieved (90%), 1,439 TFLOP/s
  sustained, NVLink 900 GB/s; RTX 4080 Laptop 48 MB L2; Lesson 25 uses 6.4 TB/s (80%) for the optimizer, labelled
  as its assumption; Lesson 29's 3.41 s compute estimate and Lesson 10's 1.0012× match.

### Final checker line (paste the "visible words…", "visible sentences…" and PASS lines)

```
visible words 5688 -> 8117 | collapsed words (details) 973 -> 2213 | details.more blocks 8 | .deep boxes left 0
visible sentences: avg 14.1 -> 11.6 words | >30 words: 23 -> 1
PASS (no blocking errors)
```
(The one remaining >30-word "sentence" is the widget's checkbox labels inside the figure, which must not change.
No WARN lines: no lost numbers, no lost code tokens, one Start-here box, every teaching section has a tldr.)

## Lesson 10 review: Writing custom kernels

### Why it was hard (top 3–6 reasons, each with a short quoted example from the original)

1. **No map of the workflow.** The lesson is really a seven-step procedure (decide → pick a tool → write →
   wire → prove → measure → autotune), but nothing says so; the sections read as unrelated topics. The lede
   ends with a list of kernels instead: "This lesson does all four with real, tested kernels: fused
   residual + RMSNorm (forward and backward), softmax, SwiGLU and an MXFP8 quantiser."
2. **Formula before example.** Amdahl's law arrives as symbols with four definitions in the note
   ("f = t_op / t_step … s = t_op,now / t_op,new … Saved GPU-hours over a run = …") before any number
   is plugged in.
3. **The Triton model is a vocabulary list, not a picture.** "A program is a group of warps that work
   together. You choose the block size and how many warps run it, and the compiler spreads the block's
   elements over the threads." There was no side-by-side with the CUDA per-thread code the reader learned in
   Lesson 05.
4. **Maths without words.** The RMSNorm backward goes straight to "∂r_s/∂h_j = −r_s³ · h_j / N ⟹ dh =
   r_s · (g − h · r_s² · c)" with no explanation of the two paths through which h affects y, why rstd is
   saved, or why dW is a sum across rows.
5. **Evidence and version trivia interrupt the explanation.** "It now also does warp specialisation
   automatically (since Triton 3.2 / PyTorch 2.6, +10–15% on H100 attention and FP8 GEMMs)"; "Measured here:
   69 ms for the first call with a cold Triton cache, 9.7 ms with a warm on-disk cache, 229 µs in steady state."
6. **Undefined jargon and API rules all at one level.** TMEM, 2-CTA MMA, CLC, setmaxnreg, TMA multicast,
   E8M0, fake tensors, AOTAutograd, "opaque but traceable", graph break; and "mutates_args must be exact …
   triton.heuristics must come before triton.autotune … cudagraph_unsafe tag" in one paragraph.

### What changed

- **Structure.** Lede cut to 3 sentences. New Start-here box: big idea, the 7-step workflow as a numbered list
  (sections 3–5 = step 3), 4 questions, 6 assumed words (warp, coalesced load, registers/spills, tile, fusion,
  memory-bound) with lesson links. Every tldr names its workflow step. The analogy is kept, list-ified, and extended
  to autotuning ("adjust the tool during a real Friday rush").
- **§1.** A concrete Amdahl case in words (10% of a 6 s step, 2× faster → 5.7 s; at most 10%) before the formula.
  The formula note now reads it in words and plugs in the case (1.053×, bound 1.11×). Table takeaways as a list.
  The worked example has a Goal, explicit subtractions (508 − 69, 69 − 62), a Takeaway and a Caveat. The caption says
  what to look at. Liger, ">100%" and the one loss moved to Going deeper, as did the SemiAnalysis/TMA provenance.
- **§2.** Rungs reordered top→bottom to match the ladder figure, one plain description each. All version numbers and
  measurements (Triton 3.2, Gluon 2,378/4,847, FA4 1,605/71%/2.1–2.7×/20–30×, TK, TileLang, Cursor 3.5×, cuTile 52–79%)
  moved to Going deeper. Drop-below-Triton: TMEM, MMA, CTA, multicast and CLC defined in plain words; the TMEM budget
  arithmetic and the 10–20% gap evidence moved to Going deeper.
- **§3.** New smallest example: CUDA vector add (one thread, one element, Lesson 05 notation) next to the Triton
  vector add (one program, one block of 256), with the slot arithmetic (1,024 slots, last 24 masked, 2 elements per
  thread). Hand-written `pre.code` blocks, as Lesson 05 already does. Why a bf16 sum stops at 256 is explained (gap 2
  at 256). The randn drift, num_stages cost and the exact spill measurement moved to Going deeper (Layer 1 keeps "about 3.4×").
- **§4 (most rewritten).** x, r, w and rms defined. The backward is explained in words before the formulas: two paths
  from h to y, why rstd is saved, why dW is a cross-row sum, what dh_out is. New Going deeper: the derivation line by
  line, plus a scale-invariance sanity check (Σ h·dh = 0 when ε = 0). Atomic add defined. The B200 grid sizing
  (592 → 84 rows → 586 programs → 6 MB) and the bandwidth figures moved to Going deeper.
- **§5.** A two-step online-softmax example ([1, 2] then 3). E4M3 and E8M0 defined. The SwiGLU formula is read in words.
  The interviewer points stay visible in short form; the layout formula, Cursor numbers, measured costs and PTX
  instruction names moved to Going deeper.
- **§6.** A plain decision rule ("use triton_op when… custom_op when… autograd.Function only for…"). Graph break and
  "opaque but traceable" defined. `mutates_args` is the one visible trap. AOTAutograd, the triton_op/autotune rules,
  cudagraph_unsafe, set_materialize_grads, once_differentiable and the gradcheck defaults moved to Going deeper.
- **§7–§9.** Checklists with one rule and its reason per item. CUDA event, p10/p90, roofline, 2·M·N·K and config are
  defined. The measured costs of each benchmarking mistake, the ncu flags, the A100 zeros result, the load-average
  detail and the cache-key contents moved to Going deeper. The production habit is a 5-step checklist with reasons.
- **Drill.** A Short answer in all 10 model answers. Enumerations became lists (C20, C11, R6, E10, E17, C14, R8, D12,
  C13). No fact removed.
- **Recap / terms / hands-on.** Each recap point has ≤ 2 sentences and ≤ 1 number; all hrefs kept. 9 terms added to
  Words to know (Program, Mask, rstd, Online softmax, MXFP8, Fake tensor, Graph break, CUDA event, Config). The
  hands-on file list is now a list.
- **JS.** Only GRID_LABELS[3] changed: it defines rstd as the row's 1/rms. Code constants, `${…}`, css/init/draw and
  the other captions are byte-identical.

### Technical issues

- [fixed] Recap point 4: "Pick the **lowest** rung of the ladder that can win". This contradicts §2 ("lowest-effort
  level") and the ladder figure, where low effort is at the top. → "Pick the lowest-effort rung of the ladder that can
  win, starting from the top."
- [fixed] C20 model answer: "A **perfect** hand kernel at 90% of bandwidth saves 7 ms". A perfect kernel (100% of
  7.2 TB/s) would take 56 ms and save ~13 ms (~1.0022×). The quoted 7 ms / 1.001× / ~460 GPU-h are the 90% numbers.
  → "An excellent hand kernel at 90%".
- [fixed, no number changed] Worked example: "Eager → fused: 5.94/(5.94 − 0.439)". The 0.439 s silently uses the
  *compiled* (81%) time as "fused". The hand kernel's 82% gives 0.440 s, and 90% gives 0.446 s (1.081×). Now explicit:
  "Eager → fused (the compiled version, 81%) saves 508 − 69 = 439 ms".
- [fixed] §3: "BLOCK must be a tl.constexpr and a power of two, because it is baked into the compiled code" conflated
  two reasons. The power of two comes from `tl.arange`, as the figure caption already says. Being a constexpr is why
  each new value recompiles. Separated.
- [clarified] §7 table: the assert_close default fp32 rtol is 1.3e-6, but PY_TEST uses 1e-5 for fp32 (and C14 says
  "~1e-6"). Added "(our fp32 test below uses 1e-5)".
- [clarified] E4M3 = sign + 4 exponent + 3 mantissa bits. E8M0 = 8 exponent bits only.
- Verified, no change needed:
  - Kolibri numbers: TOK 98,304; routed rows 589,824; 402.7 GB; 56 / 508 / 69 / 62 ms; 8.6% / 1.16%; 1.080× (~29k
    GPU-h); 1.0012× (455.6 → "about 460").
  - Norm and saved bytes: 671 MB, 310 GB/s (309.3), 82% (81.6), 93 µs; 755 / 252 MB; 586 × 84 rows; 6.0 MB partials.
  - 64-bit offsets: 151 M and 6.3 G elements vs 2³¹; 8 and 256 elements per thread.
  - Table percentages: the norm at 16 B/elem; SwiGLU at 16 B/elem (1.074 GB / 2.78 ms = 386 GB/s = 102%); MXFP8 at
    3.03 B/elem (359 GB/s = 95%); softmax at 2 passes.
  - Timing captions: 20.97 MB / 60–67 µs = 313–350 GB/s; / 12.3–13.3 µs = 1.58–1.70 TB/s; the 256 MiB flush takes
    ≈ 0.71 ms at 379 GB/s and ≈ 37 µs at 7.2 TB/s.
  - MXFP8 figure: 500 = 1.953·2⁸, eb 135, mantissa 0x7A0000, e = 1, byte 128, inv 0.5, q 250 → 256, +2.4%. The floor
    rule gives −10.4%; the 448 boundary is exact.
  - Blackwell: TMEM 256 KiB; 2×256 + 12 > 512; FA4 1,605 / 2,250 = 71%.
  - Calculus: the RMSNorm backward was recomputed from scratch (∂r_s/∂h_j = −r_s³h_j/N; dh = r_s(g − h r_s² c);
    dw = Σ_rows dy·h·r_s; dx = dresidual = dh + dh_out). The SwiGLU derivative (silu′ = σ + silu(1 − σ)) was rechecked.
  - bf16: 2,560 ones stop at 256 (round-half-even at a spacing of 2); 1.6e-2 ≈ 2 × 2⁻⁷.
  - Cross-course: ncu default boost (L11), 126 MB L2 (L03), 7.2 TB/s (L03), 1,439 / 1,737 TFLOP/s (L01).
- [to verify] Softmax table rounding: 256 × 128,000 eager is 131.1 MB / 0.358 ms = 366 GB/s = 96.6% of 379, shown as
  96%. 4,096 × 8,192 eager is 96.5%, shown as 97%. This is within the rounding of the displayed ms; left as is.
- [to verify] "Under torch.compile, triton.autotune may only use configs, key, restore_value and reset_to_zero". The
  allowed-argument list in the PyTorch user-defined-Triton tutorial has changed between releases (I am not sure
  whether prune_configs_by is accepted). Worth re-checking against the PyTorch version the course targets.
- [to verify] do_bench: the docstring says "median" while the default is return_mode="mean". This matches Triton's
  testing.py as I know it, but "Triton 3.7.1" cannot be checked here.

### Cross-lesson notes

- The ncu clock default now reads "boost; older versions locked them to the lower base clock". This matches L11 ("the
  default since ncu 2026.1").
- These agree across the course: 7.2 TB/s achievable on B200 (SemiAnalysis via J. Huang; L03 and B200_ACH_BW), the
  126 MB L2 (L03), and 1,439 / 1,737 TFLOP/s (L01, L03).
- Terms L10 now *assumes* (Start-here box): warp and coalesced load (L05), registers and spills (L06), tile (L07),
  fusion and memory-bound / byte counting (L09). The rewrites of those lessons should keep defining them.
- L10's new CUDA-vs-Triton example uses L05's notation (`kernel<<<grid, block>>>`,
  `i = blockIdx.x * blockDim.x + threadIdx.x`). L05 should keep that notation.
- L10 gives one-line plain definitions of TMEM, MMA, CTA pair, multicast, CLC and setmaxnreg, and points to L07 for
  the full treatment. L07 should define them in its main path.
- Link text style: L10 keeps the original "Lesson 5" style (no leading zero), while the spec's Start-here template
  shows "Lesson 03". The orchestrator may want one style.
- §9 + drill + hands-on is the largest chat section: ~20,100 characters of text, under the 25,000 cap.

### Final checker line

```
visible words 6530 -> 8162 | collapsed words (details) 2156 -> 3967 | details.more blocks 15 | .deep boxes left 0
visible sentences: avg 12.9 -> 11.6 words | >30 words: 13 -> 0
PASS (no blocking errors)
```
(No WARN lines: no lost numbers, no lost `<code>` tokens, Start-here box present, every teaching section opens with a
tldr. Backticks 94 = 94, `${` 115 = 115, backslashes 4 = 4.)

## Lesson 11 review: Nsight Compute & speed of light

### Why it was hard (top reasons, each with a short quoted example from the original)

1. **No map of the method.** The lesson *is* a four-step diagnosis loop (predict → measure → read speed of light and
   name the case → find the cause in stalls/SASS), but the loop is never stated. The lede jumps straight to the tool
   ("Lesson 29 finds *which* kernel eats the step… The tool is Nsight Compute") and the three cases are used from
   section 3 on ("Latency Issue") but only defined in section 6.
2. **Metric names before meaning.** Raw counter names sit in the main path with no explanation of how to read them:
   "The installed section file names them `sm__throughput.avg.pct_of_peak_sustained_elapsed` and
   `gpu__compute_memory_throughput.avg.pct_of_peak_sustained_elapsed`"; the metrics-first table mixes
   `sm__maximum_warps_per_active_cycle_pct`, `smsp__issue_active`, `lts__t_sector_hit_rate.pct` into its cells.
3. **Jargon before definition.** "pipes", "L1TEX result", "MUFU", "eligible ≥ 1", "issue ≥ 0.6 per cycle", "waves",
   "LDL", "CTAs", "NVTX", "SASS" (used in sections 4–6, defined only in section 7), "MSMF" (chart legend, never defined).
4. **Density and evidence inside explanations.** E.g. "The local load and store instruction counts
   (`smsp__sass_inst_executed_op_local_ld/st.sum`) and the L1 hit rate for local traffic tell you whether spills stay in
   L1 or reach L2" (55 words); "82% of a 1.42 GHz peak (148 SMs × 8,192 FLOP per clock × 1.42 GHz = 1.72 PF) is
   1.41 PFLOP/s, only about 62% of the 2.25 PF datasheet"; "(`--gpu-metrics-devices`, 10 kHz by default, needs the
   same elevated permissions as ncu)".
5. **Advanced caveats in the main path.** Hopper GMMA stalls, "a single thread issues each `tcgen05.mma`", replay
   modes `range`/`app-range`, `--graph-profiling`, `--communicator`, CUDA 13 shared-memory spilling: all in Layer 1,
   right after the basic idea.
6. **Stall reasons as a dense reference table** ("an L1TEX result: global, local or texture memory"; "more bytes in
   flight (16-byte loads, unrolling, cp.async/TMA)") with no picture of *what* a stall is or why it only matters when
   no other warp is ready.

### What changed

- **Structure.** New 2–3 sentence lede; a Start-here box that shows the four-step diagnosis loop (predict → measure →
  read SOL and name the case → only then stalls/SASS), maps each step to its sections, lists 5 questions and 7 assumed
  terms (SM, warp, HBM, roofline, tensor cores, coalescing, occupancy/Little's law). Every `h3` now opens with an
  "In short" line that says where the section sits in the loop. All headings, ids and question codes unchanged.
- **Analogy** (truck trip) kept, split into a list of the four "stories" and tied to the four steps.
- **Section 1:** concrete example first (RMSNorm: 503 MB at 8 TB/s ≥ 63 µs), then the general rule and the formula
  with an "In words" reading; new "two ceilings" paragraph (datasheet floor vs measured ceiling) before the worked
  example; worked example gets Goal and Takeaway. nsys GPU-metrics flags, burst rate (1,737), laptop 48–67 TFLOP/s
  moved to Going deeper. The trap now explains *why* (power cap → lower clock).
- **Section 2:** replay explained in plain words with a filming analogy, then its three consequences as a list
  (slow, runs alone, controlled caches/clocks). Sets table, range/app-range, flag defaults by version, torch.compile
  names, CUDA-graph and multi-process flags, and the DCGM/container permission conflicts moved to four Going-deeper
  blocks. NVTX and DCGM defined.
- **Section 3 (most rewritten):** SOL explained as "how hard each unit worked vs its top speed"; the two summary
  numbers as a list with "pipe" defined; **ncu's naming scheme (unit__counter.rollup + suffix) explained once in plain
  words**, prefixes/suffixes in Going deeper; badge list simplified (clock arithmetic to Going deeper); rule table
  reordered and corrected (below); new paragraph mapping the rule messages to the three cases; step-saving formula gets
  an "In words" line; worked example corrected (below).
- **Section 4:** Layer-1 table now uses plain section/label names; the terms it needs (wave, theoretical vs achieved
  occupancy, issued/eligible warps, sectors per request, spills) are defined first; a "six raw metric names worth
  recognising" list with plain meanings; the remaining raw metric names in Going deeper. (Code embeds cannot sit inside
  `details`: the checker's stub flags it, so the CSV script stays in Layer 1.)
- **Section 5:** picture first (what a stall is, a 600 ns HBM-load example, a cook analogy for "only matters if no one
  else can run"), the two reading rules as a list, then the table with plain cells (MUFU, ILP, L1TEX glossed). Rare
  reasons, counter-vs-sampling provenance, the 30% rule, GMMA and one-lane `tcgen05.mma` moved to Going deeper.
- **Section 6:** the three cases defined in plain words before the panels; "how to read a panel" paragraph; CTA
  defined; the Case C Little's-law arithmetic (32 KB needed vs 3.8 KB in flight ≈ 12%) promoted into a "Why this
  matters" box (it was only visible after clicking case C).
- **Section 7:** PTX/SASS defined via the two compile stages; **a short SASS glossary** (LDG/STG, LDS/STS, LDL/STL,
  FFMA, HMMA/HGMMA/UTCHMMA, F2F/DMUL); long "suspect the compiler" item split into a nested list; spills explained
  ("local memory" is HBM, not on chip) with the budget rule as a list and a worked number (4 × 256 → 64 registers);
  LocalMemoryUsage rule details and CUDA 13 shared-memory spilling moved to Going deeper.
- **Section 8:** the loop as a 4-step checklist for each mystery panel.
- **Drill:** every answer starts with a "Short answer"; enumerations turned into lists; no facts removed.
- **Recap** rewritten to ≤ 2 sentences / ≤ 1 number per point, all links kept; 10 terms added to "Words to know"
  (floor, bandwidth-bound, latency-bound, kernel replay, NVTX, wave, Long Scoreboard, PTX, local memory).
- **JS:** one Player caption split into short sentences (NVTX glossed); chart legend "MSMF" → "sustained matmul".
  Code constants, CASE_TXT/MYST strings, css, init, draw untouched. 15 Going-deeper blocks; no `.deep` boxes existed.
  (CASE_TXT and MYST.why are dense visible text but are not Player/legend/stat labels, so per spec §5 they were left
  alone; the orchestrator may want to allow simplifying them.)
- **Render test:** assembled a private copy of the page (work head/tail + original L05–L10 + this chunk) and loaded it
  in headless Chrome: no JS errors, 1 Start box, 15 `details.more` (summary first), all 19 lesson ids present, Players
  render, no block-in-`p` nesting.

### Technical issues

- [fixed] **Worked example "two Kolibri candidates", GEMM line (also C16 answer and recap):** it took Lesson 15's
  "all GEMMs take about 1.61 s (27%)" as the *measured* time while assuming the GEMMs run at 1.2 PFLOP/s (83% of the
  1,439 ceiling). Lesson 15 computes 1.61 s as FLOPs ÷ the *sustained ceiling* (`flops/HW.B200.msmf.bf16`; "At the
  measured sustained ceilings, all of Kolibri's GEMMs take 1.61 s"), i.e. it is t_ceiling. Self-consistent version:
  t_now = 1.61 × 1,439/1,200 ≈ 1.93 s ≈ 32.5% of the 5.94 s step; gain ≤ 32.5% × 0.17 ≈ 5.4% ≈ 0.32 s
  (= 1.93 − 1.61). Was 27% × 0.17 ≈ 4.5% ≈ 0.27 s. Ranking unchanged (GEMMs > norms). The old numbers are kept in a
  Going-deeper note explaining the slip (the share must be measured at t_now).
- [fixed] **SOL rule table:** rows "both < 80%, differ ≥ 10 / within 10 points" overlapped "both < 60%", and the
  Latency row was listed last although the rule tests it first. Verified in
  `/opt/nvidia/nsight-compute/2026.2.1/sections/SpeedOfLight.py`: ≥ 80 → High Throughput; both < 60 → Latency
  Issue, or **"Small Grid"** when waves per SM < 1; else gap ≥ 10 → High Compute/Memory Throughput; else Balanced.
  Rows reordered, "checks in this order" stated, "(also checks waves per SM < 1)" made precise.
- [fixed] **B18 answer:** "65,536 ÷ threads × min blocks" → "65,536 ÷ (threads × min blocks)" (precedence; the
  section text already had the parentheses).
- [fixed/clarified] **How stall data is gathered:** the original said ncu *samples* warp states and that this gives
  "warp cycles per issued instruction". In 2026.2.1 the Warp State breakdown over all cycles comes from counters
  (`smsp__average_warps_issue_stalled_*_per_issue_active.ratio`, WarpStateStatistics.section); PC sampling feeds the
  Source page (SourceCounters uses `pcsamp`) and a "Not-issued Samples" chart. Text now says both; the SH_METRICS
  caption says "part of that data comes from sampling".
- [fixed] Overstatement I had introduced while drafting ("latency-bound is the one case where the kernel can get much
  faster") softened: Mysteries 1 and 4 (uncoalesced, wrong pipe) also have large headroom.
- [verified, unchanged] Every derived number recomputed: Q-proj 1.546 TFLOP / 887 MB / 0.687 ms / 0.111 ms /
  1.074 ms / 1,743 FLOP/B / ridge 281 / 1.406 PFLOP/s = 62% of datasheet, 98% of sustained; RMSNorm 503 MB, 63/70 µs,
  45%; LM head 32.2 TFLOP, 13.5 GB, 12.6 GB logits, 14.3/1.7 ms; 1.72 PF at 1.42 GHz; DRAM 11% ≈ 0.97 GB; Case B
  7.0 TB/s = 97%; Case C 3.02 GB, 377/419 µs, 7.4× headroom, Little's law 32.4 KB vs 3.8 KB (12%); norms 400 × 140 µs
  = 56 ms, 140 ms = 2.4%, 1.2% ≈ 70 ms; Mysteries 1–5 (6.2× bytes, 32 regs, 0.27 waves/108 idle SMs/3.4% occupancy,
  66 TFLOP/s ≈ 3%, 2.29 GB/322 µs = 7.1 TB/s); SGEMM ladder ratios (7.3×, 1.3×, 4.0×, 1.26×, 51%, 2×, 30→6 instrs).
  ncu facts checked against the local 2026.2.1 install: `--list-sets` counts 213/1,071/7,381/5,919; defaults
  `--cache-control all`, `--clock-control boost` (release notes 2026.1: "The default value of --clock-control is now
  boost"); `--graph-profiling node`; `--communicator`/`--lockstep-kernel-launch`; rule thresholds CPIStall 0.3,
  IssueSlotUtilization 0.6, AchievedOccupancy 10, LocalMemoryUsage 80%/10%; "Local/Shared Memory Spilling Requests"
  in MemoryWorkloadAnalysis.section; nsys `--gpu-metrics-frequency` default 10 kHz.
- [added, verified] CPIStall only fires while issue-active < 0.8 (CPIStall.py) — added to the Going-deeper note next
  to the 30% threshold. `ncu --list-sets` also prints `nvlink` and `pmsampling` sets — added one line.
- [to verify] Triage-guide claims (nsys vs ncu durations "differ by about 2×"; "duration is the ground truth";
  one-lane `tcgen05.mma` "expected, not warp starvation"): the Compute Triage guide is not in the local docs; plausible,
  unchanged.
- [to verify, minor] Mystery 4 panel: 644 GFLOP in 9.8 ms = 66 TFLOP/s with FMA pipe 92% implies an FP32 FMA peak of
  ~72 TFLOP/s; B200 CUDA-core FP32 at the panel's ≈1.8 GHz is 148 × 128 × 2 × 1.8 GHz ≈ 68 TFLOP/s, so 66 TFLOP/s is
  ~97% of FMA peak. Illustrative panel, values in JS (not edited); a 5% inconsistency at most.

### Cross-lesson notes

- **Lesson 15 ↔ 11:** L15's 1.61 s GEMM time is at the sustained ceiling ("treat the GEMM share as a lower bound");
  L11 now says so explicitly. Any other lesson quoting "GEMMs = 27% of the step" as a measured share has the same slip.
- **Lesson 06 ↔ 11, issue-rate thresholds:** L06 quotes the triage guide (healthy ≈ 0.5 instructions/cycle/scheduler,
  < 0.2 severely starved); L11 quotes ncu's IssueSlotUtilization rule (0.6). Not contradictory, but the two lessons
  should say which source each number comes from.
- **Lesson 06 ↔ 11, DRAM metric name:** L06's evidence table uses `dram__throughput`; the 2026.2.1 SpeedOfLight
  section (and L11) use `gpu__dram_throughput.avg.pct_of_peak_sustained_elapsed`. Both exist; L06 may want the
  section's name.
- **B16 appears in both L06 and L11 drills** (different wording, same facts: 600 ns, 32 KB/SM, 0.27 waves, 73% idle).
- Terms L11 relies on that earlier lessons must define: SM, warp, HBM, roofline/ridge (L03); coalescing, sectors,
  bank conflicts, swizzle (L05); occupancy, Little's law, ILP, PTX/SASS basics, 600 ns B200 latency (L06); tensor
  cores, TMA, mbarrier, warp specialisation, epilogue, persistent kernels (L07); fusion (L09).
- Recap term "Warp specialization" uses American spelling (course uses British); left as is in case a glossary keys on
  it.

### Final checker line

```
visible words 4551 -> 6677 | collapsed words (details) 1103 -> 2241 | details.more blocks 15 | .deep boxes left 0
visible sentences: avg 12.8 -> 11.5 words | >30 words: 11 -> 0
PASS (no blocking errors)
```
Visible words grew because Layer 1 now defines terms it used bare (pipes, waves, issue/eligible, sectors, MUFU, ILP,
CTA, NVTX, DCGM, local memory, SASS opcodes) and adds the Start box, the naming-scheme paragraph and short examples;
evidence and edge cases moved out (15 Going-deeper blocks).
(No WARN lines: no lost numbers, no lost code tokens, one Start box, every teaching section opens with a tldr.)
