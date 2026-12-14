# Parallelism section (Training lessons 19–24): review and rewrite

The six Parallelism lessons of `llm-inference-course.html` were reviewed chapter by chapter, checked technically,
and rewritten in place to be easier to learn from. Nothing was deleted: every number, link, code block, figure,
widget and interview answer is still in the lesson (checked by machine). The one exception is the threshold 2,370 in
Lesson 23, which was wrong and is now about 2,380.

- Course file: `llm-inference-course.html`
- Backup of the version before this rewrite (it already includes the CUDA & kernels rewrite):
  `llm-inference-course.before-parallelism-rewrite.html`. To undo only this rewrite, copy it back over the course
  file.

## How to read the section now

1. **The map** at the top of Lesson 19 ("The Parallelism section on one page"). It states the one problem behind all
   six lessons (a large model is too big and too slow for one GPU, and every split turns into bytes on a wire). It
   asks the same four questions of every technique:
   - What does each GPU keep?
   - What must it send?
   - When, and can that hide behind compute?
   - Which wire does it use?

   A table then gives each lesson in one line.
2. **The "Start here" box** of each lesson: the big idea, how the lesson is built, the questions you will be able to
   answer, and the words it assumes.
3. **The "In short" line** under every section heading. Read these alone for the story.
4. **The dashed "Going deeper" boxes** (91 in total). They hold the exact derivations, history, API flags and edge
   cases. Skip them on a first read.
5. **The interview drills.** Each model answer now starts with a one-line "Short answer". Lesson 23's 20 drills are
   now three blocks (after sections 4, 6 and 9), next to the material they test.

All sections are now numbered in every lesson (Lessons 20 and 22 were not).

## The section chapter by chapter, in plain words

**19 · Data parallelism & DDP.** Every GPU keeps a full copy of the model and trains on its own slice of the batch.
After backward, the GPUs average their gradients with an all-reduce. That average is exactly the gradient of the
whole batch, so the result equals one big-batch step.
- **The costs.** Memory, because every GPU holds the whole training state (about 16 bytes per parameter with Adam,
  12 with Muon), and one gradient exchange per step.
- **Why the ring.** The ring all-reduce makes the exchange cheap: each GPU sends about twice its gradient size, however
  many GPUs join.
- **How DDP hides it.** PyTorch's DDP packs gradients into buckets of about 25 MiB. Each bucket is sent as soon as
  backward has filled it, so only the last one adds time. That works if buckets are neither tiny nor huge, and if each
  GPU processes enough tokens per micro-step for backward to outlast the all-reduce: about 2,250 tokens between whole
  B200 nodes, 18,000 through a single NIC.
- **The batch.** Global batch = micro-batch × accumulation steps × data-parallel GPUs. Beyond the "critical batch",
  extra GPUs mostly burn data.

**20 · FSDP2 & ZeRO.** Plain data parallelism stores everything on every GPU, which is pure redundancy. ZeRO gives each
GPU a 1/N slice instead.
- **Stages 1 and 2** slice the optimizer state and then the gradients, at no extra traffic.
- **Stage 3 (FSDP)** also slices the weights. Each block is gathered just before its forward, freed, gathered again for
  backward, and its gradients are reduce-scattered: 1.5× DDP's bytes.
- **Prefetch** fetches the next block while the current one computes. That hides the traffic only if each GPU has
  enough tokens per micro-step for the link it uses.
- **FSDP2** shards each parameter by rows instead of one flat buffer.
- **HSDP** shards inside a node and keeps copies across nodes, so most traffic stays on NVLink.
- **Kolibri-1's budget:** about 132 GB per GPU per step on the network (3 gathers, 2 reduce-scatters, 1 DP6
  all-reduce). That is 45% of the step: hideable, with thin margins.

**21 · Tensor, sequence & context parallelism.** When a layer is too wide or a sequence too long for one GPU, you cut
inside the layer, and the GPUs then talk inside every layer.
- **Tensor parallelism** cuts the first matrix of a block by columns and the second by rows. Each GPU works alone until
  one all-reduce adds the partial results at the end of the block.
- **When TP pays.** Traffic and compute both grow with the number of tokens, so whether TP pays depends only on the
  hidden size, the link and the degree. It pays for wide dense models on NVLink, not for a narrow MoE like Kolibri-1.
- **Sequence parallelism** splits the leftover per-token work (norms, dropout) to save memory, at the same traffic.
  Async TP hides the collectives inside the matrix multiplies.
- **Context parallelism** splits one long sequence. Attention needs everyone's keys and values, which a ring passes
  around, an all-gather fetches at once, or Ulysses avoids by re-cutting the work by heads.

**22 · Pipeline parallelism.** Each GPU keeps a block of consecutive layers (a stage) and passes activations to the
next one. Traffic is small, so stages can sit on different nodes.
- **The bubble.** The price is idle time while the pipeline fills and drains: the step takes (stages − 1) ÷
  (micro-batches) longer than pure compute. With 4 GPUs and 8 micro-batches that is 37.5%.
- **The schedules** shrink it:
  - 1F1B caps memory;
  - interleaving gives each GPU several smaller chunks;
  - zero bubble fills the gaps with postponable weight-gradient work;
  - DualPipe overlaps one micro-batch's forward with another's backward, to hide MoE traffic.
- **Balance and deadlocks.** Stages must be balanced by measured cost (a 128k-vocabulary output layer costs several
  layers). Send/receive order must avoid deadlocks.
- **Kolibri-1 skips PP.** Its sharded state is about 7 GB per GPU, and a pipeline would add a bubble or thin out its
  expert matrix multiplies.

**23 · Mixture-of-Experts systems.** An MoE layer does little math per token, but three costs remain:
- every expert's weights and optimizer state must live somewhere;
- every token travels to its experts and back in every layer (an all-to-all, about 488 GB per GPU per step for
  Kolibri-1 on NVLink);
- the busiest GPU sets the pace.

Expert parallelism exists to keep expert matrix multiplies fat enough for the tensor cores. Kolibri-1's thin experts
make the all-to-all hard to hide behind their own compute, so it borrows compute from attention, the backward pass
or a second chunk. The rest of the lesson covers uneven load (capacity, dropping, dropless, balancing from auxiliary
losses to Exact Quantile Balancing), expert memory and FSDP, router numerics, and frameworks.

**24 · Composing parallelism.** Real runs multiply several kinds of parallelism into a mesh.
- **What decides placement** is not bytes but how often a dimension makes the GPU wait. TP, CP and EP block every layer
  and must live on NVLink. FSDP runs every layer but can prefetch, so it can use a network rail. DP talks once per step,
  so it goes outermost.
- **Kolibri-1's EP8 × FSDP16 × DP6** is the worked example, including why it uses no TP or PP.
- **The rest:** overlap and the critical path, load imbalance, elastic training, a step-by-step procedure with an
  interactive planner, and three plans on B200 (70B dense, 300B-A20B MoE, 4B dense).

## Why the section was hard

The same six problems ran through all six lessons:
1. **Symbol soup.** Formulas introduced Ψ, b_g, b_p, T, C, W, α, N, t, p, c, e, v, m, r… once, then reused them in
   later sections.
2. **Numbers and provenance tags everywhere.** Many paragraphs carried 3–6 numbers, each tagged "(official)",
   "(derived)", "(R19 estimates)" or "(TR App. B.7)".
3. **API, version and history detail in the main path.** torch 2.13 flag names, DistBelief, BytePS, Horovod, LARS/LAMB.
4. **Communication vocabulary assumed.** All-gather, reduce-scatter, all-to-all, bus bandwidth, rail, spine, HSDP and
   mesh were all used without a reminder.
5. **Forward references.** Lesson 19 §9 compared TP, PP, CP and EP before any lesson had taught them.
6. **Algebra before the picture.** The "what moves, when, and can it hide" story often came after the formula.

## What changed

Every lesson now has:
- the Start-here box and an In-short line under every section (53 sections);
- a Short answer on all 59 drill answers;
- a "four questions" table for its main technique, worked on a toy (2–4 GPUs) before the Kolibri or Llama numbers.

In addition:
- History, flags, exact derivations and secondary examples moved into Going-deeper boxes.
- Every formula now has a plain reading and a line with numbers plugged in.
- Terms are defined where they first appear.

| Lesson | visible words | Going-deeper words | Going-deeper boxes | sentences > 30 words |
|---|---|---|---|---|
| 19 DDP (incl. the section map) | 6,134 → 8,538 | 841 → 2,692 | 15 | 11 → 0 |
| 20 FSDP2 & ZeRO | 6,739 → 8,570 | 2,083 → 3,629 | 13 | 13 → 0 |
| 21 TP, SP & CP | 6,743 → 8,972 | 1,903 → 3,549 | 16 | 11 → 0 |
| 22 Pipeline | 5,557 → 8,162 | 822 → 2,160 | 14 | 13 → 0 |
| 23 MoE systems | 7,826 → 8,704 | 4,355 → 7,726 | 19 | 28 → 0 |
| 24 Composing | 6,429 → 8,157 | 2,810 → 4,835 | 14 | 20 → 0 |
| **Total** | **39,428 → 51,103 (+30%)** | **12,814 → 24,591** | **91** | **96 → 0** |

The visible text is longer because terms are now defined, toy examples come first, and formulas are read out in
words. For a quick read, use the map, the Start-here boxes, the In-short lines and the recaps.

## Technical issues found and fixed

**Lesson 19**
- "Kolibri's FSDP traffic is about 132 GB per step" (§7, drill G14). 132 GB is the *total* network traffic: FSDP
  ≈128 GB plus the DP6 all-reduce 4.1 GB, as §9 and Lesson 20 already said.
- Kolibri-1's per-GPU memory was priced with Adam's 16 bytes per parameter (1.25 TB), but Kolibri trains with Muon:
  12 bytes, 0.94 TB. Both are now given.
- `gradient_as_bucket_view` saves a gradient-sized buffer but *not* the copy when `zero_grad(set_to_none=True)` (the
  default) is used. This was checked against the installed torch 2.13 source.
- In the default DDP setting, iteration 0 uses *one* bucket. The "reverse-order guess" layout exists only with
  `find_unused_parameters=True`. This was also checked against the torch 2.13 source.
- TP shrinks a GEMM's weight dimension, not its token dimension.

**Lesson 20**
- The lede now says Kolibri-1 trains with Muon (12 B per parameter, 0.94 TB per GPU without sharding).
- Drill A12's "about 25 ms" exposure became "under 25 ms (about 7 + 16 ms)", matching the budget section.
- The two memory formulas count the fp32 master copy differently (K vs K_opt). This is now stated.
- The hpZ toy used `reshard_after_forward=8` on 2 nodes; it now uses `=2`.

**Lesson 21**
- Drill G10's "≈20k tokens" had no FLOP/s basis. It now states about half of the H100's peak.
- "NVLink is free in the 262k stage" became "has room to spare": the expert gathers use NVLink there.
- The NCCL bandwidth correction is now given exactly (×1.07 to ×1.32).
- Sections are now numbered.

**Lesson 22**
- "B" meant two different things: Zero Bubble's input-gradient pass, and the full backward in DualPipe and the
  simulator. Now I means the input gradient and B the full backward.
- PaLM row: 12-way × 256-way is 3,072 chips per pod. It took 2 pods to make 6,144.
- Megatron 1T's "52% of peak" counts recompute FLOPs (about 39% MFU, Lesson 01). This is now noted.

**Lesson 23**
- The balance threshold with recompute is 24n ÷ (8 × 3.88/6) ≈ **2,380**, not 2,370.
- "Kolibri fails the balance test, even at peak" had it backwards: a faster GPU makes the test harder. It now says
  Kolibri fails even in the most favourable case (1,541).
- Drill H14's "about 16 GB" holds only with a resident bf16 copy (14 B per parameter). This is now explicit.
- Drill H15 had the divisibility backwards. The number of experts must be divisible by the EP degree: 384 fits 8, 16,
  32, 48 or 64, but not 72.
- Drill H1: 2.32 TFLOP is gate + up + down, not the down-projection alone.
- The 132 GB is now described as total network traffic, mostly expert FSDP (recap and drill H11).
- The 20 drills are split into three blocks. Section 9 had been 31,951 characters, over the 30,000-character limit of
  the "Ask Claude" bubble, so the bubble cut it off. The largest section is now about 20,400 characters.

**Lesson 24**
- **Pipeline bubble** (now matches Lesson 22). "GA = 2, so PP2 idles 50%" is wrong at a fixed 768 GPUs: pipelines
  regroup the data-parallel ranks and get more micro-batches. PP2 idles 25% with today's 3-sequence micro-batches, or
  about 8% with 1-sequence micro-batches, but then expert GEMMs get 3× fewer rows. The planner also shows PP2 at
  micro-batch 3 needs 198 GB, more than the 180 GB of HBM.
- **TP4 argument.** "TP4 raises GA from 2 to 8 and becomes communication-bound" holds only at the same micro-batch. A
  4× larger micro-batch keeps GA at 2, and TP then adds about 300 GB per step on NVLink instead.
- **Smaller fixes:**
  - "TP halves the thin GEMMs": it quarters them (512 → 128 at TP4).
  - η meant both kernel efficiency and learning rate; the learning rate is now "LR".
  - "18.9 GB per layer" is per pass over all 50 layers (377 MB per layer).
  - "20–24M tokens/s at 30–35% MFU" is 20–23M.
  - "199 GB of Adam state" is total memory per GPU; the Adam state is 74.8 GB.
  - The DDP bucket default is 25 MiB, not 25 MB.
  - The FSDP96 comparison now says it counts all network traffic, whereas Lesson 20 counts expert traffic only.

**Section-level** (orchestrator):
- the map at the top of Lesson 19;
- numbered sections in Lessons 20 and 22;
- Lesson 24's links now point at Lesson 22's "why Kolibri skipped PP" paragraph;
- one long sentence split.

## Recomputed and confirmed

Each lesson's review below lists its main derivations under "[checked OK]". Highlights:
- Lesson 19: the ring vs parameter-server example, the bucket-size example and the 2,250 / 18,000-token hiding rule.
- Lesson 20: the FSDP traffic budget (18.3 GB per gather pass, 36.6 GB per fp32 reduce-scatter, 4.07 GB DP6, 132.2 GB,
  2.64 s, 45% of the step). The "3 gathers with GA = 2" claim matches the FSDP2 source.
- Lesson 21: the TP ratio R (0.23 at TP4, 0.55 at TP8) and the context-parallel volumes at 262k.
- Lesson 22: all bubble numbers.
- Lesson 23: the dedup statistics (0.446, 3.88 remote copies), 0.975 GB per all-to-all and 488 GB per step.
- Lesson 24: the planner values quoted in the prose.

## Claims to verify (left unchanged)

- **Two ways of counting Kolibri-1's compute.** Lesson 19 uses the measured step (5.94 s, about 21% MFU by the course's
  FLOP count). Lesson 24's planner assumes 40% kernel efficiency (3.35 s of compute per step). Each lesson now says
  which it uses. Course-wide, it would be cleaner to pick one basis.
- **Lesson 20:** recipe B as "TorchTitan's default for HSDP"; SuperOffload's "up to 4×".
- **Lesson 21:** figures newer than the reviewers could check: Motif 3, TorchTitan spmd_types +42–46%, the June 2025
  async-TP benchmark, the TorchTitan CP MFUs, LoongTrain 1.8×, the HF playbook's ~43%.
- **Lesson 22:**
  - Zero Bubble's "up to 23% / 31%" and its 1.5B bubble rates;
  - TorchTitan's +30%, Looped BFS's 43%, Nemotron-4's MFU and the Kimi K2 quotes;
  - the exact gloo rule for blocking sends.
- **Lesson 23:**
  - the efficiency behind "0.45 ms of attention core";
  - DeepEP's SM counts (4–6, 20 or 24);
  - recent sources: the DeepSeek-V4 design rule, Kimi K3, UltraEP, MoonEP, DeepEP V2/V2.5, and TorchTitan removing
    expert TP (April 2026).
- **Lesson 24:** external figures (async TP +12.6%, torchft 82.3%, Gemini 2.5 ~97%, the Aleph Alpha blog's
  −1.4% / −6%, NVIDIA's DeepSeek-V3 guide, MXFP8 1.22–1.28×, NCCL 2.27 `ncclCommShrink`, PyTorch 2.15 `shrink_group`).

## Outside this section (noticed, not changed)

- **The 132 GB label.** The "Kolibri card" in the page header, Lessons 18, 29, 30 and the Lesson 35 cheat sheet call
  the ~132 GB "FSDP traffic". It is FSDP ≈128 GB plus the DP6 all-reduce 4.1 GB.
- **The all-to-all time.** The Kolibri card and Lesson 35 give 0.54–0.70 s. Lessons 23 and 33 say 0.54–0.67 s (488 GB
  at 900 GB/s vs ~730 GB/s).

## Hands-on code

All five test suites pass on this machine, with the counts the lessons state:

| Suite | Tests passed | Time here | Lesson says |
|---|---|---|---|
| T19 | 9 | 17 s | about 40 s |
| T20 | 15 | 12 s | |
| T21 | 42 | 10 s | |
| T22 | 55 | 12 s | |
| T23 | 22 | 4 s | |

No hands-on code was changed.

## How this was verified

- A checker evaluated each lesson with the course's real constants. It checked syntax, template-literal safety, every
  id and link, HTML nesting, and that no number or code token disappeared. All six PASS.
- The page's inline script passes `node --check`.
- Headless Chrome renders Lessons 19–24 with 0 JavaScript errors, and Lessons 01, 05, 16, 25, 35 and inference
  lesson 1 still render cleanly. Figure, SVG, canvas and drill counts are identical to the original in all six
  lessons.
- Every new link resolves, and deep links into drills open them.
- Outside Lessons 19–24 the page is byte-for-byte unchanged.

---

# Per-lesson reviews


# Lesson 19 review: Data parallelism & DDP

## The lesson in plain words
Data parallelism gives every GPU a full copy of the model and a different slice of the batch. After backward the GPUs
average their gradients with an all-reduce, so every copy takes exactly the step one GPU would take on the whole batch.
The costs are memory (every GPU holds the full ~16 B/param state) and one gradient exchange per step. The ring all-reduce
made that exchange cheap: each GPU sends about twice its gradient size however many GPUs join, unlike a central
parameter server whose link carries everyone's traffic. PyTorch's DDP hides the exchange behind backward by packing
gradients into ~25 MiB buckets that launch as soon as backward fills them, so only the last bucket (the exposed tail)
costs time. That works only if buckets are neither tiny (start-up cost) nor huge (late start), and if each GPU processes
enough tokens per micro-step for backward to outlast the all-reduce (~2,250 over whole B200 nodes, 18,000 over one NIC).
Gradient accumulation with `no_sync` syncs only on the last micro-step, with the loss normalised by the global token
count. Global batch = micro-batch × GA × DP; with the batch and GPU count fixed, the micro-batch decides kernel
efficiency, and beyond the critical batch extra GPUs mostly burn data. §9 previews the five other ways to split training.

## Why it was hard
1. **Algebra before the picture in the hardest section.** §4 opened with a three-part formula
   ("t_exposed ≈ max(t_last bucket, n_b·α + 2(N−1)/N·S_grad/W − t_bwd)") before saying what "exposed" looks like on a
   timeline. The picture only existed in §3's animation and a caption.
2. **Symbol soup reused far from its definition.** "4·Ψ·T / C ≥ 2·Ψ·b_g / W ⇔ T ≥ (b_g/2) · C / W" was defined in §4,
   then reused bare in §7 ("The overlap rule T ≥ (b/2)·C/W is per micro-step"), §8 and the recap.
3. **Numbers and provenance packed into single sentences.** "That outer all-reduce is pure data parallelism: each GPU
   all-reduces its fp32 shard of 78.1B/128 = 610M parameters (2.44 GB) with 5 other replicas, 2 × 5/6 × 2.44 =
   4.1 GB per GPU per step (derived)."
4. **API/version detail and history in the main path.** "If you set bucket_cap_mb yourself, the first bucket uses your
   cap too (torch 2.13 source)"; "(set_requires_all_reduce plus set_is_last_backward, official)"; §2 opened with
   DistBelief (2012), Mu Li (OSDI 2014), Chen et al. 2016 and two Horovod quotes before stating the problem.
5. **Forward references.** §7 "Raise TP, CP or PP" and the thin-expert example (EP8, routed experts) before any of these
   was explained; §9's table ("TP + SP … 8·T·h·(t−1)/t per sub-block per micro-step") previewed five techniques with no
   plain description.
6. **The four questions were never asked for plain DP itself.** The lesson jumped from the averaging identity straight
   to Llama-3-8B and Kolibri-1 numbers.

## What changed
- **Structure:** Start-here box (big idea, 3-part map, 4 questions, 7 assumed terms from the shared glossary); an
  In-short line under all 9 sections; a Short answer in all 4 drill answers (bodies split into lists); 15
  `details.more` blocks, 2 of them the old `.deep` boxes. No `<h3>`, id, href, figure, code embed or table row removed.
  Checker: 0 lost numbers, 0 lost code tokens; sentences over 30 words 11 → 0.
- **§1:** new "four questions" table on a toy (4 GPUs in one node, 1B parameters, 8 × 4k tokens per GPU) placed before
  any Llama/Kolibri number; plain reading + plugged numbers for the averaging formula; memory paragraph layered as in
  spec Example A (exact arithmetic and the Muon figure in Going deeper).
- **§2:** history (DistBelief, Parameter Server, backup workers, Horovod quotes, Baidu) → Going deeper; reduce-scatter
  and all-gather explained in plain words; bus bandwidth defined at first use; example gets a goal and a takeaway.
- **§3:** the four Reducer mechanisms stay the backbone; torch 2.13 first-layout details and the DDP-paper numbers →
  Going deeper; "hook" and AccumulateGrad defined in words; bucket-table consequences as a list.
- **§4 (most rewritten):** opens with the timeline of one backward pass in words (4 steps), then the too-small /
  too-large cases, then each formula with a plain reading and plugged numbers: the §1 toy for the bucket formulas (no
  duplicate of the worked example), whole B200 nodes for the hiding rule. New threshold table (NVLink / whole nodes /
  one NIC × bf16 / fp32) and a line tying the toy back to it. Other frameworks → Going deeper.
- **§5:** a 4-line recipe and a how-to-read line before the knob table; old `.deep` → `details.more` (as a list) plus
  the corrected `gradient_as_bucket_view` copy caveat.
- **§6:** HSDP defined in plain words; Kolibri's flags and the DP6 volume → Going deeper (3-step list).
- **§7:** TP/CP/PP defined in one paragraph before use; MoE/EP, arithmetic intensity and the ridge explained before the
  thin-expert example; communication-floor numbers → Going deeper (with the corrected 132/128 GB wording).
- **§8:** the "why" picture of the critical batch before the formula; B_crit measurements, batch ramps, the proxy sweep,
  LARS/LAMB and the Llama 3 405B batch-ceiling case → Going deeper, each with a one-sentence Layer-1 summary.
- **§9:** tldr says it is a preview; one plain line per dimension (DP, ZeRO/FSDP, TP+SP, PP, CP, EP) with "don't worry,
  Lessons 20–23 teach each, Lesson 24 composes them"; how-to-read line; table unchanged; placement rule as a list
  (rail and spine defined); new Going deeper deriving 18.3 GB per gather, why 3 gathers, and 132 GB in total.
- **Hands-on:** 80- and 55-word sentences → lists (commands, paths and expected values unchanged).
- **Recap:** ≤ 2 sentences and ≤ 1 number per point, every href kept. Words to know: all 13 kept, +8 added (replica,
  Reducer, exposed tail, `no_sync()`, HSDP, arithmetic intensity, weak/strong scaling, gradient noise scale).
- **JS:** Player caption 0 now says the figure shows the layout DDP settles on after its first iteration.

## Technical issues
- [fixed] §7 "Kolibri's FSDP traffic is about 132 GB per GPU per step on InfiniBand, roughly 66 GB per micro-step"
  (and G14 "66 GB of FSDP traffic per micro-step") → 132 GB is Kolibri's **total NIC traffic**: FSDP ≈ 128 GB
  (3 × 18.3 + 2 × 36.6) + DP6 4.1 GB, as §9 and Lesson 20's budget say. Now: "≈ 66 GB of InfiniBand traffic per
  micro-step, 64 GB of it FSDP" (still 1.3 s at 50 GB/s, conclusion unchanged). Evidence: §9's own sum; Lesson 20
  "Step: 3 × 18.3 + 2 × 36.6 + 4.1 ≈ 132 GB".
- [fixed] §1 "Kolibri-1 would need 78.1B × 16 B ≈ 1.25 TB per replica" used Adam accounting, but Kolibri trains with
  Muon (one momentum buffer, 12 B/param). Layer 1 now says "about 1 TB"; Going deeper gives 1.25 TB (Adam) and
  0.94 TB (Muon). Matches Lesson 20's lede ("0.94 TB (Muon) to 1.25 TB (Adam)") and Lesson 24 ("78.1B × 12 B = 0.94 TB").
- [fixed] §5 knob table: `gradient_as_bucket_view` "saves … a copy kernel per parameter" → only while `.grad` stays a
  bucket view. `zero_grad(set_to_none=True)` (PyTorch's default, and the call in the lesson's own PY_GA) drops the view
  every step, so the copy recurs; the memory saving holds. Evidence: installed torch 2.13.0 `distributed.py`, docstring
  of `batched_grad_copy`: "gradient_as_bucket_view alone cannot avoid copies because the bucket view alias is destroyed
  every iteration".
- [fixed] §3 "Reverse order … That is a guess. The Reducer records the real order and rebuilds once" was imprecise for
  torch 2.13: in the default (`find_unused_parameters=False` or `static_graph=True`) iteration 0 uses ONE bucket
  (`bucket_size_limits = [sys.maxsize]` in `compute_bucket_size_limits`), so no reverse-order guess is used at all; the
  guess (forward-order packing with [1 MiB, 25 MiB] caps, then the bucket list reversed, never rebuilt) exists only with
  `find_unused_parameters=True`. Added to a Going-deeper block; consistent with the measured table and
  `test_t19_ddp.py` lines 97–100. Player caption 0 adjusted the same way.
- [fixed] §7 "TP also narrows every weight matrix by t, and CP cuts each sequence into c pieces, so each GPU's GEMMs see
  fewer tokens" → TP shrinks the weight dimension (N or K), not the token dimension M; only CP (and a smaller
  micro-batch) cuts tokens. Reworded: both shrink each GPU's GEMMs, in different dimensions.
- [fixed, minor] "MFU (model FLOPs utilization)" → "utilisation" (course spelling and shared glossary).
- [to verify] §7's compute window for Kolibri: "about 3 s per micro-step" is the measured step (5.94 s / 2), an upper
  bound. By the course's own FLOP count (`trainFlopsPerToken(KOL, 16384)` ≈ 2.83e10 FLOP/token × 98,304 tokens per GPU
  per step ≈ 2.78e15 FLOP) the measured step is ≈ 21% MFU; at 40% MFU compute is ≈ 3.1 s per step (Lesson 24's planner
  says ≈ 3.35 s), i.e. ≈ 1.5–1.7 s per micro-step against 1.3 s of NIC time. The margin is thin, not comfortable. I
  added one Going-deeper sentence saying the 3 s is an upper bound; the conclusion (micro-batch 1 would be
  network-bound) holds either way.
- Not re-checked against the sources, kept verbatim in Going deeper (nothing looks wrong): DDP paper +38.0%/+35.2%
  (overlap), +38%/+57% (no_sync on 256 GPUs), best bucket sizes 10–25/50/5 MB; Power Lines B_crit ∝ D^0.5; NVIDIA (2026)
  Muon/SOAP to 100M-token batches; Essential AI quote.
- [checked OK] Llama-3-8B = 8,030,261,248 params (archParams) → 16.06 GB bf16 grads, 128 GB at 16 B/param, ~50 GB left
  on 180 GB.
- [checked OK] Parameter-server example: 64 × 16.06 GB = 1.03 TB; 20.6 s at 50 GB/s; 2.6 s at 400 GB/s. Ring:
  2 × 63/64 × 16.06 = 31.6 GB → 79 ms at 400 GB/s (8 rings, one per NIC), 0.63 s at 50 GB/s.
- [checked OK] `trainFlopsPerToken(Llama-3-8B, 8192)` = 5.147e10 → backward 2/3 × 5.147e10 × 8,192 / 0.9e15 = 312 ms.
- [checked OK] Bucket example: 25 MiB → 1 + 613 buckets, 159 µs each, 97.5 ms total, ~0.1 ms exposed; 1 MiB → 15,317 ×
  35.2 µs = 539 ms → 226 ms exposed; 1 GiB → 16 collectives, last ≈ 5.06 ms; one NIC → 632 ms bandwidth term,
  ≥ 320 ms exposed.
- [checked OK] Hiding rule 4ΨT/C ≥ 2Ψb_g/W ⇔ T ≥ (b_g/2)C/W: 2,250/4,500 (400 GB/s), 18,000/36,000 (50 GB/s), 1,000
  (900 GB/s, bf16; 2,000 fp32 added).
- [checked OK] Bucket table: Linear(256,256) = 65,792 params × 4 B = 263,168 B; 12 layers = 3,158,016 B; rebuilt
  [4 layers = 1,052,672 B ≥ 1 MiB, 2,105,344 B]; find_unused layout [2,106,368, 1,051,648] = w0,b0,…,w3 packed in
  forward order then reversed. Matches torch 2.13 source and the hands-on test.
- [checked OK] Hands-on claims (gloo 16 MiB: 56 ms vs 1,024 × 16 KiB: 6.5 s; 1,200 graph nodes per iteration for 300
  Linear; 9 tests, ~40 s) match `Training/T19_ddp/README.md` and `test_t19_ddp.py`. 16–32 SMs = 11–22% of 148.
- [checked OK] Mean of means 2.5 vs 2,030/1,010 = 2.01. Kolibri 3 × 2 × 768 = 4,608 × 16,384 = 75,497,472 tokens;
  264,750 steps × 75.5M = 19.99T. DP6: 78.1B/128 = 610M × 4 B = 2.44 GB; 2 × 5/6 × 2.44 = 4.07 GB; 4.1/132 ≈ 3%.
- [checked OK] Thin experts: 49,152 × 6 × 8 / 384 = 6,144 rows → 399.0 FLOP/B; 2,048 → 353.1; 768 → 274.3; 1,024 (CP2)
  → 301.2; B200 ridge 2.25e15/8e12 = 281.25.
- [checked OK] FSDP pass on the NIC: experts 9.44B × 2 B × 15/16 = 17.7 GB + dense 2.61B × 2 B × 15/16 ÷ 8 = 0.61 GB =
  18.3 GB; fp32 reduce-scatter 36.6 GB; 3 + 2 passes + DP6 = 132.2 GB = 2.64 s at 50 GB/s (matches Lesson 20).
- [checked OK] Critical batch: S, E = 2×/2× at B_crit, 1.5×/3× at 2·B_crit; Kaplan 2e8 / 2^(1/0.21) = 7.4M, doubling
  per 13.5% loss drop; √20 = 4.47; 16 × 2^20 = 16.8M; 15,360 × 4,096 = 62.9M; 6,912 × 16,384 = 113M; 75.5/16.8 = 4.5×.
  Llama 3 405B: 16,777,216 / 16,384 = 1,024 tokens per GPU; 16,384 / 128 = DP 128.
- [checked OK] New toy arithmetic: 1B × 16 B = 16 GB; 2 × 3/4 × 2 GB = 3 GB → 3.3 ms (900 GB/s) / 60 ms (50 GB/s);
  backward 4 × 1e9 × 32,768 / 0.9e15 = 146 ms; 25 MiB bucket at 900 GB/s = 30 + 43.7 = 74 µs; 77 buckets ≈ 5.7 ms;
  32,768 tokens > 18,000 threshold.
- [checked OK] `#t06` link for partial waves is correct (Lesson 06 §7 "Waves and tails"), although the spec appendix
  lists Lesson 07 for waves.

## Cross-lesson notes
- **132 GB naming.** Lesson 23's recap says "Expert FSDP … on the rail moves about 132 GB per step, 45% of the step".
  132 GB is Kolibri's total NIC traffic (expert FSDP ≈ 124 GB + dense FSDP ≈ 4.3 GB + DP6 4.1 GB). Suggest "Kolibri's
  NIC traffic (mostly expert FSDP) is about 132 GB". Lessons 19, 20 and 24 now agree.
- **Compute window for Kolibri.** Lesson 19 §7 takes the measured step (≈ 3 s per micro-step); Lesson 24 uses a planner
  at 40% MFU (≈ 3.35 s per step, ≈ 1.7 s per micro-step). The measured step implies ≈ 21% MFU by the course's FLOP count.
  Pick one basis course-wide, or say which one each number uses.
- **Muon state.** Lesson 19 now gives 1.25 TB (Adam) / 0.94 TB (Muon) per replica, consistent with Lessons 20 and 24.
- **Terms Lesson 19 now defines** that 20–24 can rely on or point back to: replica, bucket, Reducer, exposed tail,
  `no_sync`, HSDP (one line, §6), rail and spine (one line each, §9), arithmetic intensity and ridge (§7), and one-line
  plain previews of ZeRO/FSDP, TP+SP, PP, CP and EP (§9).
- **§9 table** values are unchanged; if the Lesson 24 agent changes its §1 table, keep the two in sync.

## Final checker line
```
visible words 6134 -> 8018 | collapsed words (details) 841 -> 2692 | details.more blocks 15 | .deep boxes left 0
visible sentences: avg 12.2 -> 11.7 words | >30 words: 11 -> 0
PASS (no blocking errors)
```

---

# Lesson 20 review: FSDP2 & ZeRO

## The lesson in plain words
Data parallelism stores the whole training state (weights, gradients, optimizer state) on every GPU, which is pure
redundancy; ZeRO removes it by giving each GPU a 1/N slice. Stages 1 and 2 split the optimizer state and the
gradients and cost no extra traffic, because a reduce-scatter plus an all-gather is exactly the all-reduce DDP already
does. Stage 3, FSDP, also splits the weights: every block is all-gathered just before its forward, freed, gathered
again for backward, and its gradients are reduce-scattered, which is 1.5× DDP's bytes. Whether that is free depends on
overlap: prefetch runs the next block's gather under the current block's compute, and it only hides if each GPU has
enough tokens per micro-step for the link it uses (about 2k on whole nodes, about 18k on one rail). FSDP2 shards each
parameter by whole rows (DTensor `Shard(0)`) instead of FSDP1's flat buffer, which keeps memory deterministic and suits
Muon. HSDP shards inside a node and replicates across nodes, so the per-layer traffic rides NVLink and only one small
all-reduce per step crosses the network. For Kolibri-1 the result is about 132 GB per GPU per step on the NIC (3 bf16
gathers, 2 fp32 reduce-scatters, 1 DP6 all-reduce), 45% of the step: hideable, with thin margins.

## Why it was hard (diagnosis before editing)
1. **No toy before the formulas.** The ZeRO section jumped from "16 bytes per parameter" straight to
   `M_ZeRO-2 = 2Ψ + (2 + K)·Ψ/N` and then to Llama-3-70B on 64 GPUs. Nothing showed the stages on 4 GPUs with
   round numbers, and the stages were not phrased as "what is now split, what extra traffic it costs".
2. **Symbol soup, with one letter meaning two things.** `K` (ZeRO formula) = optimizer bytes *including* the fp32
   master (12 Adam / 8 Muon); `K_opt` (FSDP memory formula) = optimizer bytes *excluding* it (8 / 4). Plus Ψ vs ψ_max,
   F vs N, T, C, W, b_p, b_r, n_RS: "M_FSDP ≈ (4 + 4 + K_opt)·Ψ/F + 2·(2·ψ_max) + (2 + 4·n_RS)·ψ_max".
3. **Vocabulary used before it is defined.** The first Kolibri example opened with "768 GPUs = EP8 × FSDP16 × DP6"
   before expert parallelism, rails or replicas were explained; "HSDP (hybrid sharding, covered below)"; hpZ/qwZ/qgZ
   arrived as a list of acronyms; "rail-aligned" lived only in a tooltip.
4. **Numbers and provenance packed into sentences.** "Full FSDP moves 63 GB per GPU per micro-step, but only about
   7.0 GB of it crosses each NIC: each node pulls the 7/8 of every buffer it lacks once, spread over 8 NICs. (That is
   the ideal count; NCCL's flat 64-GPU ring re-enters each node and moves 63/64 instead of 7/8, 7.9 GB.)"
5. **History, papers and API minutiae in the main path.** The Offload subsection was five dense paragraphs (0.22 s per
   billion, 6.4×, 13B on a V100, 32T on 512 V100s, 0.7 TB/s DDR5, 15.5 s, SuperOffload 4×…); FSDP1's history ("FairScale
   2021, PyTorch 1.11 in 2022 … T5-11B by up to 5× and slowed DeepViT by 5%"); PyTorch 2.14/2.15 `reduce_dtype`
   semantics inline.
6. **The 3-gathers-with-GA-2 argument (core of Kolibri's budget) was implicit**: "reshard_after_forward=True … plus
   set_reshard_after_backward(False) … gives 3 all-gathers per step", with no micro-step-by-micro-step picture.

## What changed
- **Structure:** lede cut to 3 plain sentences; one Start-here box (big idea, 3-part plan, 5 questions, 6 assumed
  terms); analogy remapped (each student keeps 1/16 of *every* chapter; "different exercises" = different data) and
  turned into a 4-item mapping list. Every teaching h3 opens with an "In short" line; all 9 drill answers open with a
  "Short answer". All h3 ids and all element ids kept; two new ids added (`t20-zero-toy`, `t20-four-q`).
- **ZeRO section (most rewritten):** 16 B/param as a list; Kolibri's 0.94 TB now explicitly tied to Muon (1.25 TB with
  Adam); new toy (1B params, 4 layers, 4 GPUs, Adam) as a table of "what is now split / memory / traffic" per stage
  (16 → 7 → 5.5 → 4 GB; 3, 3, 3, 4.5 GB); stages rewritten as "Stage N splits X; traffic cost Y"; formula followed by a
  plain reading and a plug-in line; Llama-70B example got Goal/Takeaway. Offload: Layer 1 is now a four-question list +
  when to use it + Kolibri; papers, 70B fine-tuning budget, CPU-Adam time and superchips moved to one Going-deeper block.
- **One FSDP unit:** new four-questions table on the toy (4 GPUs, 4 blocks of 250M); memory explained as a 3-item list
  before the formula, symbols defined in the note (incl. the K vs K_opt difference), toy plug-in (6.5 GB); Kolibri
  memory estimate (11 GB) kept as one visible sentence, full example moved to Going deeper; prefetch split into
  "what" and "when it fails"; the reshard table got a how-to-read line.
- **Healthy trace:** picture-first "race between bytes and math" (Example B pattern), both wire cases (whole nodes =
  8 × 50 GB/s; rail-aligned = 50 GB/s) explained in prose before the formula, "in words" + plug-in after it; stream
  priorities to Going deeper; the 3-in-1 last sick-trace bullet split into three.
- **FSDP1 → FSDP2:** FSDP1's costs as a list; history/flags/rate-limiter numbers, RFC date, 7% saving, distributed-Muon
  costs, matrix counts, SimpleFSDP/veScale to Going deeper; DTensor, mesh and placement defined in plain words.
- **HSDP/hpZ:** HSDP defined as "who shards with whom / who replicates with whom / which links", with a 4-GPU, 2-node
  toy (twins all-reduce over the NIC); Kolibri's mesh explained with EP defined in one sentence; Llama-8B bytes-per-NIC
  derivation and IBM's rule to Going deeper; hpZ (`reshard_after_forward=int`) explained on a 2-node toy before the
  ZeRO++ list; ZeRO++ measurements to Going deeper; FSDP96 example got Goal/Takeaway.
- **Mixed precision:** Kolibri's reading and its two pieces of evidence as lists; example got Goal/Takeaway; trap keeps
  the 2.14/2.15 change, the NCCL symmetric-memory middle path and `param_dtype_override_fn` moved to Going deeper.
- **Gradient accumulation:** the five recipes (A, B, C, D, D2) described in words before the table; a how-to-read line;
  recipe C walked micro-step by micro-step (gather passes 1, 2, —, 3; RS ×2; AR ×1).
- **Traffic budget:** picture first (48 experts per layer, 3 stored + 45 gathered from 15 nodes on the rail); example
  got Goal/Takeaway; "Can it hide?" split; levers kept.
- **Build it:** prose explains the autograd-function trick first; testing and pitfalls as lists; code untouched.
- **Drill/hands-on/recap:** long drill paragraphs split into lists (G2, G3, I7, K5, A12); hands-on output as a list
  (commands and values unchanged); recap rewritten to ≤ 2 sentences and ≤ 1 number per point, every href kept; 7 terms
  added to Words to know (shard, FSDP unit, root unit, FlatParameter, hpZ, rail-aligned group, EP).
- Going-deeper blocks: 13 (none before). Visible sentences > 30 words: 13 → 0; average 12.6 → 11.5 words.

## Technical issues
- [fixed] Lede "about 0.94 TB (Muon) to 1.25 TB (Adam) per GPU" did not say which applies to Kolibri → now "Kolibri-1
  trains with Muon … about 0.94 TB on every GPU (1.25 TB with Adam)". Accounting: Muon 2 + 2 + 4 (master) + 4
  (momentum) = 12 B × 78.1B = 0.937 TB; Adam 16 B → 1.250 TB. Going deeper adds the exact mix from the course's
  Kolibri fact sheet (Muon on matrices; AdamW router + LM head; Adam embedding + norms): those are 0.705B params
  (0.9%), so the mixed total is 0.940 TB, i.e. "12 B/param" is accurate to 0.3%.
- [fixed] A12 drill "The inherent exposure is about 25 ms" vs the budget section's 7 ms + 16 ms = 23 ms (exact:
  0.366 GB → 7.3 ms; 0.732 + 0.081 GB → 16.3 ms; total 23.6 ms) → "under 25 ms (about 7 + 16 ms)".
- [fixed, clarity] `K` (ZeRO formula, includes the fp32 master) and `K_opt` (FSDP formula, excludes it) were
  undistinguished; both totals are right (16 / 12 B), now stated in the formula note.
- [fixed, clarity] hpZ text used `reshard_after_forward=8` with a 2-node toy → toy now uses `=2`; 8 is for 8-GPU nodes.
- [checked OK] Kolibri traffic model (recomputed with the course's KOL/HW constants): expert params per EP rank
  9.437B, dense 2.606B, P_local 12.04B, shard 0.610B (7.32 GB at 12 B/param); gather pass 17.69 + 0.61 = 18.31 GB;
  fp32 RS pass 35.39 + 1.22 = 36.61 GB; DP6 all-reduce 2 × 5/6 × 2.44 GB = 4.07 GB; recipe C = 3 AG + 2 RS + 1 AR =
  132.2 GB = 2.644 s = 44.5% of 5.94 s; expert share 93.7%; A 154.6, B 150.5, D 95.6 (held 72.3 GB = 24.1 + 48.2),
  D2 59.0 GB; levers −38.6 (bf16 RS), −26.6 (MXFP8 at 1.03125 B), −18.3 per gather pass, −36.6 (no_sync). Per phase:
  forward gather 0.366 s of 0.99 s (37%); last backward 1.18 s of 1.98 s (60%). Same values in the GA table, budget
  example, calculator caption, HSDP figure (4.1 GB), E15/K5/A12 drills and the recap.
- [checked OK] Pass count: with `reshard_after_forward=True` + `set_reshard_after_backward(False)` after micro-step 1,
  gathers = 1 (µ1 fwd) + 1 (µ1 bwd) + 0 (µ2 fwd, weights held) + 1 (µ2 bwd) = 3; matches the FSDP2 docstring
  ("unsharded parameters do not need to be re-all-gathered before the next forward"). Tiny overcount, not changed: the
  root unit (embedding + head, 0.66B dense) is never resharded after forward, so it is gathered once per step, not 3
  times: ≈ 0.3 GB of 132 GB (0.2%).
- [checked OK] Llama-3-70B: Ψ = 70.55B; DDP 1,129 GB; ZeRO-1 295; ZeRO-2 157 (23 GB left); ZeRO-3 17.6 GB; traffic
  278 / 417 / 556 GB. Offload: 141 GB (16Ψ/8), 847 GB (12Ψ), 35 GB/GPU, 35 GB PCIe = 0.55 s at 64 GB/s; CPU Adam
  28 B/param → 1.98 TB → 2.8 s at 0.7 TB/s; 0.22 s/B × 70.6 = 15.5 s; 8 TB/s ÷ 64 = 125×; 900 ÷ 64 = 14×; C2C 900 ÷ 128 = 7×.
- [checked OK] Tokens-to-hide: C = 0.9 PFLOP/s; C/W = 2,250 (W = 400 GB/s) and 18,000 (50 GB/s); backward ×1.5 →
  3,375 / 27,000. Formula derivation (2ΨT vs b_pΨ; 4ΨT vs (b_p + b_r)Ψ) correct. Note: Kolibri's measured step implies
  ≈ 468 TFLOP/s per GPU (≈ 21% MFU with the course's FLOP model), which is what makes "forward ≈ 0.99 s" consistent.
- [checked OK] HSDP Llama-3-8B: 63.2 GB/GPU/micro-step; 7.03 GB per NIC (ideal) vs 7.90 (flat ring); HSDP AR 7.03 GB
  (an exact tie in the ideal count: both are Ψ(n−1)/n bytes per NIC); bf16 RS: 5.27 vs 3.51 GB = a third saved; GA 4:
  28.1 vs 7.0 GB. FSDP96: 130.7 vs 127.8 GB (experts only), 5.9 GB saved, 590M vs 98M params.
- [checked OK] Kolibri block: 48 × 3.93M + 34.08M + 3.93M + 0.98M = 227.7M params = 0.455 GB bf16; working set 3.8 GB;
  755 MB fp32 vs 377 MB bf16 per layer of expert gradients; 2^−12 = 2.4e-4 < bf16 half-ulp (2^−8); 450 expert matrices
  (3 × 3 × 50) and ≈ 350 dense (7 × 50).
- [checked OK] FSDP2 API claims against the installed torch 2.13 source and the 2.15 docs: `set_reduce_scatter_max_input_buffers`
  and `set_separate_reduce_scatter_group` exist (experimental) with the described semantics; `set_requires_all_reduce`,
  `set_reshard_after_backward`, `set_is_last_backward`, `set_gradient_divide_factor` exist; `reshard_after_forward=None`
  → True except root; int must divide the shard size; three high-priority streams (AG copy-in, AG, RS) + a normal-priority
  all-reduce stream; 2.13 docstring: `reduce_dtype=None` reduces in the compute dtype; 2.15 docs: "follows the
  parameter's grad_dtype … previously reduced in param_dtype", and `param_dtype_override_fn` exists in 2.15 only.
- [checked OK] Hands-on: `pytest Training/T20_fsdp` → 15 passed (CPU, gloo); 7 vs 4 gathers (3 blocks + root);
  2,144 B = 536 params × 4 B (one block); 6,696 B = 3 × 2,144 + 264 (head); FSDP1 4-rank cut at element 134 = 110 into
  W_up (row 9), at 402 = 118 into W_down; README values match.
- [checked OK] New toy numbers: ZeRO toy (16 / 7 / 5.5 / 4 GB; 3 / 3 / 3 / 4.5 GB bf16); FSDP memory toy 4 + 1 + 1.5 =
  6.5 GB; FSDP traffic toy 3 × 3/4 × 0.5 GB × 4 blocks = 4.5 GB.
- [to verify] KDESC B (calculator text): "TorchTitan main default for HSDP: … replica all-reduce only on the last
  micro-step (`set_requires_all_reduce`)". TorchTitan's `train.py` no longer holds the GA loop, so not confirmed; unchanged.
- [to verify] SuperOffload "up to 4× ZeRO-Offload's throughput on GH200" (not re-checked; plausible).
- [to verify] Paper/report figures not re-checked: NorMuon +33% traffic / +3% step; MatrixFSDP 5.06 s → 93 ms;
  veScale-FSDP "RaggedShard"; IBM 90% overlap and 30B HSDP limit; hpZ 8.9× memory (consistent with
  (16Ψ/1024 + 2Ψ/16)/(16Ψ/1024) ≈ 9× on 16-GPU nodes); Kolibri TR Figure 57 (49 GB/s), "about 800 MB" buffers,
  App. B.7 knobs, 2^−12 weight decay.

## Cross-lesson notes
- **Lesson 19** quotes "Kolibri-1 would need 78.1B × 16 B ≈ 1.25 TB per replica" (Adam accounting). Kolibri trains with
  Muon: 12 B → 0.94 TB. Lesson 20 now states both; L19 should add "(0.94 TB with Kolibri's Muon)" or say "with Adam".
- **Lesson 24** says "FSDP96 moves ≈135 GB per GPU per step against ≈132 GB today". Lesson 20's 130.7 vs 127.8 GB is
  experts only; adding the dense traffic (≈4.4 GB) gives 135.1 vs 132.2. Consistent, different scope; worth a word in
  L24 if it cites L20's example.
- **Lessons 23/24** use the same derived Kolibri values (610M params / 7.3 GB shard; 132 GB, 2.64 s, 45%, 94%
  experts): consistent with L20.
- Terms L20 now defines in plain words that later lessons may rely on: shard, FSDP unit, root unit, `reshard_after_forward`
  (incl. int), HSDP (who shards / who replicates / which links), hpZ, rail-aligned group, recipe C, P_local.
- Terms L20 uses that later lessons teach in depth: EP (L23; one-sentence definition given here), DTensor/DeviceMesh
  and placements (L21; brief plain definition given here), MXFP8 (L15, tooltip), activation memory (L26).
- The analogy uses 16 students = FSDP16; L24's composing lesson may want to reuse it.

## Final checker line
```
visible words 6739 -> 8570 | collapsed words (details) 2083 -> 3629 | details.more blocks 13 | .deep boxes left 0
visible sentences: avg 12.6 -> 11.5 words | >30 words: 13 -> 0
PASS (no blocking errors)
```

---

# Lesson 21 review: Tensor, sequence & context parallelism

## The lesson in plain words
When a layer is too wide, or a sequence too long, for one GPU, you cut inside the layer, and every such cut makes
the GPUs talk inside every layer. Tensor parallelism cuts the weight matrices: the first matrix of a block by
columns and the second by rows, so each GPU works alone until one all-reduce adds the partial outputs at the end
of the block (Megatron's f and g operators). That is four all-reduces of the activation per layer; because
traffic and compute both grow with the tokens, the ratio R ≈ (2/9)(t−1)F/(hB) depends only on the hidden size,
the link and the degree, so TP pays for wide dense models on NVLink and not for a narrow MoE like Kolibri-1.
Sequence parallelism splits the norms and dropout that TP leaves duplicated, swapping each all-reduce for an
all-gather plus a reduce-scatter (same bytes, t× less activation memory), and async TP hides those collectives
inside the GEMMs. PyTorch writes all of it as DTensor placements on a DeviceMesh, where each change of placement
is exactly one collective. Context parallelism splits one long sequence: only attention needs other GPUs' keys
and values, which the ring passes around (hidden behind compute when blocks are long enough), the all-gather
fetches at once, and Ulysses avoids by re-cutting the work by heads with two all-to-alls. For Kolibri at 262k you
would pick per layer (a 1 MiB halo for sliding-window layers, Ulysses for global ones), and every rank must use
global position ids and `cu_seqlens` instead of a dense mask.

## Why it was hard
1. **Three techniques, one symbol alphabet.** b, s, h, t, T, B, F, c_L, c, n_kv, n_q, P, W, kv are defined once
   in formula notes and then reused in prose: "R = t_comm / t_compute = [16·T·h·(t−1)/t ÷ B] / [72·T·h²/t ÷ F] =
   (2/9)·(t−1)·F/(h·B)"; "ring overlap: tokens per rank c ≥ 2 · (n_kv/n_q) · F/B".
2. **The core idea of Megatron TP is compressed into one list item.** Why the first matrix is cut by columns and
   the second by rows (so that only one all-reduce is needed) is never said in plain words: "Splitting A by rows
   would fail: act(X1A1 + X2A2) ≠ act(X1A1) + act(X2A2)".
3. **No toy before the real numbers, and the four questions are never answered per technique.** The first worked
   example is "one Kolibri micro-batch under hypothetical TP4" (252 MB, 1.51 GB, 604 GB, 0.67 s in five lines).
4. **Numbers and provenance inside sentences.** "In its 262k long-context stage it ran one sequence per GPU per
   step on FSDP128 × DP6 (official mesh; ≈ 47 s per step, derived from 13 h for 1,000 steps)."; "A full ring
   would move 470 MB and Ulysses 763–822 MB, 2.3–2.5× the layer's ≈ 0.37 ms of attention compute."
5. **API, version and paper detail in the main path.** "PyTorch 2.13 ships a _PerDocumentHeadTailLoadBalancer
   … and _PTRRLoadBalancer"; "Megatron's --tp-comm-overlap, which requires --sequence-parallel and
   CUDA_DEVICE_MAX_CONNECTIONS=1"; three lists of reported speed-ups.
6. **The CP analogy is not used where it would help.** The book club appears in the intro, but the CP section
   explains ring vs Ulysses only through a byte formula; what K/V each method moves, and when it hides, has to
   be pieced together.

## What changed
- **Structure.** Lede cut to 3 sentences; Start-here box added (big idea, how the lesson is built, 4 questions,
  6 assumed terms, ~215 words); the 9 teaching h3s numbered 1–9 (ids and key terms unchanged) so the Start-here and
  cross-references can say "section 3"; an In-short line after every teaching h3; 16 Going-deeper blocks; the one
  `.deep` box (seeds and padding) converted.
- **§1 Three ways to cut a layer.** A 4-GPU, 16-token toy for all three cuts; "degree" defined; the table re-headed
  as the four questions (every value kept; two cells extended: "async TP can hide it", "the ring overlaps its
  transfers with attention compute").
- **§2 Megatron TP (most rewritten).** A 2-GPU toy (h = 4, A 4×16, B 16×4) and a "Why this order?" block: cutting A
  by rows would need an all-reduce before the activation, cutting B by columns an all-gather between the GEMMs;
  columns-then-rows needs exactly one all-reduce per block in forward. f and g as entrance/exit mirror images; four
  questions for TP; plain reading + plugged-in line for V_TP; worked example given a goal, split steps and a
  takeaway; the vocab-parallel paragraph split.
- **§3 SP and async TP.** Problem / fix / toy / four questions for SP; plain reading + plug-in for the activation
  formula; paper measurements and Megatron's backward re-gather → Going deeper; async TP as a 3-step list with a
  cook analogy; gains list, Userbuffers flags, Flux, Domino → Going deeper (one "about 8% end to end" stays visible).
- **§4 Communication-bound TP.** Picture first (traffic ∝ tokens·h, compute ∝ tokens·h²/t); "How to read R"
  (R = 0.25 → each layer 25% longer); plugged-in R and break-even degree for Kolibri on NVLink (≈ 12.5) and across
  nodes (≈ 1.6: even TP2 is comm-bound); scaling-book note and the real-FLOPs break-even (≈ 14) → Going deeper.
- **§5 DTensor.** Kolibri/TorchTitan mesh mapping, spmd_types numbers, gloo fallback → Going deeper.
- **§6 CP (most rewritten).** Why, the 4-GPU toy, the book club mapped (pages = tokens, notes = K/V, characters =
  heads) onto all-gather, ring and Ulysses, each saying what it moves and when it can hide; four questions for CP;
  plain reading + plug-in for the ring-overlap rule and the byte formula; Llama 3 / LoongTrain / TorchTitan
  measurements, balancer class names and hybrid flags → Going deeper.
- **§7 Kolibri at 262k.** Setting, the two layer types as a list, a window-2 halo toy before the 1 MiB halo; side
  derivations, global-layer FLOPs, Motif 3 and Kolibri-SFT details → Going deeper.
- **§8 Positions.** RoPE defined; a concrete rank-1 example from the figure; a `cu_seqlens` example matching the
  figure; kernel list and Megatron mask flags → Going deeper.
- **§9 History.** A five-step Layer-1 summary; the 2018–2026 table → Going deeper; "The 2026 defaults" kept visible.
- **Drill.** A Short answer in all 8 answers; long sentences split; redistribute transitions as a list.
- **Recap.** Rewritten (≤ 2 sentences, ≤ 1 number per point, all hrefs kept); 8 terms added to Words to know
  (column/row-parallel linear, f and g, async TP, loss parallelism, DeviceMesh/placement, ring attention, GQA).
- Figure captions now open with what to look at. JS Player labels left as they were (already plain).

## Technical issues
- [fixed] G10: "≈ 20k for MHA on H100 over InfiniBand" stood next to the causal formula with no basis → added
  "with attention at about half of the H100's 989 TFLOP/s peak" (2 × 0.49 × 989e12 / 50e9 ≈ 19.4k, the same
  ~49%-of-peak as Kolibri's 1.1 PF on B200; it also equals the paper's no-mask F/B at peak, 19.8k).
- [fixed] §7 and G11: NVLink "free in this stage because EP was dropped" → "has room to spare". Lesson 24 says
  that without EP the expert FSDP gathers ride NVLink (≈ 547 GB per step), i.e. ≈ 0.6 s of a ≈ 47 s step.
- [clarified] "NCCL 680–840 GB/s … raises these by 10–30%": the exact factors are 900/840 = 1.07 to 900/680 = 1.32
  (+7% to +32%); both shown, "roughly 10–30%" kept.
- [clarified] the "four questions" now state that ring/all-gather bytes per rank grow with the whole sequence
  length, Ulysses bytes only with tokens per rank (the original never said this explicitly).
- [checked OK] "The paper measured [AG + RS] slightly slower": Korthikanti et al. §6.2 says "the execution of
  reduce-scatter and all-gather combined is slower than an all-reduce alone". Also 5×, 29.0–32.1% throughput,
  54.2% vs 42.1% MFU (54.2% is the 530B run with 8-way DP on 2,240 GPUs).
- [checked OK] Llama 3 "60 MiB per layer per rank, ≈ 1.3 ms": Llama 3 Table 4 has TP8 × CP16 × PP16 × DP8 at
  131,072 tokens → one KV head per GPU, 131,072 × 512 B = 64 MiB, 15/16 = 60 MiB; 62.9 MB / 50 GB/s = 1.26 ms;
  "≈ 10 ms of attention" fits 380 TFLOP/s/GPU (≈ 4.4e12 forward FLOPs per rank). Derivation added to Going deeper.
- [checked OK] async TP gains (~29% / ~20% forward, ~8% end to end, 64 H100, Sept 2024) against the PyTorch post.
- [checked OK] PyTorch 2.13 source: CP `rotate_method` default ALL_GATHER, `convert_to_f32=True`,
  `enable_load_balance=True`; `_AllToAllRotater` sends to rank + 1 (a ring); the three load balancers exist;
  `dist.all_gather_single` / `reduce_scatter_single` exist.
- [checked OK] TP: 252 MB message; 377 MB per all-reduce at TP4; 1.51 GB/layer; 393,216 tokens = 8 micro-batches
  per TP4 group; 604 GB/GPU/step, 0.67 s; 302 GB attention-only; 12.6 GB logits; padding 50,257 → 51,200 and
  128,000 / 8 = 16,000 = 125 × 128.
- [checked OK] SP: 13 vs 4.25 sbh (3.06×); sbh = 67.1M; 872 vs 285 MB; 69.8 vs 22.8 GB over 80 layers.
- [checked OK] async-TP model: 1,792 outputs, 2,688 tiles, 18.2 waves vs 4.54 per chunk, gather 188.7 MB in
  209.7 µs, 19 vs 20 waves, 494.7 vs 300 µs = 1.65×, 15 µs per wave = 73.6% of per-SM peak.
- [checked OK] R: 72h² FLOPs breakdown; (2/9)(t−1)F/(hB); Kolibri c_L = 5.26e8 reproduced from KOL; R = 0.234 /
  0.545 (40% MFU), 0.35 / 0.82 (60%), 0.26 by the dense rule; break-even 12.5 (dense) / 13.8 (real, widget)
  on NVLink, 1.64 across nodes; Llama 405B 0.091 / 0.817; Llama 70B 0.166 with real FLOPs; intensity caps
  427 / 233 / 122 / 122 against the 281 ridge; ≈ 7 GB/GPU = 78.1B / 128 × 12 B (Muon).
- [checked OK] CP: 67.1 GB and 268 GB layer inputs; 2 KiB / 12 KiB per token; halo 1 MiB = 1.17 µs; ring 469.8 MB
  = 0.52 ms; Ulysses 763.4 / 822.1 MB = 0.85 / 0.91 ms; SWA 4.12e11 FLOPs = 0.375 ms; global 1.056e14 = 96 ms
  (Ulysses 0.95% of it); ring threshold 204 / 3,667 tokens; ring-figure work 2, 6, 10, 14 vs 8 (2P − 1 = 7);
  cp_sim 136 / 904 / 520; dense mask 6.87e10 entries = 68.7 GB bool / 137 GB bf16; +84% = 15,850 / 8,610;
  47 s/step = 13 h / 1,000.
- [checked OK, rounding] "2.3–2.5×" (Ulysses vs SWA compute): exactly 2.26–2.44× with 0.375 ms; 2.3–2.5× follows
  from the displayed 0.37 ms, and the widget shows 2.4×. Left unchanged.
- [to verify] figures dated after my knowledge or not checkable here: Motif 3 (setup, 3.54×), TorchTitan
  spmd_types +42–46% (DevLog, Aug 2026), June 2025 async-TP benchmark 1.09× / 1.16×, TorchTitan CP MFUs
  25.66 / 12.05 / 36.11 / 32.64%, LoongTrain 1.8×, HF playbook ~43%. None looks wrong.

## Cross-lesson notes
- h3 numbering is inconsistent across the section: 19, 23 and 24 number their h3s, 20 and 22 do not. I numbered
  L21's (1–9) because its Start-here and cross-references name sections by number. Worth unifying.
- L24 says NVLink in the 262k stage carries the expert FSDP gathers (≈ 547 GB/step); L21 no longer calls it "free".
- Consistent with other lessons: 488 GB/GPU/step EP all-to-all (L23, L24); the attention-only TP convention of
  L24's planner ("TP bytes are half Lesson 21's dense count") = 302 GB; 12 B/param (Muon) state as in L20; NCCL
  busbw 680 (ring) / 840 (NVLS) GB/s from L16's table.
- Terms L21 leans on that earlier lessons must define: all-to-all, NVLink domain (L17), copy engines and
  SymmetricMemory (L18, linked), wave quantization (L07), MFU.
- New link added: `#t17` (Lesson 17) in the Start-here vocabulary.

## Final checker line
```
visible words 6743 -> 8972 | collapsed words (details) 1903 -> 3549 | details.more blocks 16 | .deep boxes left 0
visible sentences: avg 12.2 -> 11.9 words | >30 words: 11 -> 0
PASS (no blocking errors)
```
No warnings. Headless-Chrome render of the page with this chunk: no console errors, all figures and widgets drawn.

---

# Lesson 22 review: Pipeline parallelism (from GPipe to DualPipe)

## The lesson in plain words
Pipeline parallelism gives each GPU a block of consecutive layers (a stage) and passes activations forward and
gradients backward between neighbours with point-to-point send/recv, so it needs little bandwidth and can span
slow inter-node links. Because stage k must wait for stage k − 1, the batch is cut into m micro-batches that
stream through the stages; while the pipeline fills and drains, every GPU still idles for (p − 1) forward-plus-
backward steps, so the step is (p − 1)/m longer than the pure compute (4 GPUs, 8 micro-batches: 9 idle units
against 24 of work, 37.5%). 1F1B keeps GPipe's bubble but caps the first stage's memory at p micro-batches, which
is one micro-batch's activations for the whole model. Interleaving divides the bubble by the number of chunks per
GPU (more messages, a bit more memory), zero bubble splits the backward into the urgent input gradient and the
postponable weight gradient and fills gaps with the latter, and DualPipe pairs one micro-batch's forward with
another's backward so an MoE all-to-all hides under compute. A pipeline also runs at the pace of its slowest
stage, and a 128k-vocabulary head can cost several layers (3.74 for Kolibri-1), so split by measured cost. Two
neighbours that both call a blocking send first deadlock; even/odd ordering or batch_isend_irecv fixes it.
Kolibri-1 needs none of this: its sharded state is ~7 GB per GPU and a pipeline would add a bubble or thin out
its expert GEMMs.

## Why it was hard (diagnosis before editing)
1. Formula before picture. "The bubble, counted" opened with symbols ("forward time t_f and backward time t_b per
   micro-batch per stage ... that costs (p − 1)·t_f") although the figure just above shows a 4-GPU, 8-micro-batch
   toy that can be counted by hand.
2. Three meanings of "B" in one section: "B, the input gradient" (Zero Bubble paper), "in the simulator below the
   split input-gradient pass is called I, to keep "B" for the full backward", and DualPipe's
   "(PP/2 − 1)(F&B + B − 3W)" with B = full backward. The comparison table mixed both; the R12 answer said
   "Split B into I and W ... check (p − 1)(T_F + T_B − T_W)", with T_B meaning I.
3. Paper results and provenance inline: "In their 3,072-GPU run, PP needed an effective bisection bandwidth of
   892 GB/s, against 12.9 TB/s"; "For a 1.5B model with p = 8 and m = 24, it measured bubble rates (share of
   wall-clock) of 24.3% for 1F1B, 10.6% ...".
4. No single place said, for every schedule, what it changes vs 1F1B, why that helps and what it costs; the end
   table had formulas only ("(PP/2−1)(F&B+B−3W) | PP + 1 chunks | 2×").
5. "Why" missing before the numbers: "Under 1F1B, GPU 0 holds p micro-batches" (why the first stage?), "The head
   alone equals 3.74 layers" (why is a narrow model's head heavy?), "If both call a blocking send first, both
   wait forever" (no step-by-step toy).
6. Undefined words: flush (tooltip only), bisection bandwidth, makespan, critical path, coalescing, head-of-line
   blocking, MTP module, arithmetic intensity / ridge, recompute (Lesson 26 comes later); API minutiae
   (`_p2p_ops`, `_batch_p2p`, `batch_p2p_comm`, Megatron flags) in the main path.

## What changed
- Lede cut to 3 plain sentences; new Start-here box (big idea, 3-part map, 5 questions, 6 assumed terms); one
  `In short` line after every teaching h3 (8); a `Short answer` line in each of the 4 drill answers.
- Analogy: fixed the interleaving mapping (each worker staffs several short stations, a car passes each worker
  more than once) and added an explicit mapping (station = GPU, car = micro-batch, paperwork = weight gradient).
- §1 Stages: 16-layer / 4-GPU toy before the symbols; P2P and flush defined in their own sentences; Megatron
  bandwidth numbers to Going deeper (Layer 1 keeps "about 14× less"); old `.deep` box converted to
  `details.more` together with the PipeDream history; new "four questions" table for PP.
- §2 Bubble (most rewritten): counted on the toy first (fill 3, drain 6, step 33, idle 9 per GPU, with a per-GPU
  idle table showing that every GPU idles 9 units in different places), then the symbols, then the formula with
  a plain reading and plug-in lines (37.5% → 9% at m = 32, 19% with v = 2). The two-denominator trap uses the toy
  (37.5% vs 27%). A14 example gets a Goal and Takeaway; MFU defined there. "Why not raise m" split into a list
  plus a plugged-in Llama 3 line; Narayanan's step model and the 16K-GPU details to Going deeper.
- §3 Schedules (most rewritten): new overview table (GPipe, 1F1B, interleaved, looped BFS, zero bubble,
  DualPipe/V: what changes vs 1F1B, why the bubble shrinks, what it costs, toy bubble from the simulator).
  Interleaving explained on p = 4, v = 2 with "why /v"; costs as a list. Zero bubble: notation unified (I = input
  gradient, B = full backward, paper's B noted), FLOP split to Going deeper, new ZB-H1 formula block with reading
  and plug-in (3 vs 9 units on the toy), ZB-V route and "why" spelled out. DualPipe: why (1:1 comm/compute → GPU
  idles half the time), mechanism as a 3-item list, DeepSeek setup and README formula to Going deeper. Paper
  measurements, DualPipeV "2×" counting and newer schedules to Going deeper; symbol legend under the full table.
- §4 Memory: "why the first stage" before the arithmetic; formula reading; example Goal/Takeaway; tricks as a list
  with recompute defined.
- §5 Balancing: why the slowest stage sets the pace; why a narrow model with a big vocabulary has a heavy head;
  why global layers cost more; a 5-stage Kolibri toy (13.7 vs 10.7 layer-units, ~28%) before the figure; head
  arithmetic, Llama 3 quote, Megatron flags and the vocabulary-parallel paper to Going deeper.
- §6 P2P: TP/SP copy-avoidance as a list; example Goal/Takeaway; deadlock told on a 2-GPU toy (rank 2/rank 3)
  before the fixes, with the measurement machine named; fixes renamed "take turns" / "post everything at once";
  docstring details and other overlap methods to Going deeper; coalescing and head-of-line blocking defined.
- §7 Practice/Kolibri: tldr, table intro, PaLM row clarified, efficiency-number note in Going deeper; Kolibri
  argument restated against the official mesh, the micro-batch trade-off made explicit (m = 2p with today's
  micro-batches vs m = 6p with one-sequence micro-batches that thin the expert GEMMs); state arithmetic, GEMM
  intensity and the R19 remark to Going deeper.
- §8 Simulator: three numbered rules, makespan defined, test list as bullets; code untouched.
- Recap rewritten in plain words (all hrefs kept); 7 terms added to "Words to know" (Stage, Flush, GPipe,
  Makespan, I and W, DualPipe/V, Even/odd ordering). P1 warm-up step label simplified; PY_SPLIT caption says
  which B the code means.

## Technical issues
- [fixed] Notation clash: the input-gradient pass was "B" (Zero Bubble paper) in the ZB list, the table and the
  R12 answer, while "B" meant the full backward in DualPipe's formula and in the simulator. The R12 answer mixed
  both in one sentence. → The lesson now writes I / T_I for the input gradient everywhere (table:
  (p−1)(T_F+T_I−T_W), "≈ 0 if T_F=T_I=T_W"), and quotes the paper's T_B form in notes. Evidence: the hands-on
  README already writes "(p−1)(T_F + T_I − T_W) (the ZB paper writes T_B for the input-grad time)"; the
  simulator legend says "input-grad I"; the README formula ZB1P (PP−1)(F+B−2W) with B = I + W equals
  (p−1)(T_F+T_I−T_W).
- [fixed] PaLM row: "12-way model parallel × 256-way FSDP" multiplies to 3,072 chips, not the 6,144 in the
  Hardware column. → "inside each 3,072-chip pod; 2 pods, data parallel" (PaLM trained across two TPU v4 pods
  without pipeline parallelism).
- [fixed, minor] A14 drill derivation said only that the last stage idles at the fill and the first at the drain;
  added that every GPU idles the same total (p − 1)(t_f + t_b) (the new idle table shows GPipe's split
  0/9/0, 1/6/2, 2/3/4, 3/0/6 on the toy).
- [added, consistency] Megatron 1T "52% of peak" counts recompute FLOPs; Lesson 01 gives ≈ 39% as MFU. Noted in a
  Going-deeper block under the table rather than changing the cell.
- [to verify] Zero Bubble "up to 23% ... 31% with relaxed memory": matches the arXiv abstract as I remember it;
  the ICLR camera-ready may quote different figures. Not changed.
- [to verify] ZB paper bubble rates for the 1.5B model (24.3 / 10.6 / 15.9 / 4.3%), TorchTitan +30%
  (Llama 3.1 405B, 512 GPUs, FSDP4 × TP8 × PP16), Looped BFS "up to 43% for 52B", Nemotron-4 "42.4 → 41.0%",
  Kimi K2 quotes: plausible and internally consistent, not re-fetched.
- [to verify] P2P step label "A blocking send returns only after the peer has posted the matching receive (gloo
  and NCCL both work this way)": the hands-on test shows the naive order hangs on gloo every time, but I did not
  check gloo's transport source for the exact rule.
- [checked OK] Toy p = 4, m = 8, t_f = 1, t_b = 2 (pp_sim): makespan 33, 9 idle units per GPU, 37.5% of ideal,
  27.27% of wall-clock; interleaved v = 2 18.75% (GPU 0 peak 5.5 = 1.375×), looped BFS 18.75% (peak 8), ZB-H1
  12.5%, ZB-V 6.25% (start-up skew), DualPipeV 12.5% (peak 4.5).
- [checked OK] A14: 7/32 = 21.9%, 7/39 = 17.9%, 7/128 = 5.5%, 7/135 = 5.2%; 0.45 × 2.25 = 1.01 PFLOP/s;
  45%/1.219 = 36.9%, 45%/1.055 = 42.7%; 1 + 7/32 = 1.22×. Simulator: 21.88 / 5.47 / 7.29 / 3.65 / 7.29%.
- [checked OK] Llama 3: 2,048 × 8,192 = 16.8M tokens; TP8 × PP16 × DP64 = 8,192 GPUs; 15/32 = 47%; v = 8:
  15/256 = 5.9%, 15/128 = 11.7%.
- [checked OK] ZB FLOPs: T_I + T_W = sbh(48h + 8s) = 2·T_F; ZB-H1 = (p−1)(T_F+T_I−T_W) is ⅓ of 1F1B at equal
  passes; torch 2.13 `_get_1f1b_rank_ops` delays W by `num_1f1b_microbatches = rank` (so "GPU d runs W d
  micro-batches late" is right).
- [checked OK] DualPipeV peak p + ½ stage units = (PP + 1) chunks of L/PP layers, consistent with the README.
- [checked OK] Memory: 34 · 8,192 · 8,192 / 8 = 285 MB; 80 × 0.285 = 22.8 GB; 32 × 10 × 0.285 = 91 GB;
  × 1.21875 = 27.8 GB; 15 × 2.85 = 42.8 GB; 8.5 × 2.85 = 24.2 GB. Korthikanti 530B: 2,048 × 20,480 × 35 × 2 B =
  2.94e9 B = 2.73 GiB.
- [checked OK] Balancing with the course's KOL constants: average layer 5.26e8 FLOP/token, head 6·2,560·128,000 =
  1.966e9 → 3.74 layers; global 9.80e8 vs SWA 4.13e8 → 2.37×; logits 4.19 GB; p = 5: equal +27.8%, Llama rule
  (sizes 9, 11, 11, 10, 9) +20.5%, cost-balanced (11, 11, 11, 11, 6) +0.34%, p = 16 best +66.7%. Llama-3-70B head
  1.14 layers, 405B 0.63.
- [checked OK] P2P: 8,192² × 2 B = 134 MB; 16.8 MB / 50 GB/s = 0.34 ms; layer forward 2 × 0.856B × 8,192 = 14.0
  TFLOP + causal attention 1.10 TFLOP = 15.1 TFLOP, 1.89 TFLOP per GPU, 2.1 ms at 0.9 PFLOP/s, 21 ms per 10 layers,
  1.6%; 2-layer chunks 4.2 ms (8%, 5× as often); without SP 2.68 ms = 64%.
- [checked OK] Kolibri vs official mesh (EP8 × FSDP16 × DP6, dense FSDP128): every parameter sharded 128 ways →
  0.61B per GPU × 12 B (Muon) = 7.3 GB; 4,608 / 768 = 6 sequences per GPU per step → m = 6p (one-sequence
  micro-batches) or 2p (today's 3-sequence micro-batches); (p − 1)/(6p) = 12.5% / 14.6% → 1/6; expert tokens
  3 · 16,384 · 8 · 6 / 384 = 6,144 → 2,048; down-projection intensity 399 → 353 FLOP/B; ridge 2.25e15 / 8e12 = 281.
  The tech report gives the layout, not the reasons (consistent with Lesson 24).
- [checked OK] Megatron 2021 bandwidth ratio 12.9 TB/s / 892 GB/s ≈ 14×.
- [checked OK] Hands-on: `pytest Training/T22_pipeline` → 55 passed on CPU (run with caches disabled; folder
  unchanged); `pp_sim.py --compare --p 4 --m 16 --v 2 --a2a 1.0` → DualPipeV +28.1%, ZB-V +72.9%, 1F1B +97.9%.
- [checked OK] torch 2.13 source: `batch_isend_irecv` docstring ("does not matter and will not cause
  deadlocks", same-peer ordering, `set_device`, first-collective rule) and the `_batch_p2p` comment
  ("Coalescing serializes ops on a single CUDA stream ... head-of-line blocking").

## Cross-lesson notes
- Lesson 24 (§ "No TP, no PP") says "with GA = 2 there are only two micro-batches, so even PP2 idles (p−1)/m = 50%".
  Lesson 22 (and its original text, "R19's shorter version ... overstates it") argues that with PP each pipeline
  gets 6p sequences per step, so m = 2p with today's 3-sequence micro-batches (PP2: 25%) or m = 6p with
  one-sequence micro-batches (PP2: 8.3%, but thinner expert GEMMs). Lesson 24 should use the same argument.
- Notation: Lesson 22 now writes I / T_I for the input-gradient pass (the Zero Bubble paper's B) and B for the full
  backward (DualPipe, simulator). Lessons 23/24 should follow it if they quote ZB or DualPipe formulas.
- Megatron 1T "52% of peak" is HFU-like (Lesson 01: ≈ 39% as MFU); any other lesson quoting it should say so.
- Terms Lesson 22 assumes: TP/SP (L21), FSDP (L20), MoE all-to-all (L23, a forward reference, defined in the
  Start-here box), recompute (L26, defined inline). Kolibri state ≈ 7.3 GB/GPU matches L23 and L24; the P2P
  example (16.8 MB, 0.34 ms) matches L17.

## Final checker line
```
visible words 5557 -> 8162 | collapsed words (details) 822 -> 2160 | details.more blocks 14 | .deep boxes left 0
visible sentences: avg 13.2 -> 12.1 words | >30 words: 13 -> 0
PASS (no blocking errors)
```

---

# Lesson 23 review: Mixture-of-Experts systems

## The lesson in plain words
An MoE layer gives each token only a few of many small expert networks. That makes it cheap in FLOPs but expensive
in data movement. With expert parallelism (EP), each GPU owns some experts, and every token makes a round trip to the
GPUs that own its experts. That trip is a dispatch all-to-all out and a combine all-to-all back. Backward repeats both,
and Kolibri's recompute adds one more: five per layer per micro-step, about 1 GB each per GPU, about half a terabyte per
step. That is why EP stays inside the 8-GPU NVLink node, and why dedup (one copy per destination GPU, not per expert)
matters: it saves about a quarter of the bytes. The forward exchange lasts longer than the expert math it serves (the
balance test C/B ≤ 2n fails), so it must hide behind attention, the shared expert, a second chunk or the backward pass.
Thin experts (width 512) cap the down-projection at 427 FLOP/B and make the glue memory-bound, so grouped GEMMs,
device-side offsets and fused kernels matter. Every MoE pass waits for the busiest GPU, so balance is a systems
problem. Kolibri sets each expert's bias to the exact fair-share quantile of its routing margins over the whole step
(EQB: two 256-bin all-reduces, possible because the logits are bf16) and adds a per-micro-batch correction (LEI).
Memory goes to activations, because every token is copied six times, so Kolibri recomputes the MoE FFN and the
dispatch; expert weights are stored 3 per GPU and gathered over a rail, and the NIC carries about 132 GB per GPU per
step. Router numerics (bf16 ties), observability, framework knobs, expert placement and upcycling complete the picture.

## Why it was hard
1. **No picture of one token before the machinery.** Section 1 opened with "Start with the math, then follow it onto
   the hardware" and went straight to a formula with nine symbols (x, W_r, z, b, σ, W1, W2, W3, TopK). The learner
   never followed one token through route → dispatch → expert → combine in plain words.
2. **Expert parallelism was never framed by the four questions.** What a GPU keeps, what it sends, when, and on which
   wire were scattered over sections 2, 4 and 7 ("dp_replicate = 6, edp_shard = 16, ep = 8", "≈ 53 + 71 GB").
3. **The two hardest results were formulas without a reading.** Dedup: "r_dedup = (P − 1) · (1 − C(E − E/P, k) /
   C(E, k))", with no sentence saying what the binomial ratio means. Balance point: "C/B ≤ 6dn/3d = 2n", then
   "6n / (4 × 3.88/6) ≈ 1,190" and "2,038 … about 2,370", with no plain statement of what is compared with what.
4. **Number density.** Typical paragraphs carried 5–9 numbers with provenance tags inside the sentence: "Padding costs
   about half a tile per expert per GEMM: 1–2% at 6,144 tokens per expert, 8–17% at 768 (BM = 128–256)."
5. **Catalogue sections in the main path.** Section 6 opened with a 7-row method table (GShard, ST-MoE,
   DeepSeek-V2/V3, Qwen, Kimi K3, EQB) before the one idea Kolibri uses. Section 9 was a flag table, a placement survey
   and an upcycling checklist with paper results ("94.3% of the force-balanced ideal, 1.49× over no balancing,
   inter-rank imbalance 1.30–4.01 → 1.01–1.04").
6. **Vocabulary assumed, and a wall of drills.** all-to-all, rail, reduce-scatter, ridge point, TMA descriptor, CLC,
   wave, CUDA graph, Shard(0) appeared without a plain definition near first use. Twenty drills (about 27,000
   characters) sat in one block inside section 9's range, so section 9 exceeded the chat-bubble cap (31,951 chars).

## What changed
- **Start here** box (≈ 229 words): the big idea (three costs), how the lesson is built, 5 questions, 5 assumed
  terms (all-to-all, NVLink/NIC, rail, all-gather/reduce-scatter, micro-step/GA). Lede cut to 3 sentences; the
  hospital analogy gained one line for dedup ("a patient who needs two specialists in the same building rides there
  once").
- **In short** line after every teaching `<h3>` (9), and a **Short answer** line in every drill (20).
- **§1** now starts with one token's trip on the figure's own toy (4 GPUs, 16 experts, top-2): route → dispatch →
  expert GEMMs → combine, then names EP; the formula follows, with a plain reading. Worked example got Goal/Takeaway;
  the code intro names the measurement machine (RTX 4080 Laptop); the trap is a numbered list.
- **§2** (most rewritten): a **four-questions table** for EP on the toy (1,000 tokens per GPU: 1,500 rows out, 1,350
  with dedup, 500 vs 125 rows per expert) and on Kolibri; dedup explained as "pick one of the 7 other GPUs; it is
  skipped with probability C(336,6)/C(384,6) = 0.446 ≈ (7/8)⁶" before the formula, which now has a plain reading and
  a plugged-in line; the balance point is built from one (token, expert) pair (7.9 MFLOP of work vs 7,680 bytes that
  take 10.5 ns, in which the GPU could do 12.6 MFLOP), then the formula block, then the worked example with Goal,
  explicit threshold formulas and a takeaway. NVLink-vs-nodes and separate-mesh details moved to Going deeper.
- **§3**: AI cap explained per row (2 × 512 × 2,560 FLOPs vs 2 × 512 + 2 × 2,560 bytes) with a formula block; the
  CUTLASS/TMA/CLC, padding rules, wave arithmetic, remaining syncs and the glue byte count moved to Going deeper; table
  kept visible with a how-to-read line.
- **§4**: five overlap methods as a plain list; DualPipe bubble, Megatron flags, Comet numbers and megakernel names in
  Going deeper; caption tells what to look at.
- **§5**: plain reading of the capacity formula (fair share 128 + 32 spare slots); history (Switch, ST-MoE,
  MegaBlocks, CF up to 11, DeepSeek-V2, HybridEP) to Going deeper.
- **§6** (catalogue): Layer 1 keeps the two reasons, three families of fixes (loss term, selection-only bias, quantile
  balancing), the margin with a plain picture, the distributed problem and EQB's counting trick, LEI in plain words;
  the 7-row method table, LEI's formula, the ablation table and Kolibri's layer-0–1 numbers moved to Going deeper. New
  Going-deeper note on why an exact quantile is not an exact load.
- **§7**: the mesh read "from the inside out" as a list; activations as a list; receive buffers and the 262k-stage
  source conflict to Going deeper; rail worked example got Goal/Takeaway.
- **§8**: Switch numbers, framework defaults, hands-on dtype note, the torch docstring and other non-determinism
  sources to Going deeper; signal table kept visible.
- **§9** (catalogue): short Layer-1 summaries (three walls of knobs, why placement matters more for inference as a
  list, four things to plan when upcycling); the flag table, EPLB/UltraEP/MoonEP details and the full upcycling
  checklist in Going deeper.
- **Drills**: split into three blocks closing each part (H1–H8 after §4, H3/R14/H4/H5 after §6, H10–H15 after §9),
  ids, summaries and qids unchanged; enumerations turned into lists, long sentences split.
- **Hands-on**: scripts as a list (commands and values unchanged). **Recap**: ≤ 2 sentences and ≤ 1 number per point,
  every href kept. **Words to know**: +5 terms (shared expert, dispatch/combine, dedup, MaxVio, routing margin).
- Numbers: visible words 7,826 → 8,704 (Layer 1 gained the toy, the four-questions table and plain readings, lost the
  catalogues), collapsed 4,355 → 7,726, 19 Going-deeper blocks, sentences > 30 words 28 → 0. Largest h3 range
  (chat bubble) 31,951 → about 20,400 characters.

## Technical issues
- [fixed] Balance threshold "about 2,370 with the recompute" → 24n / (8 × 3.88/6) = 2,378 ≈ **2,380**. Same
  assumption as the 2,038 figure (1-byte FP8 forward and recomputed dispatch, BF16 combine and backward). With MXFP8
  scales both drop slightly (2,029 / 2,359). The checker's "2370 lost" warning is this deliberate correction.
- [fixed] "2n = 1,024. Kolibri fails, even at peak": the qualifier was backwards. A higher achieved FLOP/s makes the
  test harder; the most favourable listed case is 50% of peak (C/B = 1,541), which still fails. Now: "fails in every
  case above, even the most favourable one (1,541)".
- [fixed] H14 "1.18B parameters, about 16 GB including fp32 master, momentum and gradients" did not match §7's
  convention (610M → 7.3 GB = 12 B/param, which gives 14.2 GB). 16 GB holds only with the bf16 copy resident
  (14 B/param = 16.5 GB), which is exactly the point of the answer (no expert FSDP). Made "a resident bf16 copy plus
  fp32 master, momentum and gradients (14 B per parameter)" explicit.
- [fixed] H15 "E must divide EP (384 fits 8–64 but not 72)": divisibility was stated backwards and "8–64" suggests
  every size in the range (40 and 56 do not divide 384). Now "E must be divisible by EP (384 fits EP 8, 16, 32, 48 or
  64, but not 72)", as in §9.
- [fixed] H4 "(λ = 1e-5, τ = 1)" while §6 says "c = 1 (the TR calls the clamp τ, unrelated to the threshold τ_t)":
  H4 now says "clamp c = 1, which the TR calls τ".
- [fixed, coordinator request, verified] "≈ 132 GB on the NIC" was attributed to "3 gather passes plus 2
  reduce-scatters" (rail example step 4, H11) and to "Expert FSDP on the rail" (recap). It is the whole per-GPU NIC
  traffic: 3 × 18.3 + 2 × 36.6 (expert + dense FSDP) + 4.1 (DP6 all-reduce) = 132.2 GB, 94% expert FSDP. Reworded in
  all three places. 2.644 s / 5.94 s = 44.5%, so "45%" holds.
- [fixed, coordinator request] DualPipe bubble (PP/2 − 1)(F&B + B − 3W): now states B = a full backward chunk and
  W = its weight-gradient half (Lesson 22's notation, I = input-gradient half), in §4's Going deeper and in H8.
- [fixed] "a grouped GEMM for down: 2.32 TFLOP, about 1.9 ms" (H1) read as if the down-projection alone were
  2.32 TFLOP; 2.32 TFLOP is gate + up + down. Now "The two GEMMs total 2.32 TFLOP".
- [clarified] EQB's margin uses the (K+1)-th largest biased logit as each token's bar. That classifies the current
  routing exactly, but an expert outside a token's top-K must beat the K-th largest to enter, and all biases move at
  once. The hands-on (eqb.py, margins_bf16) uses the same bar and says "roughly". Added a Going-deeper note: these
  effects, ties, the one-step lag and the hands-on's fp32-select/bf16-margin mismatch explain MaxVio 12.9 → 0.32
  rather than 0. Method description unchanged.
- [to verify] "0.45 ms of attention core" (glue estimate): the SWA attention core is 0.61 TFLOP per GPU per layer,
  which gives 0.45 ms only at ~60% of peak (0.39 ms at the 70% used for the GEMMs, 0.51 ms at 1.2 PF). The efficiency
  assumption is unstated; the 41% conclusion holds for any of them within ±2 points.
- [to verify] Caption "DeepEP V2 needs 4–6 SMs for V3-like training, down from 24" vs H8 "DeepSeek-V3 used 20 of
  132". Both can be right (paper: 20 SMs; DeepEP V1 default: 24), but a reader may see a contradiction.
- [to verify] Post-cutoff sources I could not check: DeepSeek-V4's design rule, Kimi K3's 1,000-bin histogram,
  UltraEP, MoonEP, DeepEP V2/V2.5 figures, TorchTitan removing expert TP (April 2026), RFC #5692, "torch 2.13
  docstring", the EQB paper's ablation. Left unchanged.
- [checked OK] Tokens per GPU per micro-step 4,608 × 16,384 / (768 × 2) = 49,152; router 2 × 49,152 × 2,560 × 384 =
  0.0966 TFLOP = 1.43% of a SWA layer's forward (6.76 TFLOP: attention 3.96, experts 2.32, shared 0.39); copies
  294,912; 6,144 rows per expert, 768 without EP; expert GEMMs 2.319 TFLOP = 1.93 ms at 1.2 PF; 1.51 GB dispatched.
- [checked OK] Dedup: C(336,6)/C(384,6) = 0.4463 ≈ (7/8)⁶ = 0.449; 4.43 GPUs, 3.876 remote, 5.25 naive; toy
  (E=32, P=4, k=4) 2.818 destinations = hands-on 2.82; EP16/32/64 remote 4.84/5.41/5.716 (+47% at EP64, 3.94 ms).
- [checked OK] All-to-all: 0.9755 GB/op (1.321 naive); 487.7 GB/step (660.6); 0.542 / 0.668 s = 9.1–11.2% of 5.94 s;
  1.951 GB forward per layer = 2.17–2.67 ms vs 1.93 ms; MXFP8 dispatch saves 94.5 GB/step.
- [checked OK] Balance: C/B 1,644 (1,541–1,849 at 50–60%; 2,500 at peak/900 GB/s; 45,000 on the NIC); thresholds
  6n/(4·r/k) = 1,189 and 18n/(7·r/k) = 2,038; one pair 7.86 MFLOP vs 7,680 B = 10.5 ns = 12.6 MFLOP at 1.2 PF.
- [checked OK] AI: down-projection cap NK/(N+K) = 426.7; ridges 281.25 / 562.5; AI at 6,144 rows 399.0, at 49,152
  rows 423.0; ridge crossing at 825 rows; gate+up AI 653.6; FP8 roofline gain 1.595× (limit 1.655×); padding
  1.0–2.1% / 8.3–16.7%; wgrad 20 tiles = 0.27 wave; 200 syncs → 10–60 ms = 0.17–1.0%; glue 220 KB/token → 1.80 ms
  vs GEMMs 6.15 TFLOP = 3.91 ms at 70% (5.13 ms at 1.2 PF), 41%.
- [checked OK] Overlap figure model: serial 9.13 ms (29.3% idle), shared overlap 8.81 ms (saves 0.32 ms), ping-pong
  6.82 ms; each all-to-all 1.336 ms; attention 3.30 ms.
- [checked OK] Capacity example 4,096 × 2/64 × 1.25 = 160; CF 1.25 at perfect balance = 20% padding; lab at σ = 0.6:
  expert MaxVio 3.31, GPU MaxVio 0.130, 1.13× slower; 393,216 tokens; 150 passes per micro-step. Re-ran
  router_capacity.py and eqb.py on CPU: 2.2% / 19.8% / 3.0% drops, 51.5% padding, MaxVio 12.89 → 0.32, 768 KiB,
  37.5 MiB — all as printed.
- [checked OK] EQB: 2 × 256 × 384 × 4 B = 786,432 B = 768 KiB; × 50 = 37.5 MiB; Kimi 1,000 bins = 1.46 MiB; 2¹⁶ bins
  = 128× EQB; kept margins 98,304 × 384 × 2 B × 50 = 3.77 GB; 75.5M × 384 = 2.90 × 10¹⁰ margins = 58 GB in bf16;
  MaxVio 5.38 → 6.4× fair share; LEI 18% (4.30 → 3.52) vs 25% against 4.71; ρ̃ clamp max = c·tanh(ξ) < c.
- [checked OK] Memory: 610.2M parameters per GPU (589.8M expert + 20.4M dense), 7.32 GB at 12 B/param, 2.44 GB fp32
  gradient shard, DP6 all-reduce 4.07 GB; activations 1.51 + 0.60 + 0.30 + 1.51 = 3.93 GB per layer, 196 GB per 50
  layers; layer input 251.7 MB; router scores 37.7 MB; receive 217.7k rows = 1.11 GB, worst case 2.01 GB; 450 and
  57,600 Muon matrices.
- [checked OK] Rail: 48 × 3 × 2,560 × 512 × 2 B = 377 MB, 354 MB on the NIC = 7.08 ms; reduce-scatter 755 / 708 MB =
  14.2 ms; 59.4 ms per layer per micro-step; per step 53.1 + 70.8 GB expert, + 4.2 dense + 4.1 DP6 = 132.2 GB =
  2.64 s; 94% expert; without EP 3.02 GB/layer, 151 GB/pass.
- [checked OK] NVL72: 6 experts × 50 layers = 1.18B parameters; expert-gradient all-reduce over 12 groups =
  2 × 11/12 × 4.72 GB = 8.65 GB ("about 9 GB"); 384/72 not an integer; 4.4% active (3.4576B / 78.103B).

## Cross-lesson notes
- **Drill layout (structural deviation, please confirm).** The 20 drills alone were ~27,000 characters inside
  section 9's h3 range (31,951 in total; ~36,000 with the new Short answers). No wording change could bring that under
  the cap, so the drill block is now three `.drill` blocks closing each part: after §4 (H1, R2, G12, A15, H14, H2, C3,
  H8), after §6 (H3, R14, H4, H5) and after §9 (H10, H6, H9, H11, H12, D10, H13, H15). Ids, summaries, qids and order
  within each part are unchanged; nothing in the page JS depends on a single drill block. The alternative would be an
  `<h3>` for the drills, which the spec forbids me to add.
- 132 GB / 45%: L23 now says "total NIC traffic, mostly expert FSDP", matching L19/L20/L24. 2.644 s / 5.94 s = 44.5%,
  so "45%" is right for 132.2 GB but would be 44% for any lesson that sums to ≤ 132.0 GB.
- The page's Kolibri panel (course head, "Traffic / GPU / step") says the EP all-to-all takes "0.54–0.70 s"; L23 and
  L33 say 0.54–0.67 s (900 GB/s peak vs 730 GB/s achieved). Minor, outside the batch.
- L31 and L34 quote the balance threshold 2,038 FLOP/B as (18n/7)/(remote/k), consistent with L23's no-recompute
  case; the with-recompute value (now 2,380) appears only in L23.
- L23 leans on: L16 (all-to-all, α–β model), L17 (NVLink vs NIC, rails), L18 (DeepEP transport), L20 (FSDP,
  all-gather/reduce-scatter), L21 (tensor parallelism, now linked from §2), L22 (DualPipe; B/W/I notation).

## Final checker line
```
visible words 7826 -> 8704 | collapsed words (details) 4355 -> 7726 | details.more blocks 19 | .deep boxes left 0
visible sentences: avg 13.8 -> 12.4 words | >30 words: 28 -> 0
WARN: 1 number(s) from the original no longer appear anywhere (move them to a "Going deeper" block instead of deleting): 2370
PASS (no blocking errors)
```
(The 2370 warning is the deliberate 2,370 → 2,380 correction above.)

---

# Lesson 24 review: Composing parallelism

## The lesson in plain words
Real training runs stack several kinds of parallelism (DP, ZeRO/FSDP, TP+SP, PP, CP, EP), and each one buys memory or
speed with its own traffic. What decides where a dimension must live is how often that traffic makes the GPU wait:
TP, CP and EP block every layer, FSDP runs every layer but can be prefetched, DP talks once per step. Because ranks
are numbered node by node, the innermost mesh axis stays inside a node, so the chattiest dimension goes innermost on
NVLink, FSDP goes in a node or on a network rail, and replicas and PP go outermost; a wrong order still runs, just many
times slower. Kolibri-1 is the worked case: EP8 is one node on NVLink, expert FSDP16 is one rail, DP6 is six replicas
across the spine, and no TP or PP is needed because the state fits and both would add cost. Every step then has a
critical path (the chain of waits), and imbalance, failures and overlap tricks all act on it. Finally a fixed
procedure (memory, data ranks, minimal model parallelism, placement, micro-batch and GA, link check, measure), backed
by an interactive planner, produces three plans on B200: HSDP for a 70B dense model, almost nothing for a 4B model,
and EP8 × PP4 × FSDP128 × DP8 for a 300B MoE whose GPUs get too few tokens to hide their weight traffic without PP.

## Why it was hard
1. **Everything at once, no plain line per dimension.** Section 1 opened on a six-column formula table; the symbols
   were packed into one 52-word sentence and N, t, p, c, v, m were never defined in this lesson.
   > "In the table, Ψ is the number of parameters a dimension shards, bp and bg are the bytes per parameter and per gradient on the wire, T is the tokens one GPU processes per micro-step, h is the hidden size and GA is…"
2. **The central rule had no small picture.** "Put the chattiest dimension on the fastest wire" went straight to a
   768-GPU mesh; nothing showed what a wrong order costs on a toy.
3. **Paragraphs with 4–8 numbers and provenance tags.**
   > "Over the 50 GB/s NIC it would be 9.8 s, longer than the whole 5.94 s step. Per layer, the forward dispatch plus combine (1.95 GB) takes 2.2–2.7 ms on NVLink against 1.9 ms of expert GEMMs (Lesson 23); on the NIC it would take 39 ms."
4. **API flags and tool history in the main path.**
   > "all-reduce only on the last micro-step (set_requires_all_reduce with set_is_last_backward), weights kept between the two micro-steps (set_reshard_after_backward(False))…"
5. **Very long sentences:** 20 visible sentences over 30 words, the longest 65 words (the "What to measure" list
   written as one sentence); the model answers were single 150–250-word paragraphs.
6. **Symbol clash:** η is the kernel-efficiency knob everywhere, but section 7 used it for the learning rate
   ("η·√(3,840/4,608) = 0.91η").

## What changed
- **Top:** new 2–3-sentence lede (defines Kolibri-1); Start-here box (223 words: big idea, 3-part plan, 4 questions, 5
  prerequisite terms); newspaper analogy kept and mapped explicitly (room = node, desk = GPU, bureau = replica, own
  phone line = rail, long-distance line = spine).
- **Every h3:** an "In short" line. Sentences over 30 words: 20 → 1 (an arithmetic line). 14 Going-deeper blocks.
- **§1 (most rewritten):** one plain line per dimension (DP, ZeRO/FSDP incl. HSDP, TP+SP, PP, CP, EP) before the
  table; "degree" defined; "how to read" mapped onto the four questions (keep / send / when-and-exposed / cost-and-wire,
  with exposed vs overlapped defined); symbols as a list including the previously undefined N, t, p, c, v, m, passes,
  Ψ_gathered; CP cell reworded (K/V bytes per token, per global-attention layer); r explained in words, hypergeometric
  count in a Going-deeper block; the three identities read in plain words before the formula, Kolibri plugged in.
  Every row and value kept. Link added to Lesson 19 §9 (the preview).
- **§2:** new worked toy: 16 GPUs in 2 nodes, TP8 × DP2 in both orders (0.12 s vs 1.8 s, about 15×) before Kolibri;
  device mesh, rail-aligned and oversubscribed defined; rank formula explained.
- **§3:** layout as a list; knobs as a list with the FSDP2 call names in Going deeper; "Why EP = 8" keeps one number
  pair per bullet (per-layer timings and FLOP/B to Going deeper); NVL72 paragraph → 4-sentence summary + Going deeper;
  "Why FSDP16 × DP6" bullets kept, numbers to Going deeper, scope of the byte totals stated.
- **§4:** TP reasons as a list (+ Going deeper with a caveat); PP rewritten as a bubble-vs-GEMM trade-off (cross-lesson
  fix below); "When PP becomes necessary" as two quantities; 262k hypotheses with one number each, planner numbers and
  the TR/model-card conflict in Going deeper; "What to measure" as a list.
- **§5:** critical-path chain as a two-level list; the bound promoted to a `.formula` with a plain reading and Kolibri's
  numbers; caption split and reconciled with Lesson 20's NIC-busy figure; DDP bucket "25 MB" → "25 MiB".
- **§6:** fingerprints as a list; packed documents defined; caption says what to look for.
- **§7:** steps simplified (batch arithmetic split), LR symbol fixed, tools and the 29.4/7.6/8.2-minute breakdown in
  Going deeper, the 7-vs-37-minute estimate explained.
- **§8:** critical batch and model parallelism defined; nested list for step 4; worked example framed with Goal and
  Takeaway (real step ≈ 1.6× the model's); planner caption split; MFU expanded at first use.
- **§9:** decision summaries before plans (a) and (c) and at the top of S2; Goal lines in the examples; S2's "why
  Kolibri's mesh fails", communication, bubble/MFU and failure arithmetic moved to four Going-deeper blocks; risks
  kept visible.
- **Drill:** a Short answer in all 14 answers; enumerations turned into lists; long sentences split; facts unchanged
  except the corrections below.
- **Recap:** 9 points rewritten (≤ 2 sentences, every href kept); 8 terms added (Degree, Innermost dimension, Data
  ranks, HSDP, Spine, Pipeline bubble, Straggler, Elastic training).
- **JS text:** MESH_LABELS[0] ("two views"), MESH_LABELS[3] (adds LM head), IMB_TXT.pack[0] (defines Σ lᵢ²). No
  planner code touched; backticks 124, `${` 233, backslashes 11, all unchanged.

## Technical issues
- [fixed, cross-lesson] **PP bubble for Kolibri.** "With GA = 2 there are only two micro-batches, so even PP2 idles
  (p−1)/m = 50%" (§4, G9, recap) → at a fixed 768 GPUs PP of depth p cuts the data ranks by p, so each pipeline runs 6p
  sequences per step. With today's 3-sequence micro-batches m = 2p (PP2: 25%, → 50% only as p grows); with one-sequence
  micro-batches m = 6p (8.3% at p = 2, 12.5% at p = 4, 14.6% at p = 8) but expert rows fall from 6,144 to 2,048 (399 →
  353 FLOP/B). The lesson's own planner agrees (PP2: GA 4 / 25% / 198 GB, over HBM; GA 12 / 8.3% / 107 GB). The 50%
  stays as the naive version in a Going-deeper block; now consistent with Lesson 22.
- [fixed] **TP4 argument assumed a fixed micro-batch.** "TP4 … GA rises from 2 to 8 … 9 gathers … 462 GB:
  communication-bound" is true only at b = 3. With TP+SP the activations per GPU fall ~4×, so b = 12 restores GA = 2
  (planner: NIC back to 132 GB, step 3.78 s vs 3.62 s); TP then still adds ~300 GB/step of per-layer NVLink traffic.
  Qualified in §4 and G9 ("at the same micro-batch"), caveat in Going deeper.
- [fixed] "TP … halves already-thin GEMMs (… 128 wide at TP4)": TP4 quarters them (512 → 128); reworded.
- [fixed] η used for the learning rate in §7 while η is the kernel-efficiency knob elsewhere → "LR × √(…) = 0.91 × LR".
- [fixed] "gathers its EP rank's 48 experts per layer (18.9 GB in bf16)": 18.9 GB is the whole 50-layer pass (377 MB
  per layer); reworded in §3 and T4.
- [fixed] S2 "30–35% … roughly 20–24M tokens per second": 30–35% MFU gives 19.6–22.8M tok/s; 24.2M is the planner's
  37.1% → "20–23M (24M at the planner's estimate)". "5–6 days per 10T" checks (5.1–5.9).
- [fixed] S2 "HSDP replicates 4.5B parameters of Adam state, 199 GB per GPU": 199 GB is total memory per GPU (Adam
  state 74.8 GB = 4.68B stored parameters × 16 B; 4.5B = the 3 resident experts × 64 layers) → reworded.
- [fixed] DDP bucket "25 MB default" → 25 MiB (PyTorch docs; Lesson 19 says MiB).
- [fixed, cross-lesson] **FSDP96 scope.** Lesson 24's 135.3 vs 132.2 GB = all NIC traffic (expert + dense FSDP + DP6
  all-reduce); Lesson 20's 130.7 vs 127.8 GB = expert traffic only, FSDP16 side including the experts' 3.9 GB share of
  the all-reduce (123.9 + 3.9). Both right; scope now stated in §3 and T4.
- [clarified] r "= 3.88 instead of 6" (§1) vs "3.88 … instead of 5.25" (§3): 6 copies per token without dedup, of which
  5.25 remote; explained.
- [clarified] the ≈3.5 remote nodes in S2's 54 KB/token estimate assume the 4-node routing limit (without it the
  planner counts 4.65, giving 249 GB); 249 × 3.5/4.65 × 0.8 ≈ 150 GB checks.
- [clarified] "7 minutes instead of 37": 37 = 29.4 down + 7.6 startup (excludes the 8.2 min of recomputed steps).
- [clarified] critical-path figure "98% NIC busy in a backward" vs Lesson 20's 60%: planner compute (3.35 s/step) vs the
  measured 5.94 s step; caption now says so.
- [checked OK, notation] Lesson 24 quotes no Zero-Bubble/DualPipe formulas; its F/B labels mean forward / full backward,
  consistent with Lesson 22's I/W/B notation. Bubble written (p−1)/(v·m) as in Lesson 22.
- [not re-verified, look plausible] external figures kept as is: async TP +12.6% at 70B (TorchTitan); torchft 82.3% at
  a failure every 60 s on 300 L40S; Gemini 2.5 ≈97%; Aleph Alpha blog −1.4% (16→128) and −6% (512); NVIDIA guide's
  DeepSeek-V3 TP2/PP16/EP64 on 1,024 GPUs; MXFP8 1.22–1.28× on 1,856 B200; NCCL 2.27 `ncclCommShrink`; PyTorch 2.15
  `shrink_group`; NVIDIA 70B recipe FSDP64/TP1/PP1.
- [checked OK] Kolibri table: EP 487.7 GB = 0.975 GB/op × 5 × 50 × 2 (r = 7·(1−C(336,6)/C(384,6)) = 3.876); expert
  FSDP 3 × 17.69 + 2 × 35.39 = 123.9 GB; dense 4.3 GB (0.61 GB/NIC/pass); DP6 2 × 5/6 × 2.44 = 4.07 GB; NIC 132.2 GB →
  2.64 s = 44.5% of 5.94 s; 93.7% expert.
- [checked OK] EP on NIC 9.75 s; per layer 1.95 GB → 2.17 ms at 900 GB/s, 39 ms at 50 GB/s.
- [checked OK] Down-projection intensity n·w·h/(n·w + w·h + n·h): 399 (6,144), 274 (768), 353 (2,048), 386 (4,096;
  fused gate/up 621); K/V projection cap at TP4 122 FLOP/B; BF16 ridge 2.25e15/8e12 = 281.
- [checked OK] NVL72: EP64 r = 5.716, 719 GB (+47%), 49,152 tokens/expert, 1.18B params, 14.6 GB Muon state, 8.95 GB NIC.
- [checked OK] FSDP96: 135.3 vs 132.2 GB; state 7.32 → 1.22 GB; 377 MB/layer → 23.6 / 3.9 MB chunks; FSDP768 ≈957 GB NVLink.
- [checked OK] 262k: EP 1,300.6 GB (2.67×), 547 GB NVLink without EP, NIC 77.3 GB either way, 4,096 tokens/expert,
  attention 82.6% of FLOPs (trainFlopsPerToken), 67.1 GB layer inputs, 46.8 s/step, 1.55 s NIC.
- [checked OK] Critical path: serial 6.53 s → 3.73 s with overlap; 5.94 − 3.73 = 2.2 s; NIC 73.1% busy; bound
  max(3.62, 2.64, 0.58) s; −37 GB (bf16 RS = half of 73.2 GB); −98 GB (FP8 on 2 of 5 all-to-all ops).
- [checked OK] Elastic: 640 × 6 = 3,840 (−16.7%); 7.2/GPU; 8/6 = +33%, 7.2/6 = +20%; √(3,840/4,608) = 0.913;
  38 × 45.3 min = 28.7 h = 5.6% of 511 h; 2 + 29/6 ≈ 7 min.
- [checked OK] Identities: 768 = 128 × 6; 8 × 16 = 128; 4,608 = 768 × 3 × 2; DeepSeek-V3 1,024/(2·16) = 32, 1,024/(16·64) = 1.
- [checked OK] 70B: 70.55B; 1.13 TB; 17.6 GB; 34·s·h·80 = 182.5 GB; 95 GB; 135 GB; 30.9 + 30.9 + 8.3 = 70.0 GB → 1.40 s vs
  3.47 s; TP8 417 GB; MFU 47.1%.
- [checked OK] 4B: 4.008B; 64 GB; 8.0 GB; 121 GB; 3.51 GB → 70 ms; 0.86 s; 45%.
- [checked OK] 300B: 299.3B / 20.85B; 36.2B gathered per pass; 299 GB → 6.0 s vs 2.41 s; EP64 249 GB NIC, 199 GB;
  0.715 GFLOP/token/layer fwd; 54 KB = (5,120 + 10,240) B × 3.5; memory 9.35 + 68.5 + 62.5 + 18.2 = 158.5 GB (19
  chunks); EP 249 GB, 0.78 GB/layer; NIC 17.5 + 35.1 + 4.1 + 5.4 = 62.1 GB → 1.24 s; 2,731 tokens/expert, 825 FLOP/B;
  bubble 9.4%; 2.77 s, 37.1%; LM head 3.93 GFLOP = 1.83 layers; 768 × 13.45 h → 0.097 failures/1,000 GPU-h, 2.52 h at
  4,096 GPUs (12.4 h at Llama 3's 0.02); 299B × 12 B = 3.6 TB; Young √(2 · 30 s · 9,072 s) = 12.3 min.

## Cross-lesson notes
- **PP bubble (Lesson 22):** Lesson 24 now matches Lesson 22's both-cases statement. Lesson 22 has an id `t22-kolpp` on
  its Kolibri paragraph; Lesson 24 links `#t22` (safe); retarget to `#t22-kolpp` if that id is kept.
- **New link:** Lesson 24 §1 now links `#t19-onepage-sec` (Lesson 19 §9): Lesson 19 must keep that id.
- **Lesson 19 §9 vs Lesson 24 §1:** the "preview" has a "Model state per GPU" column (16Ψ, 4Ψ + 12Ψ/N, …) that the
  "full version" lacks; CP bytes are written differently but agree ((c−1)/c of the sequence's K/V per pass vs
  3(c−1)·T·kv over 3 passes). Consider aligning wording, or adding the memory column to Lesson 24 in a later pass.
- **Bytes saved by bf16 reductions:** Lesson 20 says −38.6 GB (reduce-scatter + all-reduce), Lesson 24 −37 GB
  (reduce-scatter only): both right, different scope.
- **NIC busy in the last backward:** Lesson 20 ≈60% (measured step), Lesson 24's figure 98% (planner compute); Lesson
  24's caption now explains the difference.
- **DDP bucket size:** 25 MiB (Lesson 19 and PyTorch docs); Lesson 24 changed from "25 MB".
- **Section size:** §9 is 26.9k characters by the checker (original 22.6k); it contains the 14-question drill (≈15k),
  which has no h3 of its own. Below the 28k warning and the 30k cap, but above the ~25k target; the S2 code block adds
  ≈1k in the real page.

## Final checker line
```
visible words 6429 -> 8157 | collapsed words (details) 2810 -> 4835 | details.more blocks 14 | .deep boxes left 0
visible sentences: avg 13.2 -> 11.9 words | >30 words: 20 -> 1
PASS (no blocking errors)
```
(the one sentence over 30 words is the 70B example's NIC arithmetic line)

---
