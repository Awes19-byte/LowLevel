"""Sequence packing for LLM training (Lesson 27: L3, L5, O3, Q5).

- split_long:           cut documents longer than the row into row-sized pieces (Fewer-Truncations style)
- greedy_pack:          first-fit in arrival order (streaming-friendly; T5 / Grain FirstFit style)
- best_fit_decreasing:  sort longest first, put each piece into the tightest row that still fits (BFD)
- concat_chunk_splits:  how many documents concat-then-chunk would cut
- pack_stats:           fill efficiency, rows, and attention work with vs without a document mask
- build_packed_row:     input_ids / labels / position_ids / doc_ids / cu_seqlens / max_seqlen for one row
- doc_causal_mask, packed_attention, per_document_attention: the equivalence the tests check
- cost_aware_pack:      Kolibri-RL-style bins balanced by estimated cost L + L^2/kappa (Q5)
"""
import bisect
import torch
import torch.nn.functional as F

IGNORE = -100


# ----------------------------------------------------------------------------- packing algorithms
def split_long(lengths, capacity):
    """Return (piece_lengths, piece_owner): docs > capacity become ceil(l / capacity) pieces."""
    pieces, owner = [], []
    for i, l in enumerate(lengths):
        assert l > 0
        while l > capacity:
            pieces.append(capacity); owner.append(i); l -= capacity
        pieces.append(l); owner.append(i)
    return pieces, owner


def greedy_pack(lengths, capacity):
    """First-fit in arrival order: each item goes into the FIRST open row with room. Returns rows of item ids."""
    rows, free = [], []
    for i, l in enumerate(lengths):
        assert 0 < l <= capacity, "split long documents first"
        for r, f in enumerate(free):
            if f >= l:
                rows[r].append(i); free[r] -= l
                break
        else:
            rows.append([i]); free.append(capacity - l)
    return rows


def best_fit_decreasing(lengths, capacity):
    """BFD: longest first; each item goes into the row with the LEAST remaining space that still fits.
    O(N log N) with a sorted list of (remaining, row_id)."""
    order = sorted(range(len(lengths)), key=lambda i: -lengths[i])
    rows, free = [], []                                   # free: sorted list of (remaining, row id)
    for i in order:
        l = lengths[i]
        assert 0 < l <= capacity, "split long documents first"
        k = bisect.bisect_left(free, (l, -1))             # tightest row whose remaining >= l
        if k == len(free):
            rows.append([i]); r, rem = len(rows) - 1, capacity - l
        else:
            rem, r = free.pop(k); rows[r].append(i); rem -= l
        if rem > 0:
            bisect.insort(free, (rem, r))
    return rows


def concat_chunk_splits(lengths, capacity):
    """Concatenate documents in order and cut every `capacity` tokens. Returns (#rows, #documents cut)."""
    pos, cut = 0, 0
    for l in lengths:
        start, end = pos, pos + l
        if (start // capacity) != ((end - 1) // capacity):   # a row boundary falls inside the document
            cut += 1
        pos = end
    return -(-pos // capacity), cut


def pack_stats(rows, lengths, capacity):
    """Fill efficiency and causal attention work (in units of query-key pairs) with and without a doc mask."""
    real = sum(lengths[i] for r in rows for i in r)
    masked = sum(lengths[i] * (lengths[i] + 1) // 2 for r in rows for i in r)          # sum over docs l(l+1)/2
    unmasked = sum((t := sum(lengths[i] for i in r)) * (t + 1) // 2 for r in rows)      # whole row is one causal block
    s_eff = sum(lengths[i] ** 2 for r in rows for i in r) / real                         # token-weighted doc length
    return dict(rows=len(rows), efficiency=real / (len(rows) * capacity), masked_pairs=masked,
                unmasked_pairs=unmasked, mask_saving=masked / unmasked, s_eff=s_eff)


# ----------------------------------------------------------------------------- one packed row
def build_packed_row(docs, capacity, eos_id, pad_id=0):
    """Pack token lists into one row of `capacity` (Megatron-style pre-shifted labels).

    Each document gets an EOS appended. labels[t] = input_ids[t+1] inside a document; the last position of
    every document gets IGNORE (we never predict the first token of the NEXT document). Positions restart at 0
    for every document. Padding (if the row is not full) is its own segment with IGNORE labels, so no query
    row is fully masked (the FlexAttention ROWS_GUARANTEED_SAFE trap)."""
    ids, labels, pos, doc_ids, lens = [], [], [], [], []
    for d, toks in enumerate(docs):
        toks = list(toks) + [eos_id]
        ids += toks; labels += toks[1:] + [IGNORE]
        pos += list(range(len(toks))); doc_ids += [d] * len(toks); lens.append(len(toks))
    assert len(ids) <= capacity, "documents do not fit in this row"
    pad = capacity - len(ids)
    if pad:
        ids += [pad_id] * pad; labels += [IGNORE] * pad; pos += list(range(pad))
        doc_ids += [len(docs)] * pad; lens.append(pad)
    cu = torch.zeros(len(lens) + 1, dtype=torch.int32)
    cu[1:] = torch.cumsum(torch.tensor(lens), 0)
    return dict(input_ids=torch.tensor(ids), labels=torch.tensor(labels), position_ids=torch.tensor(pos),
                doc_ids=torch.tensor(doc_ids), cu_seqlens=cu, max_seqlen=max(lens), n_pad=pad)


def cu_seqlens_from_positions(position_ids):
    """TorchTitan/Kolibri style: a document starts wherever position_ids == 0. Recover cu_seqlens from that."""
    starts = torch.nonzero(position_ids == 0).flatten()
    return torch.cat([starts, torch.tensor([position_ids.numel()])]).to(torch.int32)


# ----------------------------------------------------------------------------- attention references
def doc_causal_mask(doc_ids, window=None):
    """Boolean [S, S] mask: True where query i may attend key j (same document, j <= i, optional window)."""
    i = torch.arange(doc_ids.numel())
    m = (doc_ids[:, None] == doc_ids[None, :]) & (i[None, :] <= i[:, None])
    if window is not None:                               # window = keys before the query (Kolibri: 512) + itself
        m &= (i[:, None] - i[None, :]) <= window
    return m


def rope(x, pos, theta=1e4):
    """Rotate-half RoPE. x: [H, S, D], pos: [S]."""
    d = x.shape[-1]
    inv = theta ** (-torch.arange(0, d, 2, dtype=x.dtype) / d)
    ang = pos.to(x.dtype)[:, None] * inv[None, :]
    cos, sin = torch.cat([ang.cos()] * 2, -1), torch.cat([ang.sin()] * 2, -1)
    x1, x2 = x[..., : d // 2], x[..., d // 2:]
    return x * cos + torch.cat([-x2, x1], -1) * sin


def packed_attention(q, k, v, doc_ids, position_ids=None, window=None, use_mask=True):
    """q, k, v: [H, S, D] for ONE packed row. Optional RoPE at position_ids. Returns [H, S, D]."""
    if position_ids is not None:
        q, k = rope(q, position_ids), rope(k, position_ids)
    if use_mask:
        mask = doc_causal_mask(doc_ids, window)
        return F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
    return F.scaled_dot_product_attention(q, k, v, is_causal=True)


def per_document_attention(q, k, v, cu_seqlens, rope_pos=True, window=None):
    """Reference: run each document on its own (positions from 0), then concatenate."""
    outs = []
    for a, b in zip(cu_seqlens[:-1].tolist(), cu_seqlens[1:].tolist()):
        qs, ks, vs = q[:, a:b], k[:, a:b], v[:, a:b]
        if rope_pos:
            p = torch.arange(b - a)
            qs, ks = rope(qs, p), rope(ks, p)
        mask = doc_causal_mask(torch.zeros(b - a, dtype=torch.long), window)
        outs.append(F.scaled_dot_product_attention(qs, ks, vs, attn_mask=mask))
    return torch.cat(outs, dim=1)


# ----------------------------------------------------------------------------- cost-aware bins (RL rollouts)
def cost_aware_pack(lengths, capacity, n_ranks, kappa=56_315):
    """Kolibri-RL-style collator (TR 3.2.3.3): bins rounded up to a multiple of n_ranks; longest first, each
    segment into the lowest-COST bin that still has room; cost(L) = L + L^2/kappa (linear + global attention).
    kappa = active params / (query width x full-attention layers) = 3.46e9 / (6144 x 10) for Kolibri.
    Returns per-rank lists of bins; bins are sorted by cost and dealt round-robin so micro-step i has similar
    cost on every rank."""
    cost = lambda L: L + L * L / kappa
    n_bins = -(-sum(lengths) // capacity)
    n_bins = -(-n_bins // n_ranks) * n_ranks
    bins = [dict(ids=[], tok=0, cost=0.0) for _ in range(n_bins)]
    for i in sorted(range(len(lengths)), key=lambda i: -lengths[i]):
        cand = [b for b in bins if b["tok"] + lengths[i] <= capacity]
        if not cand:                                      # greedy count was too optimistic: open another round
            bins += [dict(ids=[], tok=0, cost=0.0) for _ in range(n_ranks)]
            cand = bins[-n_ranks:]
        b = min(cand, key=lambda b: b["cost"])
        b["ids"].append(i); b["tok"] += lengths[i]; b["cost"] += cost(lengths[i])
    bins.sort(key=lambda b: -b["cost"])
    return [bins[r::n_ranks] for r in range(n_ranks)]


if __name__ == "__main__":
    lens = [120, 300, 450, 600, 800, 1000, 1500, 2048]
    L = 2048
    print("docs", lens, "row", L, "lower bound rows", -(-sum(lens) // L))
    print("pad each doc:   rows", len(lens), f"efficiency {sum(lens) / (len(lens) * L):.1%}")
    rows, cut = concat_chunk_splits(lens, L)
    print("concat+chunk:   rows", rows, "documents cut", cut)
    for name, fn in [("greedy (FF)", greedy_pack), ("BFD", best_fit_decreasing)]:
        r = fn(lens, L); s = pack_stats(r, lens, L)
        print(f"{name:15s} rows {s['rows']}  efficiency {s['efficiency']:.1%}  rows={[[lens[i] for i in x] for x in r]}"
              f"  doc-mask work {s['mask_saving']:.1%} of unmasked")
    row = build_packed_row([[11, 12, 13], [21, 22, 23, 24, 25], [31]], capacity=12, eos_id=0)
    print("cu_seqlens", row["cu_seqlens"].tolist(), "position_ids", row["position_ids"].tolist())
    print("labels", row["labels"].tolist())
    segs = [200_000, 120_000, 60_000, 40_000, 30_000, 20_000, 10_000, 5_000]
    per_rank = cost_aware_pack(segs, 393_216, 2)
    for r, bs in enumerate(per_rank):
        print(f"rank {r}:", [([segs[i] // 1000 for i in b['ids']], round(b['cost'] / 1e3)) for b in bs])
