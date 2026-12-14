"""Context parallelism, simulated in one process (no GPUs, no process groups).

It shows the math that the distributed implementations run:
  * contiguous vs zigzag ("head-tail") sharding, and the causal work each rank does;
  * ring attention: hold one K/V block per step, merge partial results by their log-sum-exp;
  * the window-aware halo for sliding-window layers (only the predecessor's last W tokens);
  * the Ulysses all-to-all (sequence-sharded <-> head-sharded), with KV-head replication for GQA;
  * positions per shard: RoPE must use GLOBAL positions, and documents restart them at 0.
Tensors are [heads, tokens, head_dim]. A "rank" is an index; a ring step is an index shift.
"""
import math

import torch
import torch.nn.functional as F


# ---------------------------------------------------------------- sharding
def shard_indices(S, P, layout="zigzag"):
    """Global token indices owned by each of P ranks."""
    if layout == "contiguous":
        return [torch.arange(r * S // P, (r + 1) * S // P) for r in range(P)]
    c = S // (2 * P)                                   # 2P chunks: rank r gets chunks r and 2P-1-r
    return [torch.cat([torch.arange(r * c, (r + 1) * c),
                       torch.arange((2 * P - 1 - r) * c, (2 * P - r) * c)]) for r in range(P)]


def causal(qpos, kpos):
    return qpos >= kpos


def sliding(window):
    """Kolibri-style SWA: the current token plus `window` preceding tokens (sliding_window = window + 1)."""
    return lambda qpos, kpos: (qpos >= kpos) & (qpos - kpos <= window)


# ---------------------------------------------------------------- attention pieces
def attn_block(q, k, v, mask):
    """Attention of q against ONE K/V block. Returns (out, lse) so partial results can be merged."""
    s = (q @ k.transpose(-1, -2)) / math.sqrt(q.shape[-1])
    s = s.masked_fill(~mask, float("-inf"))
    lse = torch.logsumexp(s, dim=-1)                               # -inf where a row sees no key in this block
    p = torch.exp(s - lse.nan_to_num(neginf=0.0).unsqueeze(-1))    # such rows become all zeros
    return p @ v, lse


def merge(o1, lse1, o2, lse2):
    """Online-softmax merge of two partial results (what FlashAttention and ring attention do)."""
    lse = torch.logaddexp(lse1, lse2)
    w1 = torch.exp(lse1 - lse).nan_to_num(0.0).unsqueeze(-1)
    w2 = torch.exp(lse2 - lse).nan_to_num(0.0).unsqueeze(-1)
    return o1 * w1 + o2 * w2, lse


def reference(q, k, v, allowed):
    S = q.shape[1]
    pos = torch.arange(S)
    return attn_block(q, k, v, allowed(pos[:, None], pos[None, :]))[0]


def ring_attention(q, k, v, P, layout="zigzag", allowed=causal):
    """Each rank keeps its Q block; K/V blocks travel one hop per step. Returns (out, work per rank),
    where work = number of visible (query, key) pairs a rank computed."""
    idx = shard_indices(q.shape[1], P, layout)
    out, work = torch.empty_like(q), [0] * P
    for r in range(P):
        qi = idx[r]
        o = torch.zeros(q.shape[0], len(qi), v.shape[-1])
        lse = torch.full((q.shape[0], len(qi)), float("-inf"))
        for step in range(P):
            kj = idx[(r - step) % P]                   # the block that has reached rank r after `step` hops
            mask = allowed(qi[:, None], kj[None, :])   # masks use GLOBAL positions, not local ones
            if not mask.any():
                continue                               # fully masked tile: skip the compute
            ob, lb = attn_block(q[:, qi], k[:, kj], v[:, kj], mask)
            o, lse = merge(o, lse, ob, lb)
            work[r] += int(mask.sum())
        out[:, qi] = o
    return out, work


def swa_halo_attention(q, k, v, P, window):
    """Sliding-window layer on a contiguous layout: each rank needs only its predecessor's last `window`
    tokens of K/V (a halo), not a full ring. Returns (out, halo tokens received per rank)."""
    S = q.shape[1]
    c = S // P
    assert c >= window, "with chunks shorter than the window you need halos from several ranks"
    out, halo = torch.empty_like(q), []
    for r in range(P):
        lo, hi = r * c, (r + 1) * c
        qi, kj = torch.arange(lo, hi), torch.arange(max(0, lo - window), hi)
        out[:, qi] = attn_block(q[:, qi], k[:, kj], v[:, kj], sliding(window)(qi[:, None], kj[None, :]))[0]
        halo.append(lo - int(kj[0]))
    return out, halo


def ulysses_attention(q, k, v, P):
    """DeepSpeed-Ulysses: all-to-all from [all heads, S/P tokens] to [H/P heads, all tokens], local causal
    attention per head, all-to-all back. GQA: KV heads are replicated when there are fewer than P."""
    hq, hkv = q.shape[0], k.shape[0]
    assert hq % P == 0, "Ulysses degree must divide the number of query heads"
    if hkv % P:
        assert P % hkv == 0
        k, v = k.repeat_interleave(P // hkv, 0), v.repeat_interleave(P // hkv, 0)   # KV-head replication

    def seq_to_heads(x):        # input: P sequence shards; rank r receives head group r from every rank
        shards = x.chunk(P, dim=1)
        return [torch.cat([sh.chunk(P, dim=0)[r] for sh in shards], dim=1) for r in range(P)]

    qh, kh, vh = seq_to_heads(q), seq_to_heads(k), seq_to_heads(v)
    oh = [F.scaled_dot_product_attention(qh[r], kh[r], vh[r], is_causal=True,
                                         enable_gqa=qh[r].shape[0] != kh[r].shape[0]) for r in range(P)]
    o_seq = [torch.cat([o.chunk(P, dim=1)[r] for o in oh], dim=0) for r in range(P)]   # all-to-all back
    return torch.cat(o_seq, dim=1)


# ---------------------------------------------------------------- positions and documents
def rope(x, pos, theta=1e4):
    """Rotary embedding (interleaved pairs) of x [H, T, D] at integer positions pos [T]."""
    inv = theta ** (-torch.arange(0, x.shape[-1], 2, dtype=torch.float64) / x.shape[-1])
    ang = (pos[:, None].double() * inv[None, :]).to(x.dtype)
    cos, sin = ang.cos(), ang.sin()
    x1, x2 = x[..., 0::2], x[..., 1::2]
    return torch.stack([x1 * cos - x2 * sin, x1 * sin + x2 * cos], dim=-1).flatten(-2)


def doc_positions(doc_lens):
    """Positions restart at 0 at every document boundary (Kolibri TR App. C.1.1; Megatron --reset-position-ids)."""
    return torch.cat([torch.arange(n) for n in doc_lens])


def cu_seqlens(doc_lens):
    """FlashAttention varlen format: int32 cumulative lengths, shape (n_docs + 1,)."""
    return torch.tensor([0] + list(torch.tensor(doc_lens).cumsum(0)), dtype=torch.int32)


def doc_ids_from_positions(pos):
    """Recover the document mask from position ids alone: a new document starts where pos == 0."""
    return torch.cumsum(pos == 0, 0) - 1


def doc_causal(doc):
    return lambda qpos, kpos: (qpos >= kpos) & (doc[qpos] == doc[kpos])


def ring_with_rope(q, k, v, P, pos, doc, layout="zigzag", global_positions=True):
    """Each rank applies RoPE to its own shard before attention. Correct only with the shard's GLOBAL
    position ids; using 0..len(shard)-1 (a per-rank arange) silently changes the model."""
    idx = shard_indices(q.shape[1], P, layout)
    qr, kr = torch.empty_like(q), torch.empty_like(k)
    for r in range(P):
        p = pos[idx[r]] if global_positions else torch.arange(len(idx[r]))
        qr[:, idx[r]], kr[:, idx[r]] = rope(q[:, idx[r]], p), rope(k[:, idx[r]], p)
    return ring_attention(qr, kr, v, P, layout, allowed=doc_causal(doc))[0]


def dense_mask_bytes(S, batch=1, bytes_per=1):
    """A materialised [batch, 1, S, S] boolean mask."""
    return batch * S * S * bytes_per


if __name__ == "__main__":
    torch.manual_seed(0)
    H, S, D, P = 4, 64, 16, 4
    q, k, v = (torch.randn(H, S, D, dtype=torch.float64) for _ in range(3))
    ref = reference(q, k, v, causal)
    for layout in ("contiguous", "zigzag"):
        out, work = ring_attention(q, k, v, P, layout)
        print(f"ring {layout:10s} max|err| {float((out - ref).abs().max()):.1e}  work per rank {work}"
              f"  max/min {max(work) / min(work):.2f}")
    out, halo = swa_halo_attention(q, k, v, P, window=8)
    print(f"SWA halo        max|err| {float((out - reference(q, k, v, sliding(8))).abs().max()):.1e}"
          f"  halo tokens per rank {halo} (vs {S - S // P} for a full ring)")
    kv = torch.randn(2, S, D, dtype=torch.float64)
    from_ref = F.scaled_dot_product_attention(q, kv, kv, is_causal=True, enable_gqa=True)
    print(f"Ulysses GQA     max|err| {float((ulysses_attention(q, kv, kv, P) - from_ref).abs().max()):.1e}"
          f"  (2 KV heads replicated x2 for P = 4)")
    lens = [10, 30, 24]
    pos = doc_positions(lens)
    doc = doc_ids_from_positions(pos)
    want = reference(rope(q, pos), rope(k, pos), v, doc_causal(doc))
    good = ring_with_rope(q, k, v, P, pos, doc)
    bad = ring_with_rope(q, k, v, P, pos, doc, global_positions=False)
    print(f"RoPE offsets    global ids max|err| {float((good - want).abs().max()):.1e}   "
          f"per-rank arange max|err| {float((bad - want).abs().max()):.1e}")
    print(f"cu_seqlens {cu_seqlens(lens).tolist()}; dense mask at 262,144 tokens = "
          f"{dense_mask_bytes(262144) / 1e9:.1f} GB (bool) vs {4 * (len(lens) + 1)} bytes")
