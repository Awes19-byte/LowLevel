"""Block-wise (FlashAttention-style) attention in plain PyTorch.

This file shows the *algorithm* of FlashAttention, not its speed: Python loops over tiles stand in for
thread blocks, and "on-chip" accumulators are ordinary tensors. What it does reproduce exactly:

  * tiling over query blocks (outer loop) and key/value blocks (inner loop), FA2 order;
  * the online softmax: running max m, running sum l, an UNnormalised output accumulator;
  * tile classification (skip / full / partial) for causal, sliding-window and document masks;
  * FA4-style conditional ("lazy") rescaling with threshold tau (in log2 units, tau=8 -> factor 256);
  * saving only O and the log-sum-exp L = m + log(l) for the backward pass;
  * the FA2 backward: KV tiles outermost, dK/dV accumulated privately, dQ accumulated across KV tiles
    (the place where the real kernel needs atomicAdd), with dS = P * (dP - rowsum(dO * O)).

Shapes follow PyTorch SDPA: q, k, v are [B, H, S, D].
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import torch

LN2 = math.log(2.0)


# ----------------------------------------------------------------------------------------------
# Masks, written FlexAttention-style as a function of (query index, key index) -> bool
# ----------------------------------------------------------------------------------------------
def make_mask_mod(causal: bool = True, window: int | None = None, doc_ids: torch.Tensor | None = None):
    """Return mask_mod(q_idx [Tq,1], kv_idx [1,Tk]) -> bool [Tq,Tk]; True means "may attend".

    window = number of PRECEDING keys a query may see in addition to itself
             (Kolibri-1 sliding-window layers: window=512, i.e. 513 keys, config `sliding_window: 513`).
    doc_ids = 1-D tensor of document ids for a packed row (same id = same document).
    """
    def mask_mod(qi: torch.Tensor, kj: torch.Tensor) -> torch.Tensor:
        ok = torch.ones(qi.shape[0], kj.shape[1], dtype=torch.bool, device=qi.device)
        if causal:
            ok &= kj <= qi
        if window is not None:
            ok &= (qi - kj) <= window
        if doc_ids is not None:
            ok &= doc_ids[qi] == doc_ids[kj]
        return ok
    return mask_mod


def dense_mask(S_q: int, S_k: int, mask_mod, device=None) -> torch.Tensor:
    qi = torch.arange(S_q, device=device)[:, None]
    kj = torch.arange(S_k, device=device)[None, :]
    return mask_mod(qi, kj)


# ----------------------------------------------------------------------------------------------
# Reference: naive attention materialises the full [S, S] score matrix (what FlashAttention avoids)
# ----------------------------------------------------------------------------------------------
def naive_attention(q, k, v, mask_mod=None, scale=None, return_lse=False):
    acc = torch.float64 if q.dtype == torch.float64 else torch.float32
    scale = scale if scale is not None else 1.0 / math.sqrt(q.shape[-1])
    s = (q.to(acc) @ k.to(acc).transpose(-1, -2)) * scale                  # [B, H, S, S]  <- the N^2 tensor
    if mask_mod is not None:
        s = s.masked_fill(~dense_mask(q.shape[-2], k.shape[-2], mask_mod, q.device), float("-inf"))
    p = torch.softmax(s, dim=-1)                                             # safe softmax (subtracts the max)
    o = (p @ v.to(acc)).to(q.dtype)
    return (o, torch.logsumexp(s, dim=-1)) if return_lse else o


def unsafe_softmax(s: torch.Tensor) -> torch.Tensor:
    """Textbook softmax WITHOUT subtracting the max: overflows once a logit exceeds ~88.7 in fp32."""
    e = torch.exp(s)
    return e / e.sum(-1, keepdim=True)


# ----------------------------------------------------------------------------------------------
# Online softmax on a stream of score blocks (the 1-D heart of FlashAttention)
# ----------------------------------------------------------------------------------------------
def online_softmax_stats(blocks):
    """Stream score blocks for ONE row; return (m, l) with l = sum_k exp(s_k - m).

    Invariant after each block: m = max of all scores seen, l = sum over seen scores of exp(s - m).
    Update: m_new = max(m, max(block)); l_new = exp(m - m_new) * l + sum(exp(block - m_new)).
    """
    m, l = float("-inf"), 0.0
    for b in blocks:
        b = torch.as_tensor(b, dtype=torch.float64)
        m_new = max(m, float(b.max()))
        l = math.exp(m - m_new) * l + float(torch.exp(b - m_new).sum())    # exp(m - m_new) <= 1: never overflows
        m = m_new
    return m, l


# ----------------------------------------------------------------------------------------------
# Tile classification (what FlashAttention's causal skip and FlexAttention's BlockMask do)
# ----------------------------------------------------------------------------------------------
@dataclass
class TileStats:
    full: int = 0       # every (query, key) pair in the tile is allowed: no mask math needed
    partial: int = 0    # some pairs allowed: compute the tile, then apply the element mask
    skipped: int = 0    # no pair allowed: never loaded, never computed
    rescales: int = 0   # rows whose running max was actually rescaled (counts row-tiles)
    row_updates: int = 0
    per_q_tile: list = field(default_factory=list)   # number of KV tiles computed per query tile

    @property
    def computed(self) -> int:
        return self.full + self.partial


def classify_tiles(S: int, block_q: int, block_k: int, mask_mod, device=None) -> TileStats:
    st = TileStats()
    for i0 in range(0, S, block_q):
        qi = torch.arange(i0, min(i0 + block_q, S), device=device)[:, None]
        n = 0
        for j0 in range(0, S, block_k):
            kj = torch.arange(j0, min(j0 + block_k, S), device=device)[None, :]
            ok = mask_mod(qi, kj)
            if not bool(ok.any()):
                st.skipped += 1
            elif bool(ok.all()):
                st.full += 1; n += 1
            else:
                st.partial += 1; n += 1
        st.per_q_tile.append(n)
    return st


# ----------------------------------------------------------------------------------------------
# Forward: one pass over KV tiles per query tile, saving only O and LSE
# ----------------------------------------------------------------------------------------------
def blockwise_attention_forward(q, k, v, mask_mod=None, scale=None, block_q=64, block_k=64,
                                tau: float | None = None, stats: TileStats | None = None):
    """Return (O, LSE). tau=None: rescale whenever the max grows (FA1-3). tau=8: FA4 lazy rescaling."""
    B, H, S, D = q.shape
    S_k = k.shape[-2]
    acc_t = torch.float64 if q.dtype == torch.float64 else torch.float32
    scale = scale if scale is not None else 1.0 / math.sqrt(D)
    thresh = None if tau is None else tau * LN2           # tau is in log2 units; scores here are natural-log
    o = torch.empty(B, H, S, D, dtype=q.dtype, device=q.device)
    lse = torch.empty(B, H, S, dtype=acc_t, device=q.device)
    for i0 in range(0, S, block_q):
        i1 = min(i0 + block_q, S)
        qt = q[:, :, i0:i1].to(acc_t)
        qi = torch.arange(i0, i1, device=q.device)[:, None]
        m = torch.full((B, H, i1 - i0), float("-inf"), dtype=acc_t, device=q.device)   # running max
        l = torch.zeros_like(m)                                                           # running sum
        acc = torch.zeros(B, H, i1 - i0, D, dtype=acc_t, device=q.device)                # UNnormalised O
        for j0 in range(0, S_k, block_k):
            j1 = min(j0 + block_k, S_k)
            ok = None
            if mask_mod is not None:
                ok = mask_mod(qi, torch.arange(j0, j1, device=q.device)[None, :])
                if not bool(ok.any()):
                    if stats: stats.skipped += 1
                    continue                                   # skipped tile: K_j, V_j never loaded
                if bool(ok.all()):
                    ok = None
            if stats:
                if ok is None: stats.full += 1
                else: stats.partial += 1
            s = (qt @ k[:, :, j0:j1].to(acc_t).transpose(-1, -2)) * scale       # S_ij lives "on chip"
            if ok is not None:
                s = s.masked_fill(~ok, float("-inf"))
            m_tile = s.amax(-1)
            m_new = torch.maximum(m, m_tile)
            if thresh is not None:                             # FA4: keep the stale max unless it jumped > tau
                jump = (m_new - m) > thresh                    # first finite tile: m=-inf -> jump is True
                m_new = torch.where(jump, m_new, m)
            if stats:
                stats.rescales += int((m_new > m).sum()); stats.row_updates += m_new.numel()
            m_safe = torch.where(torch.isinf(m_new), torch.zeros_like(m_new), m_new)   # rows with nothing yet
            alpha = torch.exp(m - m_safe)                      # rescale factor exp(m_old - m_new) <= 1
            p = torch.exp(s - m_safe[..., None])               # entries <= 1 (<= 2^tau with lazy rescaling)
            l = alpha * l + p.sum(-1)
            acc = alpha[..., None] * acc + p @ v[:, :, j0:j1].to(acc_t)
            m = m_new
        o[:, :, i0:i1] = (acc / l[..., None]).to(q.dtype)      # normalise ONCE at the end (FA2)
        lse[:, :, i0:i1] = m + torch.log(l)                    # the only statistic kept for backward
    return o, lse


# ----------------------------------------------------------------------------------------------
# Backward: recompute P from (Q, K, LSE); dS = P * (dP - D) with D = rowsum(dO * O)
# ----------------------------------------------------------------------------------------------
def blockwise_attention_backward(q, k, v, o, lse, do, mask_mod=None, scale=None, block_q=64, block_k=64):
    B, H, S, D = q.shape
    S_k = k.shape[-2]
    acc_t = lse.dtype
    scale = scale if scale is not None else 1.0 / math.sqrt(D)
    Drow = (do.to(acc_t) * o.to(acc_t)).sum(-1)                # D_i = rowsum(dO_i * O_i), one pass, O(S*D)
    dq = torch.zeros(B, H, S, D, dtype=acc_t, device=q.device)  # fp32 "dq_accum": shared by all KV tiles
    dk = torch.zeros(B, H, S_k, D, dtype=acc_t, device=q.device)
    dv = torch.zeros_like(dk)
    for j0 in range(0, S_k, block_k):                          # one "CTA" per KV tile
        j1 = min(j0 + block_k, S_k)
        kt, vt = k[:, :, j0:j1].to(acc_t), v[:, :, j0:j1].to(acc_t)
        kj = torch.arange(j0, j1, device=q.device)[None, :]
        dk_j = torch.zeros_like(kt); dv_j = torch.zeros_like(vt)          # private accumulators: no atomics
        for i0 in range(0, S, block_q):
            i1 = min(i0 + block_q, S)
            ok = None
            if mask_mod is not None:
                ok = mask_mod(torch.arange(i0, i1, device=q.device)[:, None], kj)
                if not bool(ok.any()):
                    continue
            qt, dot = q[:, :, i0:i1].to(acc_t), do[:, :, i0:i1].to(acc_t)
            s = (qt @ kt.transpose(-1, -2)) * scale
            if ok is not None:
                s = s.masked_fill(~ok, float("-inf"))
            p = torch.exp(s - lse[:, :, i0:i1, None])          # recomputed probabilities, exact
            dv_j += p.transpose(-1, -2) @ dot                  # dV_j += P^T dO_i
            dp = dot @ vt.transpose(-1, -2)                    # dP = dO_i V_j^T
            ds = p * (dp - Drow[:, :, i0:i1, None])            # dS = P o (dP - D_i)
            dq[:, :, i0:i1] += (ds @ kt) * scale               # <-- atomicAdd in the GPU kernel
            dk_j += (ds.transpose(-1, -2) @ qt) * scale        # dK_j += dS^T Q_i
        dk[:, :, j0:j1] = dk_j                                 # written once
        dv[:, :, j0:j1] = dv_j
    return dq.to(q.dtype), dk.to(k.dtype), dv.to(v.dtype)


class BlockwiseAttention(torch.autograd.Function):
    """Autograd wrapper: forward saves only (q, k, v, O, LSE); backward recomputes P tile by tile."""

    @staticmethod
    def forward(ctx, q, k, v, mask_mod=None, block_q=64, block_k=64, tau=None):
        o, lse = blockwise_attention_forward(q, k, v, mask_mod, None, block_q, block_k, tau)
        ctx.save_for_backward(q, k, v, o, lse)
        ctx.cfg = (mask_mod, block_q, block_k)
        return o

    @staticmethod
    def backward(ctx, do):
        q, k, v, o, lse = ctx.saved_tensors
        mask_mod, bq, bk = ctx.cfg
        dq, dk, dv = blockwise_attention_backward(q, k, v, o, lse, do, mask_mod, None, bq, bk)
        return dq, dk, dv, None, None, None, None


def blockwise_attention(q, k, v, mask_mod=None, block_q=64, block_k=64, tau=None):
    return BlockwiseAttention.apply(q, k, v, mask_mod, block_q, block_k, tau)


if __name__ == "__main__":
    torch.manual_seed(0)
    # 1) online softmax on the two blocks [2, 1] and [5, 0]
    m, l = online_softmax_stats([[2.0, 1.0], [5.0, 0.0]])
    print(f"online softmax: m={m:.0f}, l={l:.4f}  (direct: {sum(math.exp(x - 5) for x in (2, 1, 5, 0)):.4f})")
    # 2) block-wise vs naive, causal + sliding window (Kolibri: 512 preceding keys)
    B, H, S, D = 1, 2, 1000, 64
    q, k, v = (torch.randn(B, H, S, D) for _ in range(3))
    mm = make_mask_mod(causal=True, window=512)
    st = TileStats()
    o, lse = blockwise_attention_forward(q, k, v, mm, block_q=128, block_k=128, stats=st)
    ref = naive_attention(q, k, v, mm)
    print(f"SWA block-wise vs naive: max |diff| = {(o - ref).abs().max():.2e}; "
          f"tiles computed {st.computed} (full {st.full}, partial {st.partial}), skipped {st.skipped}")
    # 3) tile counts for Kolibri's SWA layer at 16k with 128x128 tiles
    ts = classify_tiles(16384, 128, 128, make_mask_mod(True, 512))
    print(f"16k SWA, 128-tiles: KV tiles per query tile (interior) = {max(ts.per_q_tile)}; "
          f"computed {ts.computed} of {128 * 128} tiles ({ts.computed / 128 ** 2:.1%})")
    # 4) lazy rescaling: same answer, fewer rescales
    s1, s2 = TileStats(), TileStats()
    o1, _ = blockwise_attention_forward(q, k, v, make_mask_mod(True), block_q=64, block_k=64, stats=s1)
    o2, _ = blockwise_attention_forward(q, k, v, make_mask_mod(True), block_q=64, block_k=64, tau=8.0, stats=s2)
    print(f"rescaled row-tiles: always {s1.rescales}/{s1.row_updates}, FA4 tau=8 {s2.rescales}/{s2.row_updates}; "
          f"max |diff| {(o1 - o2).abs().max():.2e}")
