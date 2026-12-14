"""The exact code blocks shown in Lesson 08, kept here so that they are executed by test_t08_snippets.py.

Regions between '# --- snippet: NAME ---' and '# --- end ---' are copied verbatim into the lesson.
"""
# --- snippet: PY_FWD ---
import math
import torch

def blockwise_attention_forward(q, k, v, mask_mod=None, block_q=64, block_k=64, tau=None):
    B, H, S, D = q.shape                                       # q, k, v: [B, H, S, D]
    scale = D ** -0.5
    thresh = None if tau is None else tau * math.log(2)        # tau is in log2 units
    o, lse = torch.empty_like(q), torch.empty(B, H, S, device=q.device)
    for i0 in range(0, S, block_q):                            # one CTA per query tile
        i1 = min(i0 + block_q, S)
        qi = torch.arange(i0, i1, device=q.device)[:, None]
        qt = q[:, :, i0:i1].float()
        m = torch.full((B, H, i1 - i0), float("-inf"), device=q.device)   # running max
        l = torch.zeros_like(m)                                # running sum of exp(s - m)
        acc = torch.zeros_like(qt)                             # UNnormalised output
        for j0 in range(0, S, block_k):                        # stream K/V tiles past it
            j1 = min(j0 + block_k, S)
            kj = torch.arange(j0, j1, device=q.device)[None, :]
            ok = None if mask_mod is None else mask_mod(qi, kj)
            if ok is not None and not ok.any():
                continue                                       # skipped tile: never loaded
            s = qt @ k[:, :, j0:j1].float().transpose(-1, -2) * scale
            if ok is not None and not ok.all():
                s = s.masked_fill(~ok, float("-inf"))          # partial tile: element mask
            m_new = torch.maximum(m, s.amax(-1))
            if thresh is not None:                             # FA4: keep the stale max unless
                m_new = torch.where(m_new - m > thresh, m_new, m)   # it jumped > tau
            m_safe = torch.where(torch.isinf(m_new), torch.zeros_like(m_new), m_new)
            alpha = torch.exp(m - m_safe)                      # rescale factor, always <= 1
            p = torch.exp(s - m_safe[..., None])               # each <= 1 (2^tau if lazy)
            l = alpha * l + p.sum(-1)
            acc = alpha[..., None] * acc + p @ v[:, :, j0:j1].float()
            m = m_new
        o[:, :, i0:i1] = (acc / l[..., None]).to(q.dtype)      # normalise once (FA2)
        lse[:, :, i0:i1] = m + torch.log(l)                    # the ONLY statistic saved
    return o, lse
# --- end ---


# --- snippet: PY_BWD ---
def blockwise_attention_backward(q, k, v, o, lse, do, block_q=64, block_k=64):
    """Unmasked for clarity; the tested module adds tile skipping and element masks."""
    S, scale = q.shape[-2], q.shape[-1] ** -0.5
    Drow = (do.float() * o.float()).sum(-1)                    # D_i = rowsum(dO_i * O_i)
    dq = torch.zeros(q.shape, device=q.device)                 # fp32 dq_accum (shared)
    dk, dv = torch.zeros_like(dq), torch.zeros_like(dq)
    for j0 in range(0, S, block_k):                            # one CTA per K/V tile
        kt, vt = k[:, :, j0:j0 + block_k].float(), v[:, :, j0:j0 + block_k].float()
        dk_j, dv_j = torch.zeros_like(kt), torch.zeros_like(vt)        # private: no atomics
        for i0 in range(0, S, block_q):                        # sweep every query tile
            qt, dot = q[:, :, i0:i0 + block_q].float(), do[:, :, i0:i0 + block_q].float()
            s = qt @ kt.transpose(-1, -2) * scale
            p = torch.exp(s - lse[:, :, i0:i0 + block_q, None])           # recompute P exactly
            dv_j += p.transpose(-1, -2) @ dot                  # dV_j += P^T dO_i
            dp = dot @ vt.transpose(-1, -2)                    # dP = dO_i V_j^T
            ds = p * (dp - Drow[:, :, i0:i0 + block_q, None])  # dS = P o (dP - D_i)
            dq[:, :, i0:i0 + block_q] += ds @ kt * scale       # <-- atomicAdd on the GPU
            dk_j += ds.transpose(-1, -2) @ qt * scale          # dK_j += dS^T Q_i
        dk[:, :, j0:j0 + block_k], dv[:, :, j0:j0 + block_k] = dk_j, dv_j   # written once
    return dq, dk, dv
# --- end ---


def masks_demo():
    # --- snippet: PY_MASKS ---
    import torch
    from torch.nn.attention.varlen import varlen_attn
    from torch.nn.attention.flex_attention import flex_attention, create_block_mask

    # 1) Packed documents, no padding: (total_tokens, heads, dim) + int32 cumulative lengths
    lens = torch.tensor([300, 900, 848], dtype=torch.int32, device="cuda")
    cu = torch.zeros(4, dtype=torch.int32, device="cuda")
    cu[1:] = lens.cumsum(0)                                    # [0, 300, 1200, 2048]
    q = torch.randn(2048, 12, 64, device="cuda", dtype=torch.bfloat16)
    k, v = (torch.randn(2048, 1, 64, device="cuda", dtype=torch.bfloat16) for _ in range(2))
    out = varlen_attn(q, k, v, cu, cu, 900, 900,               # GQA: 12 query heads, 1 KV head
                      window_size=(512, 0),                    # Kolibri SWA: 512 keys left, 0 right
                      enable_gqa=True)

    # 2) The same mask as a FlexAttention BlockMask (build ONCE per batch, reuse in every layer)
    doc_ids = torch.repeat_interleave(torch.arange(3, device="cuda"), lens.long())
    def swa_doc(b, h, q_idx, kv_idx):
        return (q_idx >= kv_idx) & (q_idx - kv_idx <= 512) & (doc_ids[q_idx] == doc_ids[kv_idx])
    bm = create_block_mask(swa_doc, None, None, 2048, 2048, device="cuda")   # 128 x 128 tiles
    flex = torch.compile(flex_attention)                       # fused forward AND backward
    o = flex(q.transpose(0, 1)[None], k.transpose(0, 1)[None], v.transpose(0, 1)[None],
             block_mask=bm, enable_gqa=True)                   # [1, 12, 2048, 64]
    # --- end ---
    return out, o, (q, k, v, doc_ids)


def sdpa_demo():
    # --- snippet: PY_SDPA ---
    import torch, torch.nn.functional as F
    from torch.nn.attention import sdpa_kernel, SDPBackend
    from torch.profiler import profile, ProfilerActivity

    print(torch._C._get_sdp_priority_order())    # 2.13: [1, 2, 0, 3, 4] = flash, eff., math, cudnn

    def sdpa_ops(fn):                            # which ATen kernel REALLY ran?
        with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
            fn()
        names = [e.key for e in prof.key_averages()]
        return sorted(n for n in names if n.startswith("aten::_scaled_dot_product"))

    q = torch.randn(1, 24, 1024, 128, device="cuda", dtype=torch.bfloat16)
    k = v = torch.randn(1, 2, 1024, 128, device="cuda", dtype=torch.bfloat16)      # GQA 12:1
    i = torch.arange(1024, device="cuda")
    band = (i[None, :] <= i[:, None]) & (i[:, None] - i[None, :] <= 512)         # dense SWA mask

    print(sdpa_ops(lambda: F.scaled_dot_product_attention(q, k, v, is_causal=True, enable_gqa=True)))
    # ['aten::_scaled_dot_product_flash_attention']          (RTX 4080, sm_89, PyTorch 2.13)
    print(sdpa_ops(lambda: F.scaled_dot_product_attention(q, k, v, attn_mask=band, enable_gqa=True)))
    # ['aten::_scaled_dot_product_attention_math']           silent fallback: S x S in memory!
    # (H100/B200: cuDNN is tried first and takes this call, unless deterministic mode refuses it)

    with sdpa_kernel([SDPBackend.FLASH_ATTENTION]):        # force: raise instead of falling back
        F.scaled_dot_product_attention(q, k, v, attn_mask=band, enable_gqa=True)
    # RuntimeError: No available kernel. Aborting execution.  (+ one warning per rejected backend)
    # --- end ---
