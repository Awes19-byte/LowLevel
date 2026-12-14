"""Kolibri-1-style attention block: GQA + causal + per-head QK-RMSNorm + RoPE (sliding-window layers only).

Official Kolibri-1 facts used here (model card / config.json / tech report):
  * d_model 2,560; 48 query heads, 4 KV heads, head dim 128 (attention width 6,144 > d_model);
  * per-head RMSNorm on q and k (weights of shape [128]) applied BEFORE RoPE;
  * 4 sliding-window : 1 global layers. Sliding window = 512 preceding tokens + the current one
    (`sliding_window: 513`); RoPE theta = 1e4 ONLY in sliding-window layers; global layers use NoPE;
  * packed documents: positions restart at 0 at each document boundary.
RMSNorm eps = 1e-6 (config.json; we assume the QK-norms use the same value as the sandwich norms).
Assumptions (not published in the sources we read): softmax scale = 1/sqrt(128), rotate-half (GPT-NeoX /
Llama) RoPE convention.

Three interchangeable attention paths, so you can verify them against each other:
  impl="naive" : explicit [S, S] mask + softmax (the reference)
  impl="sdpa"  : torch.nn.functional.scaled_dot_product_attention(enable_gqa=True)
  impl="flex"  : FlexAttention with a BlockMask (GPU; compiled)
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class AttnConfig:
    d_model: int = 2560
    n_q: int = 48
    n_kv: int = 4
    d_head: int = 128
    window: int = 512           # preceding keys visible in sliding-window layers (+ the current token)
    rope_theta: float = 1e4
    eps: float = 1e-6           # config.json rms_norm_eps (assumed shared by q_norm / k_norm)


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x):
        xf = x.float()
        return (xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + self.eps)).to(x.dtype) * self.weight


def rope_cos_sin(positions: torch.Tensor, d_head: int, theta: float):
    """positions: [S] or [B, S] int -> cos, sin of shape [..., S, d_head] (rotate-half layout)."""
    inv_freq = theta ** (-torch.arange(0, d_head, 2, device=positions.device, dtype=torch.float32) / d_head)
    ang = positions.float()[..., None] * inv_freq                    # [..., S, d_head/2]
    ang = torch.cat([ang, ang], dim=-1)                              # [..., S, d_head]
    return ang.cos(), ang.sin()


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor):
    """x: [B, S, H, D]; cos/sin: [S, D] or [B, S, D]."""
    x1, x2 = x.float().chunk(2, dim=-1)
    rot = torch.cat([-x2, x1], dim=-1)
    if cos.dim() == 2:
        cos, sin = cos[None, :, None, :], sin[None, :, None, :]
    else:
        cos, sin = cos[:, :, None, :], sin[:, :, None, :]
    return (x.float() * cos + rot * sin).to(x.dtype)


def attention_mask(S: int, causal: bool, window: int | None, doc_ids: torch.Tensor | None, device):
    """Boolean [S, S] (or [B, 1, S, S] with doc_ids [B, S]); True = may attend."""
    i = torch.arange(S, device=device)[:, None]
    j = torch.arange(S, device=device)[None, :]
    m = torch.ones(S, S, dtype=torch.bool, device=device)
    if causal:
        m &= j <= i
    if window is not None:
        m &= (i - j) <= window
    if doc_ids is not None:
        m = m[None, None] & (doc_ids[:, None, :, None] == doc_ids[:, None, None, :])
    return m


class KolibriStyleAttention(nn.Module):
    def __init__(self, cfg: AttnConfig, layer_type: str = "sliding"):
        super().__init__()
        assert layer_type in ("sliding", "global") and cfg.n_q % cfg.n_kv == 0
        self.cfg, self.layer_type = cfg, layer_type
        c = cfg
        self.wq = nn.Linear(c.d_model, c.n_q * c.d_head, bias=False)   # 2560 -> 6144
        self.wk = nn.Linear(c.d_model, c.n_kv * c.d_head, bias=False)  # 2560 -> 512
        self.wv = nn.Linear(c.d_model, c.n_kv * c.d_head, bias=False)  # 2560 -> 512
        self.wo = nn.Linear(c.n_q * c.d_head, c.d_model, bias=False)   # 6144 -> 2560
        self.q_norm = RMSNorm(c.d_head, c.eps)
        self.k_norm = RMSNorm(c.d_head, c.eps)

    @property
    def window(self):
        return self.cfg.window if self.layer_type == "sliding" else None

    def qkv(self, x, positions=None):
        B, S, _ = x.shape
        c = self.cfg
        q = self.q_norm(self.wq(x).view(B, S, c.n_q, c.d_head))      # per-head QK-RMSNorm ...
        k = self.k_norm(self.wk(x).view(B, S, c.n_kv, c.d_head))
        v = self.wv(x).view(B, S, c.n_kv, c.d_head)
        if self.layer_type == "sliding":                               # ... BEFORE RoPE, SWA layers only
            pos = positions if positions is not None else torch.arange(S, device=x.device)
            cos, sin = rope_cos_sin(pos, c.d_head, c.rope_theta)
            q, k = apply_rope(q, cos, sin), apply_rope(k, cos, sin)
        return q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)  # [B, H, S, D]

    def forward(self, x, positions=None, doc_ids=None, impl="naive"):
        B, S, _ = x.shape
        q, k, v = self.qkv(x, positions)
        if impl == "naive":
            o = self._naive(q, k, v, doc_ids)
        elif impl == "sdpa":
            o = self._sdpa(q, k, v, doc_ids)
        elif impl == "flex":
            o = self._flex(q, k, v, doc_ids)
        else:
            raise ValueError(impl)
        return self.wo(o.transpose(1, 2).reshape(B, S, -1))

    def _naive(self, q, k, v, doc_ids):
        g = self.cfg.n_q // self.cfg.n_kv                              # 12 query heads share each KV head
        k, v = k.repeat_interleave(g, dim=1), v.repeat_interleave(g, dim=1)
        s = (q.float() @ k.float().transpose(-1, -2)) / math.sqrt(q.shape[-1])
        mask = attention_mask(q.shape[2], True, self.window, doc_ids, q.device)
        s = s.masked_fill(~mask, float("-inf"))
        return (torch.softmax(s, -1) @ v.float()).to(q.dtype)

    def _sdpa(self, q, k, v, doc_ids):
        if self.window is None and doc_ids is None:                     # global layer: no mask tensor at all
            return F.scaled_dot_product_attention(q, k, v, is_causal=True, enable_gqa=True)
        m = attention_mask(q.shape[2], True, self.window, doc_ids, q.device)   # dense O(S^2) bool mask
        return F.scaled_dot_product_attention(q, k, v, attn_mask=m, enable_gqa=True)

    def _flex(self, q, k, v, doc_ids):
        from torch.nn.attention.flex_attention import create_block_mask, flex_attention
        W, S = self.window, q.shape[2]

        def mask_mod(b, h, q_idx, kv_idx):
            ok = q_idx >= kv_idx
            if W is not None:
                ok = ok & (q_idx - kv_idx <= W)
            if doc_ids is not None:
                ok = ok & (doc_ids[b, q_idx] == doc_ids[b, kv_idx])
            return ok
        bm = create_block_mask(mask_mod, q.shape[0] if doc_ids is not None else None, None, S, S, device=q.device)
        return _compiled_flex()(q, k, v, block_mask=bm, enable_gqa=True)


_FLEX = None


def _compiled_flex():
    global _FLEX
    if _FLEX is None:
        from torch.nn.attention.flex_attention import flex_attention
        _FLEX = torch.compile(flex_attention, dynamic=False)
    return _FLEX


def sdpa_ops_used(fn) -> set[str]:
    """Run fn under the profiler and return the SDPA ATen op names that actually executed."""
    from torch.profiler import ProfilerActivity, profile
    acts = [ProfilerActivity.CPU] + ([ProfilerActivity.CUDA] if torch.cuda.is_available() else [])
    with profile(activities=acts) as prof:
        fn()
    return {e.key for e in prof.key_averages() if "scaled_dot_product" in e.key or e.key == "aten::_attention_math"}


if __name__ == "__main__":
    torch.manual_seed(0)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    dt = torch.bfloat16 if dev == "cuda" else torch.float32
    cfg = AttnConfig(d_model=1024, n_q=24, n_kv=2, d_head=128)        # Kolibri's 12:1 GQA ratio, scaled down
    x = torch.randn(1, 1024, cfg.d_model, device=dev, dtype=dt)
    for lt in ("global", "sliding"):
        m = KolibriStyleAttention(cfg, lt).to(dev, dt)
        with torch.no_grad():
            ref, out = m(x, impl="naive"), m(x, impl="sdpa")
            ops = sdpa_ops_used(lambda: m(x, impl="sdpa"))
        print(f"{lt:8s} layer: max |sdpa - naive| = {(out.float() - ref.float()).abs().max():.3e}  backend ops: {sorted(ops)}")
