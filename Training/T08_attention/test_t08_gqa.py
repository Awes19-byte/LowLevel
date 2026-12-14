"""Tests for the Kolibri-style GQA attention block (R1): naive vs SDPA vs varlen vs FlexAttention,
plus the document-masking facts from the lesson. Run:  python -m pytest Training/T08_attention -q
FlexAttention compiles a Triton kernel (~10-30 s); set T08_SKIP_FLEX=1 to skip it.
"""
import os
import sys
import warnings

import pytest
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(__file__))
from gqa_attention import AttnConfig, KolibriStyleAttention, attention_mask, sdpa_ops_used  # noqa: E402

CUDA = torch.cuda.is_available()
SMALL = AttnConfig(d_model=256, n_q=12, n_kv=1, d_head=64, window=64)   # 12:1 GQA like Kolibri (48:4)


def make(layer_type, cfg=SMALL, device="cpu", dtype=torch.float32, seed=0):
    torch.manual_seed(seed)
    m = KolibriStyleAttention(cfg, layer_type).to(device=device, dtype=dtype)
    with torch.no_grad():                                   # non-trivial QK-norm gains
        m.q_norm.weight.uniform_(0.5, 1.5)
        m.k_norm.weight.uniform_(0.5, 1.5)
    return m


@pytest.mark.parametrize("layer_type", ["global", "sliding"])
def test_naive_vs_sdpa_fp32_cpu(layer_type):
    m = make(layer_type)
    x = torch.randn(2, 200, SMALL.d_model)                 # S=200 > window=64: the window really bites
    with torch.no_grad():
        torch.testing.assert_close(m(x, impl="sdpa"), m(x, impl="naive"), atol=1e-5, rtol=1e-4)


def test_qk_norm_before_rope_and_nope_in_global():
    m_s, m_g = make("sliding"), make("global")
    m_g.load_state_dict(m_s.state_dict())
    x = torch.randn(1, 32, SMALL.d_model)
    with torch.no_grad():
        qs, ks, _ = m_s.qkv(x)
        qg, kg, _ = m_g.qkv(x)
        # RoPE is a rotation: it keeps the per-head norm that QK-RMSNorm produced ...
        torch.testing.assert_close(qs.norm(dim=-1), qg.norm(dim=-1), atol=1e-4, rtol=1e-4)
        # ... and position 0 is not rotated; later positions are (global layers stay NoPE)
        torch.testing.assert_close(qs[:, :, 0], qg[:, :, 0])
        assert not torch.allclose(qs[:, :, 5], qg[:, :, 5])


def test_packing_without_doc_mask_changes_the_model():
    m = make("global")
    lens = [40, 70, 50]
    x = torch.randn(1, sum(lens), SMALL.d_model)
    doc = torch.repeat_interleave(torch.arange(3), torch.tensor(lens))[None]
    with torch.no_grad():
        alone = m(x[:, 40:110], impl="naive")              # document 2 on its own
        packed_causal = m(x, impl="naive")[:, 40:110]      # packed, causal only: sees document 1
        packed_masked = m(x, doc_ids=doc, impl="naive")[:, 40:110]
    assert (packed_causal - alone).abs().max() > 1e-2      # cross-document attention leaked in
    torch.testing.assert_close(packed_masked, alone, atol=1e-5, rtol=1e-4)


def test_rope_position_reset_irrelevant_with_doc_mask():
    m = make("sliding")
    lens = [40, 70, 50]
    S = sum(lens)
    x = torch.randn(1, S, SMALL.d_model)
    doc = torch.repeat_interleave(torch.arange(3), torch.tensor(lens))[None]
    reset = torch.cat([torch.arange(n) for n in lens])
    with torch.no_grad():
        a = m(x, positions=torch.arange(S), doc_ids=doc, impl="naive")
        b = m(x, positions=reset, doc_ids=doc, impl="naive")
        c = m(x, positions=reset, impl="naive")             # reset WITHOUT the mask: model changes
    torch.testing.assert_close(a, b, atol=2e-5, rtol=1e-4)  # RoPE depends only on q_pos - k_pos
    assert (c - a).abs().max() > 1e-3


def test_sdpa_doc_mask_matches_naive_cpu():
    m = make("sliding")
    lens = [100, 60, 40]
    x = torch.randn(1, sum(lens), SMALL.d_model)
    doc = torch.repeat_interleave(torch.arange(3), torch.tensor(lens))[None]
    with torch.no_grad():
        torch.testing.assert_close(m(x, doc_ids=doc, impl="sdpa"), m(x, doc_ids=doc, impl="naive"),
                                   atol=1e-5, rtol=1e-4)


@pytest.mark.skipif(not CUDA, reason="needs a CUDA GPU")
def test_bf16_cuda_and_which_backend_ran():
    cfg = AttnConfig(d_model=1024, n_q=24, n_kv=2, d_head=128, window=512)
    x = torch.randn(1, 1024, cfg.d_model, device="cuda", dtype=torch.bfloat16)
    seen = {}
    for lt in ("global", "sliding"):
        m = make(lt, cfg, "cuda", torch.bfloat16)
        with torch.no_grad():
            ref, out = m(x, impl="naive").float(), m(x, impl="sdpa").float()
            seen[lt] = sdpa_ops_used(lambda: m(x, impl="sdpa"))
        assert (out - ref).abs().max() / ref.abs().max() < 2e-2
    print("\nSDPA ops:", {k: sorted(v) for k, v in seen.items()})
    # Global layer (is_causal, no mask tensor) gets a fused kernel ...
    assert seen["global"] & {"aten::_scaled_dot_product_flash_attention",
                             "aten::_scaled_dot_product_cudnn_attention"}
    # ... while a dense band mask + enable_gqa has no fused kernel on 2.13 and silently drops to math.
    if torch.__version__.startswith("2.13"):
        assert "aten::_scaled_dot_product_attention_math" in seen["sliding"]


@pytest.mark.skipif(not CUDA, reason="needs a CUDA GPU")
def test_forcing_flash_with_a_mask_raises():
    from torch.nn.attention import SDPBackend, sdpa_kernel
    q = torch.randn(1, 4, 256, 64, device="cuda", dtype=torch.bfloat16)
    mask = attention_mask(256, True, 64, None, "cuda")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        with sdpa_kernel([SDPBackend.FLASH_ATTENTION]):
            with pytest.raises(RuntimeError, match="No available kernel"):
                F.scaled_dot_product_attention(q, q, q, attn_mask=mask)
            F.scaled_dot_product_attention(q, q, q, is_causal=True)    # fine without a mask tensor


@pytest.mark.skipif(not CUDA, reason="needs a CUDA GPU")
def test_varlen_window_matches_naive():
    from torch.nn.attention.varlen import varlen_attn
    torch.manual_seed(0)
    lens = torch.tensor([300, 500, 224], dtype=torch.int32)
    T, H, Hkv, D, W = int(lens.sum()), 12, 1, 64, 64
    cu = torch.zeros(4, dtype=torch.int32, device="cuda")
    cu[1:] = lens.cuda().cumsum(0)
    q = torch.randn(T, H, D, device="cuda", dtype=torch.bfloat16)
    k = torch.randn(T, Hkv, D, device="cuda", dtype=torch.bfloat16)
    v = torch.randn_like(k)
    out = varlen_attn(q, k, v, cu, cu, int(lens.max()), int(lens.max()), window_size=(W, 0), enable_gqa=True)
    doc = torch.repeat_interleave(torch.arange(3, device="cuda"), lens.cuda().long())[None]
    mask = attention_mask(T, True, W, doc, "cuda")                       # [1, 1, T, T]
    ref = F.scaled_dot_product_attention(q.float().transpose(0, 1)[None], k.float().repeat_interleave(H, 1).transpose(0, 1)[None],
                                         v.float().repeat_interleave(H, 1).transpose(0, 1)[None], attn_mask=mask)
    assert (out.float() - ref[0].transpose(0, 1)).abs().max() < 2e-2


@pytest.mark.skipif(not CUDA or os.environ.get("T08_SKIP_FLEX") == "1", reason="needs CUDA; FlexAttention compiles")
def test_flex_sliding_window_and_docs_match_naive():
    cfg = AttnConfig(d_model=512, n_q=12, n_kv=1, d_head=64, window=128)
    m = make("sliding", cfg, "cuda", torch.float32)
    x = torch.randn(1, 512, cfg.d_model, device="cuda")
    doc = torch.repeat_interleave(torch.arange(3, device="cuda"), torch.tensor([200, 200, 112], device="cuda"))[None]
    with torch.no_grad():
        for d in (None, doc):
            torch.testing.assert_close(m(x, doc_ids=d, impl="flex"), m(x, doc_ids=d, impl="naive"),
                                       atol=2e-4, rtol=2e-3)
