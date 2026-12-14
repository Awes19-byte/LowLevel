"""Tests for the block-wise (FlashAttention-style) forward/backward. Run:
    python -m pytest Training/T08_attention -q
"""
import math
import os
import sys

import pytest
import torch

sys.path.insert(0, os.path.dirname(__file__))
from blockwise_attention import (TileStats, blockwise_attention, blockwise_attention_forward,  # noqa: E402
                                 classify_tiles, dense_mask, make_mask_mod, naive_attention,
                                 online_softmax_stats, unsafe_softmax)

CUDA = torch.cuda.is_available()


def rand_qkv(B=1, H=2, S=300, D=32, dtype=torch.float32, device="cpu", seed=0):
    g = torch.Generator(device="cpu").manual_seed(seed)
    return [torch.randn(B, H, S, D, generator=g).to(device=device, dtype=dtype) for _ in range(3)]


def test_online_softmax_worked_example():
    # blocks [2, 1] then [5, 0]: m = 5, l = e^-3 + e^-4 + 1 + e^-5 = 1.0748
    m, l = online_softmax_stats([[2.0, 1.0], [5.0, 0.0]])
    assert m == 5.0
    assert abs(l - sum(math.exp(x - 5.0) for x in (2, 1, 5, 0))) < 1e-12
    assert abs(l - 1.0748) < 1e-4


@pytest.mark.parametrize("mask", ["none", "causal", "window", "docs"])
@pytest.mark.parametrize("blocks", [(64, 64), (128, 32)])
def test_forward_matches_naive_fp32(mask, blocks):
    q, k, v = rand_qkv(S=300)                          # 300 is NOT a multiple of the tile sizes
    doc_ids = torch.repeat_interleave(torch.arange(3), torch.tensor([90, 150, 60]))
    mm = {"none": None, "causal": make_mask_mod(True), "window": make_mask_mod(True, window=40),
          "docs": make_mask_mod(True, doc_ids=doc_ids)}[mask]
    o, lse = blockwise_attention_forward(q, k, v, mm, block_q=blocks[0], block_k=blocks[1])
    ref, ref_lse = naive_attention(q, k, v, mm, return_lse=True)
    torch.testing.assert_close(o, ref, atol=2e-6, rtol=1e-5)
    torch.testing.assert_close(lse, ref_lse, atol=2e-5, rtol=1e-5)   # LSE = m + log(l) = logsumexp(row)


def test_lazy_rescaling_is_exact_and_rarer():
    q, k, v = rand_qkv(S=512, D=64)
    q = q * 3.0                                         # sharper softmax: maxima move more
    mm = make_mask_mod(True)
    s_always, s_lazy = TileStats(), TileStats()
    o1, l1 = blockwise_attention_forward(q, k, v, mm, block_q=64, block_k=64, stats=s_always)
    o2, l2 = blockwise_attention_forward(q, k, v, mm, block_q=64, block_k=64, tau=8.0, stats=s_lazy)
    torch.testing.assert_close(o1, o2, atol=2e-6, rtol=1e-5)
    torch.testing.assert_close(l1, l2, atol=2e-5, rtol=1e-5)
    assert s_lazy.rescales < s_always.rescales


def test_numerical_stability_large_logits():
    q, k, v = rand_qkv(S=256, D=64)
    q = q * 40.0                                        # logits reach several hundred: exp() overflows fp32
    s = (q @ k.transpose(-1, -2)) / math.sqrt(64)
    assert s.max() > 89.0                               # exp(88.7) is the fp32 limit
    assert not torch.isfinite(unsafe_softmax(s)).all()  # textbook softmax -> inf/inf = NaN
    o, lse = blockwise_attention_forward(q, k, v, make_mask_mod(True), block_q=64, block_k=64)
    assert torch.isfinite(o).all() and torch.isfinite(lse).all()
    torch.testing.assert_close(o, naive_attention(q, k, v, make_mask_mod(True)), atol=1e-5, rtol=1e-4)


def test_bf16_inputs_fp32_accumulation():
    q, k, v = rand_qkv(S=256, D=64, dtype=torch.bfloat16)
    o, _ = blockwise_attention_forward(q, k, v, make_mask_mod(True, window=64), block_q=64, block_k=64)
    ref = naive_attention(q.float(), k.float(), v.float(), make_mask_mod(True, window=64))
    assert o.dtype == torch.bfloat16
    assert (o.float() - ref).abs().max() < 2e-2         # one bf16 rounding of O, accumulation in fp32


@pytest.mark.parametrize("mask", ["causal", "window"])
def test_backward_matches_autograd_fp32(mask):
    mm = make_mask_mod(True) if mask == "causal" else make_mask_mod(True, window=50)
    q, k, v = [t.requires_grad_() for t in rand_qkv(S=200, D=32)]
    do = torch.randn(1, 2, 200, 32, generator=torch.Generator().manual_seed(1))
    blockwise_attention(q, k, v, mm, 64, 32).backward(do)
    g_blk = [t.grad.clone() for t in (q, k, v)]
    for t in (q, k, v):
        t.grad = None
    naive_attention(q, k, v, mm).backward(do)
    for gb, gr in zip(g_blk, (q.grad, k.grad, v.grad)):
        torch.testing.assert_close(gb, gr, atol=1e-5, rtol=1e-4)


def test_gradcheck_float64():
    q, k, v = [t.double().requires_grad_() for t in rand_qkv(B=1, H=1, S=11, D=4)]
    mm = make_mask_mod(True, window=5)
    assert torch.autograd.gradcheck(lambda a, b, c: blockwise_attention(a, b, c, mm, 4, 3), (q, k, v))


def test_dS_identity():
    # sum_k P_ik dP_ik == rowsum(dO_i * O_i): the D_i term of dS = P o (dP - D)
    q, k, v = rand_qkv(S=64, D=16)
    s = (q @ k.transpose(-1, -2)) / 4.0
    p = torch.softmax(s, -1)
    o = p @ v
    do = torch.randn_like(o)
    dp = do @ v.transpose(-1, -2)
    torch.testing.assert_close((p * dp).sum(-1), (do * o).sum(-1), atol=1e-5, rtol=1e-5)


def test_tile_counts_sliding_window_kolibri():
    # Kolibri SWA: 512 preceding keys + current; 128x128 tiles -> 5 KV tiles per interior query tile
    st = classify_tiles(4096, 128, 128, make_mask_mod(True, window=512))
    assert max(st.per_q_tile) == 5
    assert st.per_q_tile[:5] == [1, 2, 3, 4, 5]
    n = 4096 // 128
    assert st.computed == 1 + 2 + 3 + 4 + 5 * (n - 4)
    # interior query tiles (index >= 4): 3 full tiles + 2 partial ones (diagonal + window edge);
    # the first 4 query tiles have no window edge yet, only the diagonal
    assert st.partial == 4 + 2 * (n - 4)
    assert st.full == (0 + 1 + 2 + 3) + 3 * (n - 4)
    # useful fraction of the computed scores for an interior tile: 128*513 / (5*128*128) = 80%
    allowed = dense_mask(4096, 4096, make_mask_mod(True, window=512))[2048:2176].sum().item()
    assert allowed == 128 * 513


def test_tile_counts_causal():
    n = 32
    st = classify_tiles(n * 128, 128, 128, make_mask_mod(True))
    assert st.computed == n * (n + 1) // 2 and st.partial == n and st.skipped == n * (n - 1) // 2


@pytest.mark.skipif(not CUDA, reason="needs a CUDA GPU")
def test_blockwise_vs_torch_sdpa_cuda():
    q, k, v = rand_qkv(B=2, H=4, S=512, D=128, dtype=torch.bfloat16, device="cuda")
    o, _ = blockwise_attention_forward(q, k, v, make_mask_mod(True), block_q=128, block_k=128)
    ref = torch.nn.functional.scaled_dot_product_attention(q, k, v, is_causal=True)
    assert (o.float() - ref.float()).abs().max() < 2e-2
