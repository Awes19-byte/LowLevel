"""Context-parallel attention variants equal dense attention; zigzag balances causal work; positions
must be global per shard; the lesson's cost numbers come out of cost_model.py."""
import math
import os
import sys

import pytest
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import cost_model as cm  # noqa: E402
import cp_sim as cp  # noqa: E402


@pytest.fixture(scope="module")
def qkv():
    torch.manual_seed(0)
    return [torch.randn(4, 64, 16, dtype=torch.float64) for _ in range(3)]


@pytest.mark.parametrize("layout", ["contiguous", "zigzag"])
@pytest.mark.parametrize("P", [2, 4])
def test_ring_attention_equals_dense(qkv, layout, P):
    q, k, v = qkv
    out, _ = cp.ring_attention(q, k, v, P, layout)
    torch.testing.assert_close(out, cp.reference(q, k, v, cp.causal))


def test_zigzag_balances_causal_work(qkv):
    q, k, v = qkv
    _, contiguous = cp.ring_attention(q, k, v, 4, "contiguous")
    _, zigzag = cp.ring_attention(q, k, v, 4, "zigzag")
    assert len(set(zigzag)) == 1                     # every rank does the same work
    assert max(contiguous) / min(contiguous) > 6     # -> 2P-1 = 7 for long chunks
    assert sum(zigzag) == sum(contiguous) == 64 * 65 // 2


def test_swa_halo_is_exact_and_tiny(qkv):
    q, k, v = qkv
    out, halo = cp.swa_halo_attention(q, k, v, 4, window=8)
    torch.testing.assert_close(out, cp.reference(q, k, v, cp.sliding(8)))
    assert halo == [0, 8, 8, 8]                      # vs 48 tokens for a full ring of 4


def test_ulysses_with_gqa_replication(qkv):
    q, _, _ = qkv
    kv = torch.randn(2, 64, 16, dtype=torch.float64)  # 2 KV heads < P = 4: replicate x2
    want = F.scaled_dot_product_attention(q, kv, kv, is_causal=True, enable_gqa=True)
    torch.testing.assert_close(cp.ulysses_attention(q, kv, kv, 4), want)
    with pytest.raises(AssertionError):
        cp.ulysses_attention(q[:3], kv, kv, 4)       # 3 query heads cannot be split 4 ways


def test_rope_needs_global_positions_and_documents_restart(qkv):
    q, k, v = qkv
    lens = [10, 30, 24]
    pos = cp.doc_positions(lens)
    doc = cp.doc_ids_from_positions(pos)
    assert cp.cu_seqlens(lens).tolist() == [0, 10, 40, 64]
    assert doc.tolist() == [0] * 10 + [1] * 30 + [2] * 24     # the mask is recoverable from positions alone
    want = cp.reference(cp.rope(q, pos), cp.rope(k, pos), v, cp.doc_causal(doc))
    torch.testing.assert_close(cp.ring_with_rope(q, k, v, 4, pos, doc), want)
    bad = cp.ring_with_rope(q, k, v, 4, pos, doc, global_positions=False)
    assert float((bad - want).abs().max()) > 0.1


def test_tp_numbers_in_the_lesson():
    k = cm.KOL
    assert cm.tp_message_bytes(k["micro_tokens"], k["d"]) == 251_658_240             # 252 MB per all-reduce
    assert math.isclose(cm.tp_layer_bytes_per_gpu(k["micro_tokens"], k["d"], 4), 1.5099e9, rel_tol=1e-3)
    assert math.isclose(cm.kolibri_layer_flops_per_token(), 5.26e8, rel_tol=2e-3)
    f = 0.4 * cm.PEAK_B200_BF16
    c_l = cm.kolibri_layer_flops_per_token()
    assert math.isclose(cm.tp_ratio(4, 2560, f, cm.NVLINK5, c_l), 0.234, rel_tol=1e-2)
    assert math.isclose(cm.tp_ratio(8, 2560, f, cm.NVLINK5, c_l), 0.545, rel_tol=1e-2)
    assert math.isclose(cm.tp_ratio(8, 16384, 430e12, 450e9), 0.0907, rel_tol=1e-2)  # Llama 3 405B, R11
    assert math.isclose(cm.tp_ratio(8, 16384, 430e12, 50e9), 0.817, rel_tol=1e-2)
    caps = [round(cm.gemm_intensity_cap(n, 2560)) for n in (512, 256, 128, 64)]
    assert caps == [427, 233, 122, 62]                       # K/V (and expert) shards at TP1/2/4/8; ridge 281
    m, n, kk = k["micro_tokens"], 128, 2560                  # exact value at 49,152 tokens is just below the cap
    assert 121 < m * n * kk / (m * kk + kk * n + m * n) < cm.gemm_intensity_cap(n, kk)


def test_cp_numbers_in_the_lesson():
    s, P = 262144, 8
    assert cm.cp_halo_bytes(s, P, 512, 4, 128) == 2**20                              # 1 MiB
    assert cm.cp_ring_bytes(s, P, 4, 128) == 469_762_048                             # 470 MB
    assert round(cm.cp_ulysses_bytes(s, P, 48, 4, 128, replicate_kv=False)) == 763_363_328
    assert round(cm.cp_ulysses_bytes(s, P, 48, 4, 128)) == 822_083_584
    assert math.isclose(cm.attn_fwd_flops_per_rank(s, P, 48, 128), 1.0555e14, rel_tol=1e-3)
    assert round(cm.ring_min_tokens_per_rank(1.1e15, cm.NVLINK5, 48, 4)) == 204
    assert round(cm.ring_min_tokens_per_rank(1.1e15, cm.NIC400, 48, 4)) == 3667
    assert cp.dense_mask_bytes(262144) == 68_719_476_736                             # 68.7 GB as bool
