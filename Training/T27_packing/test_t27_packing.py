import os, sys
import numpy as np
import pytest
import torch

sys.path.insert(0, os.path.dirname(__file__))
from packing import (IGNORE, best_fit_decreasing, build_packed_row, concat_chunk_splits, cost_aware_pack,
                     cu_seqlens_from_positions, greedy_pack, pack_stats, packed_attention, per_document_attention,
                     split_long)

torch.manual_seed(0)
DOCS = [120, 300, 450, 600, 800, 1000, 1500, 2048]


def test_bfd_small_example_is_optimal():
    rows = best_fit_decreasing(DOCS, 2048)
    assert sorted(sorted(DOCS[i] for i in r) for r in rows) == [[120, 800, 1000], [300, 600], [450, 1500], [2048]]
    s = pack_stats(rows, DOCS, 2048)
    assert s["rows"] == 4 and abs(s["efficiency"] - 6818 / 8192) < 1e-12        # 83.2 %
    assert concat_chunk_splits(DOCS, 2048) == (4, 3)                              # concat cuts 3 of 8 documents


def test_bfd_near_lower_bound_on_lognormal_lengths():
    rng = np.random.default_rng(0)
    lens = np.clip(rng.lognormal(mean=6.3, sigma=1.0, size=20_000).astype(int), 1, None).tolist()
    pieces, _ = split_long(lens, 4096)
    lower = -(-sum(pieces) // 4096)
    bfd = best_fit_decreasing(pieces, 4096)
    ff = greedy_pack(pieces, 4096)
    assert len(bfd) <= lower + 2                      # real distributions sit at the bound, not at 11/9 OPT
    assert len(bfd) <= len(ff)
    assert sorted(i for r in bfd for i in r) == list(range(len(pieces)))   # every piece exactly once
    assert all(sum(pieces[i] for i in r) <= 4096 for r in bfd)


def test_packed_row_metadata():
    row = build_packed_row([[11, 12, 13], [21, 22, 23, 24, 25], [31]], capacity=14, eos_id=0)
    assert row["cu_seqlens"].tolist() == [0, 4, 10, 12, 14]                  # last segment = 2 padding tokens
    assert row["position_ids"].tolist() == [0, 1, 2, 3, 0, 1, 2, 3, 4, 5, 0, 1, 0, 1]
    assert row["labels"].tolist() == [12, 13, 0, IGNORE, 22, 23, 24, 25, 0, IGNORE, 0, IGNORE, IGNORE, IGNORE]
    assert row["cu_seqlens"].dtype == torch.int32 and row["max_seqlen"] == 6
    assert torch.equal(cu_seqlens_from_positions(row["position_ids"]), row["cu_seqlens"])


def _qkv(S, H=2, D=16, dtype=torch.float64):
    return [torch.randn(H, S, D, dtype=dtype, requires_grad=True) for _ in range(3)]


@pytest.mark.parametrize("window", [None, 4])
def test_packed_masked_attention_equals_per_document(window):
    lens = [7, 3, 12, 1, 9]
    doc_ids = torch.repeat_interleave(torch.arange(len(lens)), torch.tensor(lens))
    cu = torch.tensor([0] + np.cumsum(lens).tolist())
    pos = torch.cat([torch.arange(l) for l in lens])
    q, k, v = _qkv(sum(lens))
    packed = packed_attention(q, k, v, doc_ids, position_ids=pos, window=window)
    ref = per_document_attention(q, k, v, cu, rope_pos=True, window=window)
    assert (packed - ref).abs().max() < 1e-12
    # gradients agree too: one backward through the packed row == per-document backwards
    g = torch.randn_like(ref)
    gp = torch.autograd.grad(packed, (q, k, v), g)
    gr = torch.autograd.grad(ref, (q, k, v), g)
    assert max((a - b).abs().max().item() for a, b in zip(gp, gr)) < 1e-12


def test_position_reset_is_irrelevant_with_mask_but_mask_is_not():
    lens = [10, 6, 8]
    doc_ids = torch.repeat_interleave(torch.arange(3), torch.tensor(lens))
    S = sum(lens)
    reset = torch.cat([torch.arange(l) for l in lens]); global_pos = torch.arange(S)
    q, k, v = _qkv(S)
    with torch.no_grad():
        a = packed_attention(q, k, v, doc_ids, position_ids=reset)
        b = packed_attention(q, k, v, doc_ids, position_ids=global_pos)   # RoPE is relative: shift cancels
        c = packed_attention(q, k, v, doc_ids, position_ids=reset, use_mask=False)
    assert (a - b).abs().max() < 1e-12
    assert (a[:, :10] - c[:, :10]).abs().max() < 1e-12      # first document cannot see anything else anyway
    assert (a[:, 10:] - c[:, 10:]).abs().max() > 1e-2       # later documents change without the mask


def test_mask_saving_matches_sum_of_squares():
    rows = [[0, 1, 2, 3]]
    s = pack_stats(rows, [6, 4, 3, 3], 16)
    assert s["masked_pairs"] == 21 + 10 + 6 + 6 and s["unmasked_pairs"] == 136
    assert abs(s["s_eff"] - 70 / 16) < 1e-12


def test_cost_aware_rl_bins_match_worked_example():
    segs = [200_000, 120_000, 60_000, 40_000, 30_000, 20_000, 10_000, 5_000]
    per_rank = cost_aware_pack(segs, 393_216, n_ranks=2)
    costs = sorted(b["cost"] for bs in per_rank for b in bs)
    assert len(per_rank[0]) == len(per_rank[1]) == 1          # same number of micro-steps on every rank
    assert round(costs[1] / 1e3) == 910 and round(costs[0] / 1e3) == 658
    assert abs(costs[1] / costs[0] - 1.38) < 0.01


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA GPU")
def test_varlen_attn_matches_per_document_on_gpu():
    from torch.nn.attention.varlen import varlen_attn
    lens = [300, 77, 512, 135]
    cu = torch.tensor([0] + np.cumsum(lens).tolist(), dtype=torch.int32, device="cuda")
    H, D = 4, 64
    q, k, v = (torch.randn(sum(lens), H, D, device="cuda", dtype=torch.bfloat16) for _ in range(3))
    out = varlen_attn(q, k, v, cu, cu, max(lens), max(lens), window_size=(-1, 0))   # (-1, 0) = causal
    ref = per_document_attention(*(t.float().cpu().transpose(0, 1) for t in (q, k, v)), cu.cpu().long(),
                                 rope_pos=False).transpose(0, 1)
    assert (out.float().cpu() - ref).abs().max() < 2e-2
    # the default window_size=(-1, -1) is NOT causal: a classic silent bug
    bad = varlen_attn(q, k, v, cu, cu, max(lens), max(lens))
    assert (bad.float().cpu() - ref).abs().max() > 1e-1
