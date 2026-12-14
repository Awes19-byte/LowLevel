import pytest
import torch

from moe_layer import (MoELayer, bias_sign_update, dense_reference, maxvio, permute, topk_low_index_wins,
                       topk_packed_bf16, unpermute)


def _layer(**kw):
    torch.manual_seed(0)
    return MoELayer(d=32, f=16, n_experts=8, k=2, std=0.2, **kw)


def test_grouped_padded_loop_match_dense_reference_cpu():
    layer = _layer()
    x = torch.randn(64, 32)
    with torch.no_grad():
        ref = dense_reference(layer, x)
        for impl in ("loop", "padded", "grouped"):
            y, counts = layer(x, impl=impl)
            torch.testing.assert_close(y, ref, atol=1e-5, rtol=1e-5)
    assert int(counts.sum()) == 64 * 2                       # every copy is computed exactly once


def test_folding_prob_into_activation_is_exact():
    a, b = _layer(fold_probs=True), _layer(fold_probs=False)
    b.load_state_dict(a.state_dict())
    x = torch.randn(48, 32)
    with torch.no_grad():
        torch.testing.assert_close(a(x)[0], b(x)[0], atol=1e-5, rtol=1e-5)   # W2(p*h) == p*(W2 h)


def test_permutation_invariants():
    torch.manual_seed(1)
    T, k, E = 100, 3, 16
    idx = torch.rand(T, E).topk(k, dim=-1).indices
    order, counts, offs = permute(idx, E)
    flat = idx.reshape(-1)
    assert int(counts.sum()) == T * k and int(offs[-1]) == T * k
    assert torch.all(flat[order][1:] >= flat[order][:-1])    # grouped by expert
    assert torch.all(offs[1:] >= offs[:-1])
    copy_id = torch.arange(T * k, dtype=torch.float32)[:, None]
    back = unpermute(copy_id[order], order, T, k)            # un-permute + sum of the k copy ids
    torch.testing.assert_close(back, copy_id.view(T, k, 1).sum(1))


def test_bias_changes_selection_but_not_gate_values():
    layer = _layer()
    x = torch.randn(32, 32)
    layer.router.expert_bias[3] = 100.0                      # force expert 3 into every top-k
    idx, gates, scores = layer.router(x)
    assert torch.all((idx == 3).any(dim=1))
    g3 = gates[idx == 3]
    torch.testing.assert_close(g3, scores[:, 3])             # gate = sigmoid(logit), bias NOT included


def test_tie_break_is_deterministic_low_index():
    s = torch.tensor([[0.5, 0.9, 0.9, 0.1, 0.9]])
    assert topk_low_index_wins(s, 2).tolist() == [[1, 2]]
    big = s.repeat(1000, 1)
    assert torch.all(topk_low_index_wins(big, 3) == torch.tensor([1, 2, 4]))


def test_packed_key_topk_is_tie_free_and_matches_stable_sort():
    g = torch.Generator().manual_seed(3)
    s = (torch.randn(2000, 384, generator=g) * 0.02 + 1.0).bfloat16()   # bf16 grid near 1.0: many ties
    assert (s.float().unsqueeze(-1) == s.float().unsqueeze(-2)).any(-1).any()
    want = topk_low_index_wins(s.float(), 7)
    got = topk_packed_bf16(s, 7)
    assert torch.equal(got, want)                            # same experts, same order, ties -> low index


def test_router_receives_gradient_and_shared_expert_is_added():
    layer = _layer()
    x = torch.randn(40, 32)
    y, _ = layer(x)
    y.square().sum().backward()
    assert layer.router.gate.weight.grad.abs().sum() > 0     # router learns through the gate values
    with torch.no_grad():
        layer.shared = None
        y_routed, _ = layer(x)
    assert not torch.allclose(y.detach(), y_routed)


def test_bias_sign_update_reduces_imbalance():
    torch.manual_seed(2)
    layer = MoELayer(d=16, f=8, n_experts=16, k=2, n_shared=0)
    x = torch.randn(2048, 16)
    x[:, 0] = 1.0                                            # a constant feature ...
    with torch.no_grad():
        layer.router.gate.weight[:, 0] = torch.linspace(-1.5, 1.5, 16)   # ... makes some experts popular
    start = None
    for _ in range(300):
        with torch.no_grad():
            idx, _, _ = layer.router(x)
        counts = torch.bincount(idx.flatten(), minlength=16)
        start = maxvio(counts) if start is None else start
        bias_sign_update(layer.router.expert_bias, counts, u=0.01)
    assert maxvio(counts) < 0.25 * start


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA (F.grouped_mm, bf16, SM>=80)")
def test_grouped_mm_path_matches_loop_bf16_gpu():
    torch.manual_seed(0)
    layer = MoELayer(d=64, f=32, n_experts=16, k=4, std=0.1).cuda()
    x = torch.randn(512, 64, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    y_g, _ = layer(x, impl="grouped")
    y_l, _ = layer(x, impl="loop")
    torch.testing.assert_close(y_g.float(), y_l.float(), atol=2e-2, rtol=2e-2)
    y_g.float().sum().backward()                             # grouped_mm has a backward
    assert layer.w13.grad is not None and torch.isfinite(layer.w13.grad).all()
