import torch

from moe_layer import swiglu
from router_capacity import (capacity, moe_capacity_forward, moe_dropless_forward, positions_in_expert,
                             skewed_routing)


def _weights(E=16, d=32, f=16, seed=0):
    g = torch.Generator().manual_seed(seed)
    return torch.randn(E, d, 2 * f, generator=g) * 0.1, torch.randn(E, f, d, generator=g) * 0.1


def _reference(x, idx, gates, w13, w2):
    out = torch.zeros_like(x)
    for t in range(x.shape[0]):
        for j in range(idx.shape[1]):
            e = int(idx[t, j])
            out[t] += gates[t, j] * (swiglu(x[t] @ w13[e]) @ w2[e])
    return out


def test_capacity_formula():
    assert capacity(4096, 2, 64, 1.25) == 160                # ceil(4096*2/64*1.25)
    assert capacity(8192, 2, 64, 1.25) == 320
    assert capacity(10, 3, 7, 1.0) == 5                       # ceil(30/7)


def test_dropless_matches_reference():
    torch.manual_seed(0)
    x = torch.randn(48, 32)
    idx, gates = skewed_routing(48, 16, 3, skew=0.5)
    w13, w2 = _weights()
    torch.testing.assert_close(moe_dropless_forward(x, idx, gates, w13, w2), _reference(x, idx, gates, w13, w2),
                               atol=1e-5, rtol=1e-5)


def test_huge_capacity_drops_nothing_and_equals_dropless():
    torch.manual_seed(0)
    x = torch.randn(64, 32)
    idx, gates = skewed_routing(64, 16, 2, skew=1.0)
    w13, w2 = _weights()
    y, s = moe_capacity_forward(x, idx, gates, w13, w2, cf=16 / 2)   # C >= T: nothing can overflow
    assert s["dropped"] == 0.0
    torch.testing.assert_close(y, moe_dropless_forward(x, idx, gates, w13, w2), atol=1e-5, rtol=1e-5)


def test_drops_fall_and_padding_grows_with_cf_under_skew():
    x = torch.randn(2048, 32)
    idx, gates = skewed_routing(2048, 16, 2, skew=0.5)
    w13, w2 = _weights()
    stats = [moe_capacity_forward(x, idx, gates, w13, w2, cf)[1] for cf in (1.0, 1.25, 2.0)]
    drops = [s["dropped"] for s in stats]
    pads = [s["padding"] for s in stats]
    assert drops[0] > drops[1] > drops[2] > 0.0              # skew: even CF 2 drops some copies
    assert pads[0] < pads[1] < pads[2]                       # ... while padding (wasted rows) grows


def test_first_choices_have_priority_and_dropped_tokens_ride_the_residual():
    T, E, k = 8, 4, 2
    idx = torch.stack([torch.zeros(T, dtype=torch.long), torch.ones(T, dtype=torch.long)], 1)  # all: (0, 1)
    pos = positions_in_expert(idx, E)
    assert pos[:, 0].tolist() == list(range(T))              # token order inside expert 0
    x = torch.randn(T, 32)
    w13, w2 = _weights(E=E)
    gates = torch.full((T, k), 0.5)
    y, s = moe_capacity_forward(x, idx, gates, w13, w2, cf=1.0)   # C = ceil(8*2/4) = 4
    assert s["C"] == 4 and s["tokens_fully_dropped"] == 4
    assert torch.all(y[4:] == 0)                             # tokens 4..7 got no expert output
    assert torch.all(y[:4].abs().sum(1) > 0)
