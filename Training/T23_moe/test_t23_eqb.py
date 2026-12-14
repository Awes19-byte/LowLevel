import torch

from eqb import bf16_key, eqb_bias, eqb_select, key_to_bf16


def _rank_margins(ranks=6, mbs=2, T=300, E=24, seed=0):
    g = torch.Generator().manual_seed(seed)
    # ranks see different data (different shifts): local quantiles disagree with the global one
    return [(torch.randn(T, E, generator=g) * 0.7 + 0.3 * (r % 3) - 0.2).bfloat16()
            for r in range(ranks) for _ in range(mbs)]


def test_key_is_order_preserving_and_invertible():
    x = (torch.randn(5000) * 10).bfloat16()
    x = torch.cat([x, torch.tensor([0.0, -0.0, 1.0, -1.0], dtype=torch.bfloat16)])
    keys = bf16_key(x)
    xs = x.float()
    o = torch.argsort(keys, stable=True)
    assert torch.all(xs[o][1:] >= xs[o][:-1])                # keys sort like the floats
    assert torch.equal(key_to_bf16(keys).view(torch.int16), x.view(torch.int16))   # bit-exact round trip


def test_two_pass_radix_select_equals_global_kthvalue():
    parts = _rank_margins()
    pooled = torch.cat(parts).float()
    r = pooled.shape[0] * 6 // 24
    got = eqb_select(parts, r).float()
    want = pooled.kthvalue(r, dim=0).values
    assert torch.equal(got, want)                            # exact, not approximately equal


def test_partition_invariance_vs_rank_averaging():
    parts = _rank_margins()
    pooled = torch.cat(parts)
    r = pooled.shape[0] // 4
    perm = torch.randperm(pooled.shape[0], generator=torch.Generator().manual_seed(5))
    shuffled = list(pooled[perm].split([1000, 1, 799, 900, 300, 600]))   # different ranks, uneven sizes
    assert torch.equal(eqb_select(parts, r), eqb_select(shuffled, r))
    n_local = parts[0].shape[0]
    avg_local = torch.stack([p.float().kthvalue(max(1, r * n_local // pooled.shape[0]), dim=0).values
                             for p in parts]).mean(0)
    assert (avg_local - eqb_select(parts, r).float()).abs().max() > 0.01   # "quantiles don't average"


def test_one_eqb_update_flattens_a_skewed_router():
    torch.manual_seed(0)
    E, K = 32, 4
    pop = torch.randn(E)
    logits = [(torch.randn(400, E) + pop).bfloat16() for _ in range(8)]
    bias = torch.zeros(E)
    load = lambda b: torch.bincount(torch.cat([(z.float() + b).topk(K).indices for z in logits]).flatten(),
                                    minlength=E).float()
    before, after = load(bias), load(eqb_bias(logits, bias, K))
    assert after.max() / after.mean() - 1 < 0.2 * (before.max() / before.mean() - 1)


def test_kolibri_communication_volume():
    per_layer = 2 * 256 * 384 * 4                            # two all-reduces of 256 bins x 384 experts, int32
    assert per_layer == 768 * 1024
    assert per_layer * 50 / 2**20 == 37.5                    # MiB per optimizer step
