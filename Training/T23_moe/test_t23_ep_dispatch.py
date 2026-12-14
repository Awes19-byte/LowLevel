import torch

from ep_dispatch import expected_destinations, run


def test_dedup_formula_kolibri():
    distinct, remote = expected_destinations(384, 8, 6)
    assert abs(distinct - 4.43) < 0.01 and abs(remote - 3.88) < 0.01


def test_dedup_formula_matches_monte_carlo():
    g = torch.Generator().manual_seed(0)
    E, P, k = 384, 8, 6
    idx = torch.rand(20000, E, generator=g).topk(k, dim=-1).indices      # k distinct experts per token
    gpu = idx // (E // P)
    distinct = (torch.nn.functional.one_hot(gpu, P).sum(1) > 0).sum(1).float().mean().item()
    assert abs(distinct - expected_destinations(E, P, k)[0]) < 0.03


def test_ep_all_to_all_matches_single_process_gloo():
    results = run(world=4, E=32, k=4, T=256, d=32, f=16)
    assert [r for r, _, _ in results] == [0, 1, 2, 3]
    for _, err, distinct in results:
        assert err < 1e-5                                   # dispatch -> experts -> combine is exact
        assert abs(distinct - expected_destinations(32, 4, 4)[0]) < 0.25
