"""GPU tests: MoE expert GEMMs without a hidden host sync, and grouped == per-expert loop."""
import pytest
import torch

from grouped import count_syncs, expert_counts, experts_grouped, experts_host_loop, route

cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA GPU")
E, T, D, F = 16, 1024, 64, 32


@cuda
def test_device_side_offsets_do_not_sync():
    assert count_syncs(lambda: route(T, E)) == 0


@cuda
def test_host_offsets_and_bincount_do_sync():
    idx, order, counts, offs = route(T, E)
    x = torch.randn(T, D, device="cuda", dtype=torch.bfloat16)
    w = torch.randn(E, D, F, device="cuda", dtype=torch.bfloat16)
    assert count_syncs(lambda: experts_host_loop(x[order], w, counts)) >= 1     # .tolist()
    assert count_syncs(lambda: torch.bincount(idx, minlength=E)) >= 1          # output size depends on max(idx)


@cuda
def test_counts_match_bincount():
    idx, _, counts, offs = route(T, E, k=2, seed=3)
    assert torch.equal(counts, torch.bincount(idx, minlength=E))
    assert offs.dtype == torch.int32 and int(offs[-1]) == T * 2


@cuda
def test_grouped_matches_loop_including_empty_expert():
    torch.manual_seed(0)
    idx = torch.randint(0, E, (T,), device="cuda")
    idx[idx == 5] = 6                                                # expert 5 receives no tokens
    order = torch.argsort(idx, stable=True)
    counts = expert_counts(idx, E)
    offs = torch.cumsum(counts, 0).to(torch.int32)
    x = torch.randn(T, D, device="cuda", dtype=torch.bfloat16)
    w = torch.randn(E, D, F, device="cuda", dtype=torch.bfloat16) / D ** 0.5
    xs = x[order]
    torch.testing.assert_close(experts_grouped(xs, w, offs).float(), experts_host_loop(xs, w, counts).float(),
                               rtol=1.6e-2, atol=1e-2)
