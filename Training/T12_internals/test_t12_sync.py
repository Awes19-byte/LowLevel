"""set_sync_debug_mode catches .item(), .tolist(), bincount and boolean masks (needs CUDA)."""
import pytest
import torch

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")


def test_naive_router_syncs_and_sync_free_does_not():
    from sync_router import count_syncs, naive, sync_free
    torch.manual_seed(0)
    logits = torch.randn(1024, 32, device="cuda")
    naive(logits, 6), sync_free(logits, 6)                   # warm up
    (c1, splits, o1, _), n_naive = count_syncs(naive, logits, 6)
    (c2, offsets, o2, load), n_free = count_syncs(sync_free, logits, 6)
    assert n_naive >= 3 and n_free == 0                      # bincount (2 on torch 2.13) + tolist + item
    assert torch.equal(c1, c2) and sum(splits) == 1024 * 6 and torch.equal(o1, o2)
    assert offsets[0].item() == 0 and load.is_cuda


def test_common_cases_table():
    from sync_router import common_cases, count_syncs
    res = {name: count_syncs(fn)[1] for name, fn in common_cases()}
    for name in ("loss.item()", "counts.tolist()", "x[x > 0]  (boolean mask)", "torch.nonzero(x > 0)",
                 "torch.bincount(idx, minlength=64)", "if (x > 0).any():"):
        assert res[name] >= 1, name
    for name in ("zeros(64).scatter_add_(0, idx, ones)", "torch.where(x > 0, x, 0.0)",
                 "torch.argsort(idx, stable=True)", "x.max() / 2   (stays on GPU)"):
        assert res[name] == 0, name


def test_error_mode_raises():
    torch.cuda.set_sync_debug_mode("error")
    try:
        with pytest.raises(RuntimeError):
            torch.ones(4, device="cuda").sum().item()
    finally:
        torch.cuda.set_sync_debug_mode("default")
