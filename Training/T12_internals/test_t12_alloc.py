"""Caching-allocator rules and expandable segments, measured in fresh subprocesses (needs CUDA)."""
import pytest
import torch

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
MiB = 2**20


@pytest.fixture(scope="module")
def runs():
    from alloc_stats import run_config
    return {"default": run_config(""), "expandable": run_config("expandable_segments:True")}


def test_rounding_and_segment_sizes(runs):
    r = runs["default"]["rules"]
    assert [x["block"] for x in r] == [1_000_448, 3_000_320, 52_429_312]       # 512 B rounding
    assert [x["reserved"] // MiB for x in r] == [2, 20, 52]                    # 2 MiB / 20 MiB / own segment


def test_allocation_order_fragments_default_but_not_expandable(runs):
    d, e = runs["default"]["order"], runs["expandable"]["order"]
    assert d["16_then_32"]["reserved_MiB"] == 256 and d["32_then_16"]["reserved_MiB"] == 128
    assert e["16_then_32"]["reserved_MiB"] == e["32_then_16"]["reserved_MiB"] < 160   # 7 x 20 MiB pages = 140


def test_wobbling_shapes(runs):
    d, e = runs["default"]["wobble"], runs["expandable"]["wobble"]
    assert d["peak_reserved_MiB"] > 1.2 * d["peak_allocated_MiB"] and d["inactive_split_peak_MiB"] > 50
    assert e["peak_reserved_MiB"] < 1.05 * e["peak_allocated_MiB"] and e["inactive_split_peak_MiB"] == 0
    dc, ec = runs["default"]["wobble_cap"], runs["expandable"]["wobble_cap"]
    assert dc["oom"] and dc["alloc_retries"] >= 1          # free-cache-and-retry (a device sync) before OOM
    assert not ec["oom"]


def test_empty_cache_releases_only_unused_and_syncs(runs):
    c = runs["default"]["empty_cache"]
    assert c["reserved_before_MiB"] == 128 and c["reserved_after_MiB"] == 64 and c["allocated_after_MiB"] == 64
    assert c["device_wide_syncs"] == 1 and c["cudaMalloc_calls_next_alloc"] == 1
