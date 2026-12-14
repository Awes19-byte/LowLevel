"""Side-stream hazards (needs CUDA). Checks invariants that do not depend on how loaded the GPU is."""
import pytest
import torch

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")


def test_allocator_reuses_address_on_same_stream_without_fix():
    from stream_race import use_after_free
    r = use_after_free("none")
    assert r["same_address"]                       # the allocator ignores the side stream entirely
    if r["read_after_reuse"]:                      # whenever the comm read after the overwrite, it got 7s
        assert not r["ok"] and r["side_sum"] == 7.0 * r["expected"]


@pytest.mark.parametrize("fix", ["record_stream", "keepalive"])
def test_fixes_are_correct(fix):
    from stream_race import use_after_free
    for _ in range(2):
        assert use_after_free(fix)["ok"]


def test_keepalive_reuses_one_block_safely():
    from stream_race import use_after_free
    assert use_after_free("keepalive")["same_address"]


def test_read_before_write():
    from stream_race import read_before_write
    assert not read_before_write(fix=False, schedule="adversarial")["ok"]   # forced bad order: stale data
    assert read_before_write(fix=True)["ok"]


def test_run_ahead_footprint():
    from stream_race import run_ahead
    k = run_ahead(fix="keepalive", inflight=2)
    r = run_ahead(fix="record_stream")
    assert k["ok"] and r["ok"]
    assert k["distinct_blocks"] == 2               # fixed, chosen by you
    assert r["distinct_blocks"] >= 2               # grows with CPU run-ahead (6 on an idle GPU)
