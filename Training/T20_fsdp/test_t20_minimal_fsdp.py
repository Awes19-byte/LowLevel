"""Tests for the R4 drill: minimal FSDP must equal single-process training, and its traffic and memory
must follow the ZeRO-3 / ZeRO-2 / no_sync rules from Lesson 20.

Run from the project root:
    /home/o-mahfoudhi/anaconda3/envs/Experiment/bin/python -m pytest Training/T20_fsdp -q
"""
import os
import sys

import pytest
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from minimal_fsdp import Block, flat_shard_layout, launch, mid_row_cuts, train_reference  # noqa: E402

STEPS, N_BLOCKS = 4, 3
CONFIGS = {
    "zero3": dict(steps=STEPS, reshard_after_forward=True),
    "zero2": dict(steps=STEPS, reshard_after_forward=False),
    "ga_sync": dict(steps=STEPS, ga=2, sync_every_micro=True),
    "ga_nosync": dict(steps=STEPS, ga=2, sync_every_micro=False),
}


@pytest.fixture(scope="module", params=[2, 3], ids=["world2", "world3_padded"])
def run(request, tmp_path_factory):
    world = request.param
    out = tmp_path_factory.mktemp(f"t20_w{world}") / "res.pt"
    return world, launch(world, CONFIGS, str(out))


@pytest.fixture(scope="module")
def reference():
    return train_reference(STEPS)


def test_matches_single_process_reference(run, reference):
    _, res = run
    ref_losses, ref_full = reference
    for key in CONFIGS:                       # every variant is the same math as one big-batch process
        assert res[key]["losses"] == pytest.approx(ref_losses, rel=1e-5, abs=1e-6), key
        for got, want in zip(res[key]["full"], ref_full):
            torch.testing.assert_close(got, want, rtol=1e-5, atol=2e-6)


def test_zero3_traffic_is_one_and_a_half_times_zero2(run):
    world, res = run
    z3, z2 = res["zero3"], res["zero2"]
    padded = z3["padded"]
    blocks, head = sum(padded[:N_BLOCKS]), padded[N_BLOCKS]
    # ZeRO-3: every block gathered twice (forward + backward); the head (root) once. ZeRO-2: once each.
    assert z3["ag_calls"] == STEPS * (2 * N_BLOCKS + 1)
    assert z2["ag_calls"] == STEPS * (N_BLOCKS + 1)
    assert z3["ag_elems"] == STEPS * (2 * blocks + head)
    assert z2["ag_elems"] == z2["rs_elems"] == z3["rs_elems"] == STEPS * (blocks + head)
    ratio = (z3["ag_elems"] + z3["rs_elems"]) / (z2["ag_elems"] + z2["rs_elems"])
    assert 1.4 < ratio < 1.5                  # -> 1.5 as the never-resharded root becomes a small fraction


def test_zero3_frees_after_forward_zero2_holds_everything(run):
    _, res = run
    nbytes = res["zero3"]["nbytes"]
    assert res["zero3"]["peak"] == max(nbytes)            # one unit unsharded at a time (no prefetch here)
    assert res["zero2"]["peak"] == sum(nbytes)            # all gathered params live until backward
    events = [e for e, _, _ in res["zero3"]["timeline"]]
    assert events.count("free after forward") == STEPS * N_BLOCKS
    assert events.count("re-gather (backward)") == STEPS * N_BLOCKS


def test_no_sync_trades_memory_for_fewer_reduce_scatters(run):
    _, res = run
    sync, nosync = res["ga_sync"], res["ga_nosync"]
    units = N_BLOCKS + 1
    assert sync["rs_calls"] == STEPS * 2 * units           # reduce-scatter on every micro-step
    assert nosync["rs_calls"] == STEPS * units             # once per optimizer step
    assert nosync["peak"] > sync["peak"]                   # ...paid for with unsharded gradients
    assert nosync["peak"] >= sum(sync["nbytes"])
    for a, b in zip(sync["full"], nosync["full"]):
        torch.testing.assert_close(a, b, rtol=1e-5, atol=2e-6)


def test_flat_shards_cut_matrices_mid_row():
    layout = flat_shard_layout(Block(12, 20), world=3)
    cuts = mid_row_cuts(layout)
    assert (0, "up.weight") in cuts and (1, "up.weight") in cuts   # up.weight straddles ranks 0 and 1
    owners = {r for r, pieces in layout.items() for n, *_ in pieces if n == "up.weight"}
    assert len(owners) == 2                                         # a Muon step would need both ranks
