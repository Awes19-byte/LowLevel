"""DTensor TP + SP plan with loss parallelism equals the unsharded model; DTensor emits exactly the
all-gathers / reduce-scatters the Megatron-SP analysis predicts (CPU, gloo, PyTorch 2.13)."""
import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import dtensor_tp  # noqa: E402


@pytest.fixture(scope="module", params=[2, 4], ids=["tp2", "tp4"])
def res(request):
    return request.param, dtensor_tp.run(request.param)


def test_loss_and_grads_match_reference(res):
    _, out = res
    for r in out.values():
        assert r["loss_err"] < 1e-5 and r["grad_err"] < 1e-5


def test_placements(res):
    world, out = res
    r = out[0]
    assert r["w1_placement"] == "(Shard(dim=0),)"      # ColwiseParallel: nn.Linear weight [out, in] split on out
    assert r["w2_placement"] == "(Shard(dim=1),)"      # RowwiseParallel: split on in
    assert r["w1_local_shape"] == (dtensor_tp.FFN // world, dtensor_tp.H)
    assert r["logits_placement"] == "(Shard(dim=2),)"  # vocab-sharded logits for loss_parallel


def test_collective_counts(res):
    _, out = res
    r = out[0]
    # embedding reduce-scatter + 2 blocks x (all-gather, reduce-scatter) + output all-gather
    assert r["fwd_comms"] == {"reduce_scatter_tensor": 3, "all_gather_into_tensor": 3}
    assert r["bwd_comms"] == {"reduce_scatter_tensor": 3, "all_gather_into_tensor": 3}
    assert r["loss_comms"] == {"all_reduce": 3}         # small reductions over the vocab shards, no logit gather
    assert r["norm_grad_placement"] == "(Partial(sum),)"  # norm weight grad: TP all-reduce deferred
