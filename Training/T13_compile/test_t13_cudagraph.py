"""A whole training step in one CUDA graph: bitwise parity with eager, the classic capture bugs, and a speed invariant."""
import os
import sys

import pytest
import torch

sys.path.insert(0, os.path.dirname(__file__))
import t13_cudagraph as cg  # noqa: E402

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA graphs need a GPU")


def test_graphed_step_is_bitwise_equal_to_eager():
    batches = cg.make_data(12)
    me, le = cg.train_eager(batches)
    mg, lg = cg.train_graphed(batches, warmup=3)
    assert le == lg                                                    # same kernels, same order, same bits
    assert all(torch.equal(a, b) for a, b in zip(me.parameters(), mg.parameters()))


def test_capturing_before_optimizer_state_exists_is_a_silent_bug():
    batches = cg.make_data(8)
    me, _ = cg.train_eager(batches)
    mb, opt = cg.train_graphed_without_warmup(batches)
    p = next(mb.parameters())
    assert opt.state[p]["step"].item() == 1.0                          # state re-initialised by every replay
    assert not all(torch.equal(a, b) for a, b in zip(me.parameters(), mb.parameters()))


def test_param_grad_assignment_is_not_replayed():
    grads_none, unchanged = cg.grads_vanish_demo()
    assert grads_none and unchanged


def test_host_sync_inside_capture_fails():
    assert cg.sync_in_capture_fails().startswith("FAILED")


def test_replay_is_faster_than_eager_when_launch_bound():
    t_eager, t_graph = cg.timing(layers=16)                           # ~350 small kernels per step
    assert t_graph < t_eager, (t_graph, t_eager)
