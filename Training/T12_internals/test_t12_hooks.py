"""Hook order, engine threads and DDP-style bucketing (CPU; the thread test needs CUDA)."""

import pytest
import torch

from hook_order import bucket_demo, trace_hooks

pytestmark = pytest.mark.filterwarnings("ignore:Full backward hook is firing")


def pos(ev, prefix):
    return next(i for i, e in enumerate(ev) if e.startswith(prefix))


def test_forward_hooks_and_saved_tensor_packing():
    ev = trace_hooks("cpu", input_requires_grad=True)
    bw = ev.index("--- backward() ---")
    assert pos(ev, "fwd_pre      L0") < pos(ev, "fwd_post     L0") < pos(ev, "fwd_pre      L1")
    packs = [i for i, e in enumerate(ev) if e.startswith("pack")]
    unpacks = [i for i, e in enumerate(ev) if e.startswith("unpack")]
    assert packs and all(i < bw for i in packs)            # pack at save time (forward)
    assert len(unpacks) == len(packs) and all(i > bw for i in unpacks)


def test_backward_runs_in_reverse_and_tensor_hook_precedes_accumulation():
    ev = trace_hooks("cpu", input_requires_grad=True)
    for name in ("L1.weight", "L1.bias", "L0.weight", "L0.bias"):
        assert pos(ev, f"tensor_hook  {name}") < pos(ev, f"post_acc     {name}")
        assert f"post_acc     {name} grad_ready=True" in ev   # .grad is already set inside the hook
    assert pos(ev, "post_acc     L1.weight") < pos(ev, "tensor_hook  L0.weight")   # last layer first
    assert pos(ev, "mod_bwd_pre  L1") < pos(ev, "mod_bwd_post L1") < pos(ev, "mod_bwd_pre  L0")
    assert ev[-1].startswith("end_callback")                 # queue_callback runs after the whole graph


def test_module_backward_hook_fires_early_when_input_needs_no_grad():
    """The first layer's input does not require grad: its full backward hook fires on the OUTPUT grads,
    before its own weight grads exist. FSDP2's root callback handles exactly this case."""
    ev = trace_hooks("cpu", input_requires_grad=False)
    assert pos(ev, "mod_bwd_post L0") < pos(ev, "post_acc     L0.weight")
    ev2 = trace_hooks("cpu", input_requires_grad=True)
    assert pos(ev2, "mod_bwd_post L0") > pos(ev2, "post_acc     L0.weight")


def test_buckets_fill_in_reverse_and_fire_when_complete():
    red = bucket_demo()
    assert red.buckets[0][0] == "3.bias" and red.buckets[-1][-1] == "0.weight"
    ready = [i for i, e in enumerate(red.events) if e.startswith("bucket")]
    assert len(ready) == len(red.buckets)
    for b, i in enumerate(ready):                            # each bucket fires right after its last grad
        last = max(red.events.index(f"grad {n}") for n in red.buckets[b])
        assert i == last + 1


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_cuda_backward_runs_on_device_worker_thread():
    ev = trace_hooks("cuda")
    hooks = [e for e in ev if e.startswith("tensor_hook")]
    assert hooks and all(e.endswith("[worker]") for e in hooks)
    cpu = [e for e in trace_hooks("cpu") if e.startswith("tensor_hook")]
    assert all(e.endswith("[main]") for e in cpu)
