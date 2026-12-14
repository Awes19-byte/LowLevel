"""Lesson 26 tests: recompute is numerically exact, policies recompute what they claim (checked through executed
FLOPs), memory moves in the predicted direction, and the snapshot/allocator forensics behave as taught.
GPU memory numbers are asserted as ratios and exact byte counts of our own tensors (per-process, so a shared GPU
does not disturb them); step times are never asserted."""
import os
import sys

import pytest
import torch
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint, set_checkpoint_early_stop
from torch.utils.flop_counter import FlopCounterMode

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import memory_snapshot as ms  # noqa: E402
from sac_model import Cfg, build, executed_flops, grads, loss_fn, measure  # noqa: E402

torch.set_num_threads(2)
SMALL = Cfg(d=64, n_q=4, n_kv=2, d_head=16, n_exp=4, top_k=2, d_exp=32, layers=2, batch=1, seq=64)
CPU_POLICIES = ["full", "full_every2", "sac_gemm", "sac_moe", "offload_experts"]
gpu = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA GPU")


def _cpu_model_and_input(c=SMALL):
    model = build(c, "cpu", dtype=torch.float32)
    torch.manual_seed(1)
    return model, torch.randn(c.tokens, c.d)


@pytest.mark.parametrize("policy", CPU_POLICIES)
def test_recompute_gives_bitwise_identical_gradients(policy):
    model, x = _cpu_model_and_input()
    ref = grads(model, x, "none")
    got = grads(model, x, policy)
    assert all(torch.equal(a, b) for a, b in zip(ref, got)), "recompute replays the same kernels on the same inputs"


def test_dropout_needs_rng_replay():
    torch.manual_seed(0)
    w = torch.randn(32, 32, requires_grad=True)
    x = torch.randn(16, 32)
    f = lambda t: F.dropout(t @ w, p=0.5, training=True) @ w

    def grad_of(ckpt, **kw):
        w.grad = None
        torch.manual_seed(123)
        y = checkpoint(f, x, use_reentrant=False, **kw) if ckpt else f(x)
        y.sum().backward()
        return w.grad.clone()

    ref = grad_of(False)
    assert torch.equal(ref, grad_of(True, preserve_rng_state=True)), "default: RNG state is stashed and replayed"
    assert not torch.equal(ref, grad_of(True, preserve_rng_state=False)), "without it the mask differs"


def _expert_fwd_flops(c):
    rows = c.tokens * c.top_k                                 # dispatched rows: k copies of every token
    return c.layers * (2 * rows * c.d * 2 * c.d_exp + 2 * rows * c.d_exp * c.d)


def test_policies_recompute_exactly_what_they_claim():
    model, x = _cpu_model_and_input()
    f = {p: executed_flops(model, x, p) for p in ["none", "sac_gemm", "sac_moe", "offload_experts"]}
    assert f["sac_gemm"] == f["none"], "saving every GEMM output means no GEMM FLOPs are re-executed"
    assert f["sac_moe"] - f["none"] == _expert_fwd_flops(SMALL), "Kolibri-style: one extra forward of the experts"
    # PyTorch 2.13 eager: CPU_OFFLOAD is handled like recompute (the offload is implemented in the compiled path; not tested here)
    assert f["offload_experts"] == f["sac_moe"]


def test_full_recompute_is_one_extra_forward_without_early_stop():
    model, x = _cpu_model_and_input()
    with FlopCounterMode(display=False) as fc, torch.no_grad():
        model(x)
    fwd = fc.get_total_flops()
    none = executed_flops(model, x, "none")
    with set_checkpoint_early_stop(False):
        full_late = executed_flops(model, x, "full")
    full_early = executed_flops(model, x, "full")             # default: early stop on
    assert full_late - none == fwd
    assert none < full_early <= full_late


@gpu
def test_peak_memory_ordering_on_gpu():
    c = Cfg()
    r = {p: measure(p, c, iters=2, warmup=1)
         for p in ["none", "full", "sac_gemm", "sac_moe", "save_on_cpu", "offload_async"]}
    held = {p: v["held_MB"] * 2**20 for p, v in r.items()}
    # full AC keeps only block inputs: (L-1) bf16 [T, d] tensors (block 0's input is the caller's x)
    # plus the fp32 copy of the output that the loss saves
    expect_full = (c.layers - 1) * c.tokens * c.d * 2 + c.tokens * c.d * 4
    assert abs(held["full"] - expect_full) <= 2**20
    assert held["full"] < held["sac_moe"] < held["sac_gemm"] < held["none"]
    assert held["sac_moe"] / held["none"] < 0.3, "MoE internals dominate: recomputing them removes most bytes"
    assert held["save_on_cpu"] / held["none"] < 0.1, "offload-everything leaves almost nothing on the GPU"
    assert held["offload_async"] / held["none"] < 0.1
    assert r["full"]["peak_MB"] < r["sac_moe"]["peak_MB"] < r["none"]["peak_MB"]
    # held is not the peak: the recompute working set of one block comes on top during backward
    assert r["full"]["peak_MB"] > 2 * r["full"]["held_MB"]


@gpu
def test_async_offload_gradients_match_within_gpu_noise():
    """On the GPU the reference itself is not bitwise reproducible: the backward of the dispatch (index_select)
    is an atomic index_add in bf16. So compare offload-vs-reference against reference-vs-reference."""
    c = Cfg(batch=1, seq=512)
    model = build(c, "cuda")
    x = torch.randn(c.tokens, c.d, device="cuda", dtype=torch.bfloat16)
    ref1, ref2, off = grads(model, x, "none"), grads(model, x, "none"), grads(model, x, "offload_async")
    rel = lambda a, b: max(((p - q).abs().max() / q.abs().max()).item() for p, q in zip(a, b))
    assert rel(off, ref1) <= max(2 * rel(ref2, ref1), 1e-2)


@gpu
def test_snapshot_replay_matches_allocator(tmp_path):
    c = Cfg(batch=1, seq=512)
    path = str(tmp_path / "snap.pickle")
    base = ms.capture(path, c=c)
    peak_alloc = torch.cuda.max_memory_allocated()
    r = ms.replay(path, base)
    assert abs(r["peak"] - peak_alloc) / peak_alloc < 0.03
    assert any("line" in k for k, _ in r["top"]), "allocations are attributed to source lines"
    assert r["reserved_at_dump"] >= r["allocated_at_dump"]


@gpu
def test_fragmentation_and_expandable_segments():
    alloc, reserved = ms.fragmentation_demo(expandable=False)
    assert (alloc, reserved) == (128, 256), "8 stale 16 MiB segments cannot merge into 32 MiB blocks"
    alloc_x, reserved_x = ms.fragmentation_demo(expandable=True)
    assert alloc_x == 128 and reserved_x < reserved


@gpu
def test_leaks_from_logging():
    c = Cfg(batch=1, seq=512)
    clean, det, graph = (ms.leak_demo(m, steps=3, c=c) for m in ("clean", "detach", "graph"))
    assert clean[2] - clean[0] <= 2 * 512, "one logged scalar per step: a 512-byte block each"
    assert det[2] - det[1] == c.tokens * c.d * 2, ".detach() shares storage: the whole output stays alive"
    assert graph[2] - graph[1] > 50 * (det[2] - det[1]), "a logged graph keeps every saved activation"


@gpu
def test_capped_oom_message_names_the_gap():
    msg = ms.capped_oom(0.02)
    assert "reserved by PyTorch but unallocated" in msg and "allowed" in msg
