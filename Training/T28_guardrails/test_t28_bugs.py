"""One test per planted bug of buggy_train_loop.py: each guard must FAIL on the buggy pattern
and pass on the fix. Bug 2 (missing set_device) needs >1 GPU and is not tested here; bug 4
(loss normalisation) is covered by test_t28_equivalence.py::test_fsdp_ga_loss_parity."""
import contextlib
import datetime
import os
import time

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
import torch.nn as nn
import torch.nn.functional as F
from torch.distributed.algorithms.ddp_comm_hooks import default_hooks
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DistributedSampler

from buggy_train_loop import pad_to_longest
from fixed_train_loop import TinyLM, pad_to, toy_dataset, train
from harness import free_port, spawn

GPU = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")


# ---- bug 1: .item() / print of a CUDA tensor every micro-step = a host-device sync
@GPU
def test_bug1_item_is_a_sync():
    m = nn.Sequential(nn.Embedding(512, 256), nn.Linear(256, 512)).cuda()
    opt = torch.optim.AdamW(m.parameters(), lr=1e-3, fused=True)
    tok = torch.randint(0, 512, (8, 64), device="cuda")

    def step(log):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            loss = F.cross_entropy(m(tok).flatten(0, 1).float(), tok.flatten())
        loss.backward()
        torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
        opt.step()
        opt.zero_grad(set_to_none=True)
        if log:
            print(loss.item())

    step(False)                                    # warm-up (lazy init may sync)
    torch.cuda.synchronize()
    torch.cuda.set_sync_debug_mode("error")
    try:
        step(False)                                # the fixed step: no sync at all
        with pytest.raises(RuntimeError, match="synchronizing"):
            step(True)                             # the buggy step: .item() syncs
    finally:
        torch.cuda.set_sync_debug_mode(0)


# ---- bug 3: DistributedSampler without set_epoch -> identical order every epoch
def test_bug3_sampler_needs_set_epoch():
    data = list(range(64))
    s = DistributedSampler(data, num_replicas=2, rank=0, shuffle=True, seed=0)
    e0, e1_buggy = list(s), list(s)                # no set_epoch: same permutation again
    s.set_epoch(1)
    e1_fixed = list(s)
    assert e0 == e1_buggy and e0 != e1_fixed


# ---- bug 5: host timer without synchronisation measures kernel LAUNCHES, not work
@GPU
def test_bug5_timer_without_sync_underreports():
    x = torch.randn(4096, 4096, device="cuda", dtype=torch.bfloat16)
    x @ x
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(20):
        x @ x
    host = time.perf_counter() - t0                # buggy: GPU still busy
    torch.cuda.synchronize()
    real = time.perf_counter() - t0
    print(f"\n[timer] unsynced {host * 1e3:.2f} ms vs synced {real * 1e3:.2f} ms")
    assert host < 0.5 * real


# ---- bug 6: collectives issued in a different order on different ranks
def _swapped(rank, world, port):
    os.environ.update(MASTER_ADDR="127.0.0.1", MASTER_PORT=str(port))
    dist.init_process_group("gloo", rank=rank, world_size=world, timeout=datetime.timedelta(seconds=10))
    a, b = torch.full((4,), rank + 1.0), torch.full((4,), 10.0 * (rank + 1))
    detail = os.environ.get("TORCH_DISTRIBUTED_DEBUG") == "DETAIL"
    try:
        if detail:                                 # different shapes: DETAIL catches it at once
            loss, grad = torch.ones(1), torch.ones(1000)
            with pytest.raises(RuntimeError, match="Detected mismatch between collectives"):
                if rank == 0:
                    dist.all_reduce(loss)          # the rank-0-only logging collective
                dist.all_reduce(grad)
        else:                                      # same shapes: no error, silently MIXED values
            first, second = (a, b) if rank == 0 else (b, a)
            dist.all_reduce(first)
            dist.all_reduce(second)
            assert a[0].item() == (21.0 if rank == 0 else 12.0)   # a got the other rank's b
    finally:
        dist.destroy_process_group()


@pytest.mark.parametrize("debug", ["OFF", "DETAIL"])
def test_bug6_collective_order(debug, monkeypatch):
    monkeypatch.setenv("TORCH_DISTRIBUTED_DEBUG", debug)    # must be set before children import torch
    mp.spawn(_swapped, args=(2, free_port()), nprocs=2)


# ---- bug 8: fp32 by accident (no autocast / mixed-precision policy)
def linear_output_dtypes(model, x, ctx):
    """Guard: the dtype every nn.Linear actually computes in (output dtype under autocast)."""
    seen = set()
    hooks = [m.register_forward_hook(lambda _m, _i, out: seen.add(out.dtype))
             for m in model.modules() if isinstance(m, nn.Linear)]
    with ctx:
        model(x)
    for h in hooks:
        h.remove()
    return seen


def test_bug8_fp32_by_accident():
    m, x = TinyLM(), torch.randint(0, 64, (2, 16))
    assert linear_output_dtypes(m, x, contextlib.nullcontext()) == {torch.float32}        # buggy
    assert linear_output_dtypes(m, x, torch.autocast("cpu", dtype=torch.bfloat16)) == {torch.bfloat16}


# ---- bug 9: gradient accumulation that still all-reduces on every micro-step
def _count_allreduces(rank, world, use_no_sync):
    torch.manual_seed(0)
    ddp = DDP(TinyLM())
    calls = {"n": 0}

    def hook(state, bucket):
        calls["n"] += 1
        return default_hooks.allreduce_hook(None, bucket)

    ddp.register_comm_hook(None, hook)
    ga, tok = 4, torch.randint(0, 64, (2, 16))
    for k in range(ga):
        ctx = ddp.no_sync() if use_no_sync and k < ga - 1 else contextlib.nullcontext()
        with ctx:
            ddp(tok).float().square().mean().backward()
    per_step = calls["n"]
    calls["n"] = 0
    ddp(tok).float().square().mean().backward()                   # one plain backward = n buckets
    assert per_step == (calls["n"] if use_no_sync else ga * calls["n"]), (per_step, calls["n"])


@pytest.mark.parametrize("use_no_sync", [False, True], ids=["buggy", "fixed"])
def test_bug9_ga_all_reduce_count(use_no_sync):
    spawn(_count_allreduces, 2, use_no_sync)


# ---- bug 10: a new shape every step -> recompiles until the limit, then silent eager
def _compiles(collate, dynamic):
    torch._dynamo.reset()
    n = {"graphs": 0}

    def backend(gm, _inputs):
        n["graphs"] += 1
        return gm.forward

    m = torch.compile(TinyLM(), backend=backend, dynamic=dynamic)
    data = toy_dataset(n=96)
    for i in range(0, 96, 8):
        tok, _ = collate(data[i:i + 8])
        m(tok)
    return n["graphs"]


def test_bug10_recompiles():
    buggy = _compiles(pad_to_longest, dynamic=False)
    fixed = _compiles(pad_to(64), dynamic=False)
    assert fixed == 1 and buggy >= 5, (buggy, fixed)              # buggy stops at recompile_limit (8)


# ---- smoke test: the fixed loop trains on 2 CPU ranks with no recompiles after step 1
def _run_fixed(rank, world):
    os.environ["T28_FORCE_CPU"] = "1"
    torch.manual_seed(0)
    hist = train(TinyLM, toy_dataset(n=128), epochs=3, ga=2, log_every=2, seq_len=64,
                 batch_size=8, num_workers=0, compile_backend="eager", lr=3e-3)
    assert all(h == h for h in hist) and hist[-1] < hist[0], hist


def test_fixed_loop_trains():
    spawn(_run_fixed, 2)
