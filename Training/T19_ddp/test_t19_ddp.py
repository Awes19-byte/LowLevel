"""Lesson 19 tests: MiniDDP vs single-process reference vs torch DDP (gloo, CPU, 2-4 processes)."""
import copy
import os
import sys

import pytest
import torch
import torch.distributed as dist
import torch.nn as nn
from torch.nn.parallel import DistributedDataParallel as DDP

sys.path.insert(0, os.path.dirname(__file__))
from ddp_harness import run                       # noqa: E402
from mini_ddp import MiB, MiniDDP, assign_buckets  # noqa: E402
from noise_scale import GNSState, gns_comm_hook, grad_sq_norm, noise_scale_terms, synthetic_check  # noqa: E402

KB = 1024 / MiB                                # bucket caps below are given in MiB


def mlp(seed=0, width=64):
    torch.manual_seed(seed)
    return nn.Sequential(nn.Linear(32, width), nn.Tanh(), nn.Linear(width, width), nn.Tanh(),
                         nn.Linear(width, width), nn.Tanh(), nn.Linear(width, 8))


def data(seed=1, n=16):
    g = torch.Generator().manual_seed(seed)
    return torch.randn(n, 32, generator=g), torch.randn(n, 8, generator=g)


def shard(t, rank, world):
    k = t.shape[0] // world
    return t[rank * k:(rank + 1) * k]


def close(a, b, tol=1e-6):
    return all(torch.allclose(x.grad, y.grad, atol=tol, rtol=tol) for x, y in zip(a, b))


# ---------------------------------------------------------------- 1. gradients match
def _w_match(rank, world):
    X, Y = data()
    for as_view in (False, True):
        base = mlp()
        ref, theirs = copy.deepcopy(base), DDP(copy.deepcopy(base), bucket_cap_mb=16 * KB)
        mine = MiniDDP(copy.deepcopy(base), bucket_cap_mb=16 * KB, first_bucket_mb=4 * KB,
                       gradient_as_bucket_view=as_view)
        assert len(mine.buckets) >= 3, mine.bucket_summary()
        opts = [torch.optim.SGD(m.parameters(), lr=0.1) for m in (ref, theirs, mine)]
        x, y = shard(X, rank, world), shard(Y, rank, world)
        for _ in range(3):                                   # params must stay in lock-step
            for o in opts:
                o.zero_grad(set_to_none=True)
            nn.functional.mse_loss(ref(X), Y).backward()     # one process, the whole batch
            nn.functional.mse_loss(theirs(x), y).backward()
            nn.functional.mse_loss(mine(x), y).backward()
            assert close(list(ref.parameters()), mine.params), "MiniDDP != full-batch gradient"
            assert close(list(theirs.parameters()), mine.params), "MiniDDP != torch DDP"
            if as_view:                                      # .grad lives inside the bucket
                for i, p in enumerate(mine.params):
                    assert p.grad.untyped_storage().data_ptr() == \
                        mine.where[i].buf.untyped_storage().data_ptr()
            for o in opts:
                o.step()


def test_minddp_matches_reference_and_torch_ddp():
    run(_w_match, 2)


def test_minddp_matches_at_world_4():
    run(_w_match, 4)


# ---------------------------------------------------------------- 2. what torch DDP actually does
def _w_torch_buckets(rank, world):
    torch.manual_seed(0)
    layers = lambda: nn.Sequential(*[nn.Linear(256, 256) for _ in range(12)])  # 263,168 B per layer
    for kw, expect in [({}, None), ({"find_unused_parameters": True}, "fwd-order")]:
        m = layers()
        ddp = DDP(m, **kw)
        seen = []

        def hook(state, bucket):
            seen.append((bucket.index(), bucket.buffer().numel() * 4))
            fut = dist.all_reduce(bucket.buffer(), async_op=True).get_future()
            return fut.then(lambda f: f.value()[0].div_(world))   # hooks must divide themselves
        ddp.register_comm_hook(None, hook)
        sizes = []
        for _ in range(2):
            seen.clear()
            ddp(torch.randn(4, 256)).sum().backward()
            sizes.append([s for _, s in seen])
        params = list(m.parameters())
        mine = [sum(params[i].numel() * 4 for i in b) for b in assign_buckets(params, 25 * MiB, 1 * MiB)]
        if expect is None:
            assert sizes[0] == [3158016], sizes[0]          # iteration 0: ONE bucket, no overlap
            assert sizes[1] == mine == [1052672, 2105344]   # rebuilt: 1 MiB first bucket, reverse order
        else:                                               # never rebuilt; forward-order packing,
            assert sizes[0] == sizes[1] == [2106368, 1051648]   # reversed: the small bucket is LAST


def test_torch_ddp_bucket_layout_and_rebuild():
    run(_w_torch_buckets, 2)


# ---------------------------------------------------------------- 3. overlap with backward
def _w_overlap(rank, world):
    torch.manual_seed(0)
    m = nn.Sequential(*[nn.Linear(512, 512) for _ in range(8)])   # ~1 MiB of weights per layer
    ddp = MiniDDP(m, bucket_cap_mb=1, first_bucket_mb=0)
    for _ in range(2):
        ddp.log.clear()
        ddp(torch.randn(256, 512)).square().mean().backward()
    ev = [e for _, e, _ in ddp.log]
    launches = [d for _, e, d in ddp.log if e == "launch"]
    assert launches == list(range(len(ddp.buckets))), launches   # bucket-index order
    last_ready = max(i for i, e in enumerate(ev) if e == "ready")
    first_launch = ev.index("launch")
    assert first_launch < last_ready, "no overlap: first all-reduce started after backward ended"
    assert ev.index("backward_end") < ev.index("synced")


def test_buckets_launch_during_backward_in_order():
    run(_w_overlap, 2)


# ---------------------------------------------------------------- 4. accumulation, no_sync, loss normalisation
def _w_accum(rank, world):
    GA, T, D = 2, 6, 32
    g = torch.Generator().manual_seed(3)
    X = torch.randn(world, GA, T, D, generator=g)             # [rank, micro-step, token, feature]
    Y = torch.randn(world, GA, T, 8, generator=g)
    lens = torch.tensor([[6, 1], [2, 5], [3, 3], [4, 6]])[:world]   # real tokens per micro-batch
    mask = (torch.arange(T)[None, None, :] < lens[..., None]).float()
    n_tok = int(lens.sum())                                    # the all-reduced global token count

    def loss_sum(model, r, m):
        err = (model(X[r, m]) - Y[r, m]).square().sum(-1)
        return (err * mask[r, m]).sum()

    base = mlp(seed=5)
    ref = copy.deepcopy(base)
    sum(loss_sum(ref, r, m) for r in range(world) for m in range(GA)).div(n_tok).backward()

    for as_view in (False, True):
        mine = MiniDDP(copy.deepcopy(base), bucket_cap_mb=16 * KB, gradient_as_bucket_view=as_view)
        mine.log.clear()
        for m in range(GA):
            ctx = mine.no_sync() if m < GA - 1 else torch.enable_grad()
            with ctx:                                          # forward AND backward inside
                (loss_sum(mine, rank, m) * world / n_tok).backward()
        assert sum(e == "launch" for _, e, _ in mine.log) == len(mine.buckets)   # one sync per step
        assert close(list(ref.parameters()), mine.params, 1e-5), "GA + no_sync != big batch"

    # the trap: forward OUTSIDE no_sync -> the gradients are still synchronised (both DDPs)
    mine = MiniDDP(mlp(seed=5), bucket_cap_mb=16 * KB)
    mine.log.clear()
    out = mine(X[rank, 0])
    with mine.no_sync():
        out.sum().backward()
    assert sum(e == "launch" for _, e, _ in mine.log) == len(mine.buckets)

    theirs, calls = DDP(mlp(seed=5)), []

    def counting(state, bucket):
        calls.append(bucket.index())
        return dist.all_reduce(bucket.buffer(), async_op=True).get_future().then(lambda f: f.value()[0])
    theirs.register_comm_hook(None, counting)
    out = theirs(X[rank, 0])
    with theirs.no_sync():
        out.sum().backward()
    assert len(calls) >= 1, "torch DDP also syncs when only backward is inside no_sync"
    calls.clear()
    with theirs.no_sync():
        theirs(X[rank, 0]).sum().backward()
    assert calls == []


def test_grad_accumulation_no_sync_and_global_token_normalisation():
    run(_w_accum, 2)


def test_mean_of_means_is_wrong():
    lens = torch.tensor([10.0, 1000.0])                       # two micro-batches, uneven tokens
    sums = torch.tensor([30.0, 2000.0])                       # summed token losses
    assert abs((sums / lens).mean() - sums.sum() / lens.sum()) > 0.4   # 2.5 vs 2.01


# ---------------------------------------------------------------- 5. unused parameters, static graph, bf16 hook
class TwoHeads(nn.Module):
    def __init__(self):
        super().__init__()
        torch.manual_seed(7)
        self.never = nn.Linear(32, 8)          # defined first -> last bucket in reverse order
        self.trunk = nn.Linear(32, 32)
        self.a = nn.Linear(32, 8)
        self.b = nn.Linear(32, 8)              # used only on odd ranks

    def forward(self, x, use_b):
        h = torch.tanh(self.trunk(x))
        return self.a(h) + (self.b(h) if use_b else 0)


def _w_unused(rank, world):
    X, _ = data(n=4 * world)
    xs = [shard(X, r, world) for r in range(world)]
    ref = TwoHeads()
    sum(ref(xs[r], r % 2 == 1).square().mean() for r in range(world)).div(world).backward()

    # 1) without find_unused_parameters the reduction can never finish
    m = MiniDDP(TwoHeads(), bucket_cap_mb=2 * KB, first_bucket_mb=0)
    with pytest.raises(RuntimeError, match="never became ready"):
        m(xs[rank], True).square().mean().backward()

    # 2) with it: traversal marks unused params ready; result == reference == torch DDP
    for static in (False, True):
        mine = MiniDDP(TwoHeads(), bucket_cap_mb=2 * KB, first_bucket_mb=0,
                       find_unused_parameters=True, static_graph=static)
        theirs = DDP(TwoHeads(), find_unused_parameters=True)
        for it in range(2):
            for mod in (mine, theirs):
                mod.zero_grad(set_to_none=True)
                mod(xs[rank], rank % 2 == 1).square().mean().backward()
            assert close([p for p in ref.parameters() if p.grad is not None],
                         [p for p in mine.params if p.grad is not None])
            assert mine.module.never.weight.grad is None              # unused everywhere
            assert torch.allclose(mine.module.b.weight.grad, theirs.module.b.weight.grad, atol=1e-6)
        assert mine.traversals == (1 if static else 2)

    # 3) bf16 compression on the wire: close, not exact
    base = mlp()
    full, comp = MiniDDP(copy.deepcopy(base)), MiniDDP(copy.deepcopy(base), compress="bf16")
    X2, Y2 = data()
    x, y = shard(X2, rank, world), shard(Y2, rank, world)
    for mod in (full, comp):
        nn.functional.mse_loss(mod(x), y).backward()
    for p, q in zip(full.params, comp.params):
        assert torch.allclose(p.grad, q.grad, rtol=2e-2, atol=1e-3)


def test_unused_parameters_static_graph_and_compression():
    run(_w_unused, 4)


# ---------------------------------------------------------------- 6. gradient noise scale from DP
def test_noise_scale_estimator_recovers_truth():
    est, truth = synthetic_check()
    assert abs(est / truth - 1) < 0.15, (est, truth)


def _w_gns_hook(rank, world):
    X, Y = data()
    base = mlp()
    ddp = DDP(copy.deepcopy(base), bucket_cap_mb=16 * KB)
    state = GNSState()
    ddp.register_comm_hook(state, gns_comm_hook)
    x, y = shard(X, rank, world), shard(Y, rank, world)
    for _ in range(2):                                     # iteration 0 = one bucket, 1 = rebuilt
        ddp.zero_grad(set_to_none=True)
        nn.functional.mse_loss(ddp(x), y).backward()
        local = copy.deepcopy(base)                        # this rank's gradient, no averaging
        nn.functional.mse_loss(local(x), y).backward()
        small = state.pop()
        assert abs(float(small) - grad_sq_norm(local.parameters())) < 1e-9 * max(1.0, float(small))
        full = copy.deepcopy(base)                         # the averaged gradient = full batch
        nn.functional.mse_loss(full(X), Y).backward()
        big = grad_sq_norm(ddp.parameters())
        assert abs(big - grad_sq_norm(full.parameters())) < 1e-6 * big
        dist.all_reduce(small)                             # mean of |g_small|^2 over ranks
        g2, tr = noise_scale_terms(float(small) / world, big, x.shape[0], X.shape[0])
        assert g2 > 0 and tr > 0


def test_noise_scale_terms_from_a_ddp_comm_hook():
    run(_w_gns_hook, 2)
