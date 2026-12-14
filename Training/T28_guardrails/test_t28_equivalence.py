"""Small-mesh equivalence tests: parallel toy vs one process, on CPU with gloo.

Each distributed check carries a NEGATIVE CONTROL that reproduces a real bug and asserts
the check catches it. A test that cannot fail proves nothing.
Run: python -m pytest Training/T28_guardrails -q
"""
import copy

import pytest
import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.fsdp import fully_shard
from torch.distributed.tensor.parallel import ColwiseParallel, RowwiseParallel, parallelize_module

from harness import IGNORE, MLP, TinyLM, full, fsdp_sum_grads, rel_err, spawn, within_naive_error

TP_PLAN = {"w1": ColwiseParallel(), "w2": RowwiseParallel()}


# ---------------------------------------------------------------- 1. TP layer vs 1 device
def _tp_equivalence(rank, world, dtype):
    torch.manual_seed(0)
    ref = MLP()                                         # fp32 reference on every rank
    tp = copy.deepcopy(ref).to(dtype)
    parallelize_module(tp, init_device_mesh("cpu", (world,), mesh_dim_names=("tp",)), TP_PLAN)
    torch.manual_seed(1)
    x = torch.randn(4, 8, 16)                           # TP ranks see the same input
    y_ref, y_tp = ref(x), tp(x.to(dtype))
    if dtype == torch.float32:                          # fp32: assert_close defaults (rtol 1.3e-6)
        torch.testing.assert_close(y_tp, y_ref)
        y_ref.square().mean().backward()
        y_tp.square().mean().backward()
        for (n, p_ref), (_, p_tp) in zip(ref.named_parameters(), tp.named_parameters()):
            torch.testing.assert_close(full(p_tp.grad), p_ref.grad, msg=lambda m: f"{n}: {m}")
    else:                                               # bf16: no bitwise match is possible,
        naive = copy.deepcopy(ref).to(dtype)(x.to(dtype))   # so compare with a 1-device bf16 run
        assert within_naive_error(y_tp, y_ref, naive), (
            (y_tp.double() - y_ref.double()).abs().max(), (naive.double() - y_ref.double()).abs().max())


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16], ids=["fp32", "bf16"])
def test_tp_matches_single_device(dtype):
    spawn(_tp_equivalence, 2, dtype)


# ---------------------------------------------------------------- 2. FSDP2 + GA loss parity
def _fsdp_ga_parity(rank, world, mode):
    ga = 2
    torch.manual_seed(0)
    ref = TinyLM()
    model = copy.deepcopy(ref)
    g = torch.Generator().manual_seed(42)
    tok, lab = torch.randint(0, 32, (4, 8), generator=g), torch.randint(0, 32, (4, 8), generator=g)
    for i, n_valid in enumerate([8, 1, 5, 2]):          # UNEVEN target counts, or the test is blind
        lab[i, n_valid:] = IGNORE
    F.cross_entropy(ref(tok).flatten(0, 1), lab.flatten(), ignore_index=IGNORE).backward()

    mesh = init_device_mesh("cpu", (world,), mesh_dim_names=("dp",))
    for m in (model.emb, model.mlp, model.head):
        fully_shard(m, mesh=mesh)
    fully_shard(model, mesh=mesh)
    mbs = [(tok[k * world + rank:k * world + rank + 1], lab[k * world + rank:k * world + rank + 1])
           for k in range(ga)]
    if mode == "per_microbatch_mean":                   # the Oct-2024 HF Trainer bug
        for t, l in mbs:
            (F.cross_entropy(model(t).flatten(0, 1), l.flatten(), ignore_index=IGNORE) / ga).backward()
    else:
        if mode == "global_token":
            fsdp_sum_grads(model)                       # every FSDP module SUMs
        else:                                           # "root_only": the non-recursive setter trap
            model.set_gradient_divide_factor(1.0)
            model.set_force_sum_reduction_for_comms(True)
        n_global = torch.tensor(float(sum(int((l != IGNORE).sum()) for _, l in mbs)))
        dist.all_reduce(n_global)                       # over DP ranks AND GA micro-batches
        for t, l in mbs:
            s = F.cross_entropy(model(t).flatten(0, 1), l.flatten(), ignore_index=IGNORE, reduction="sum")
            (s / n_global).backward()
    errs = {n: rel_err(p.grad, q.grad) for (n, p), q in zip(model.named_parameters(), ref.parameters())}
    if mode == "global_token":
        assert max(errs.values()) < 1e-5, errs          # measured ~1e-7
    elif mode == "per_microbatch_mean":
        assert max(errs.values()) > 1e-2, errs          # measured 1.13 (113 %)
    else:                                               # children still AVERAGE -> exactly 0.5x
        ratio = full(model.head.weight.grad).norm() / ref.head.weight.grad.norm()
        assert abs(ratio.item() - 1 / world) < 1e-5, ratio


@pytest.mark.parametrize("mode", ["global_token", "per_microbatch_mean", "root_only"])
def test_fsdp_ga_loss_parity(mode):
    spawn(_fsdp_ga_parity, 2, mode)


# ---------------------------------------------------------------- 3. grad norm on a 2-D mesh
def _grad_norm_2d(rank, world):
    torch.manual_seed(0)
    ref = TinyLM()
    model = copy.deepcopy(ref)
    g = torch.Generator().manual_seed(7)
    tok, lab = torch.randint(0, 32, (2, 8), generator=g), torch.randint(0, 32, (2, 8), generator=g)
    F.cross_entropy(ref(tok).flatten(0, 1), lab.flatten()).backward()
    ref_norm = torch.nn.utils.get_total_norm([p.grad for p in ref.parameters()])

    mesh = init_device_mesh("cpu", (2, 2), mesh_dim_names=("dp", "tp"))
    parallelize_module(model.mlp, mesh["tp"], TP_PLAN)
    for m in (model.emb, model.mlp, model.head):
        fully_shard(m, mesh=mesh["dp"])
    fully_shard(model, mesh=mesh["dp"])
    fsdp_sum_grads(model)
    dp = mesh.get_local_rank("dp")                      # TP ranks share the same data
    out = model(tok[dp:dp + 1])
    (F.cross_entropy(out.flatten(0, 1), lab[dp:dp + 1].flatten(), reduction="sum") / lab.numel()).backward()

    groups = {}                                         # TP params live on the 2-D mesh, others on dp
    for p in model.parameters():
        groups.setdefault(p.grad.device_mesh, []).append(p.grad)
    norms = [full(torch.nn.utils.get_total_norm(gs)) for gs in groups.values()]
    total = torch.stack(norms).square().sum().sqrt()    # combine per-mesh norms (TorchTitan's way)
    torch.testing.assert_close(total, ref_norm, rtol=1e-5, atol=1e-7)

    naive = sum(gr.to_local().square().sum() for gs in groups.values() for gr in gs)
    dist.all_reduce(naive)                              # WRONG: counts TP-replicated params twice
    assert naive.sqrt() > 1.05 * ref_norm, (naive.sqrt(), ref_norm)   # measured 0.482 vs 0.440 (1.09x)


def test_global_grad_norm_2d_mesh():
    spawn(_grad_norm_2d, 4)
