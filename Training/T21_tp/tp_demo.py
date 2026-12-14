"""Check the hand-written TP layers against plain nn.Linear on 2 or 4 CPU processes (gloo).

    python tp_demo.py            # prints max errors and collective counts for world sizes 2 and 4
"""
import os
import sys

import torch
import torch.distributed as dist
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import tp_layers as tpl                     # noqa: E402
from dist_utils import launch               # noqa: E402

T, H, FFN = 8, 16, 32                       # tokens, hidden, MLP width (all divisible by 4)


def _err(a, b):
    return float((a.detach() - b.detach()).abs().max())


def _counts_since(before):
    return {k: tpl.CALLS[k] - before[k] for k in tpl.CALLS}


def check(rank, world):
    g = dist.group.WORLD
    torch.manual_seed(0)                                     # same full weights and data on every rank
    lin_c, lin_r = torch.nn.Linear(H, FFN), torch.nn.Linear(FFN, H)
    w1, w3, w2 = (torch.nn.Linear(H, FFN, bias=False), torch.nn.Linear(H, FFN, bias=False),
                  torch.nn.Linear(FFN, H, bias=False))
    x_full, y_full, probe = torch.randn(T, H), torch.randn(T, FFN), torch.randn(T, H)
    res = {}

    # 1) column-parallel alone (output gathered so it can be compared)
    col = tpl.ColumnParallelLinear(lin_c, g, gather_output=True)
    x = x_full.clone().requires_grad_()
    out = col(x)
    out.backward(torch.ones_like(out))
    xr = x_full.clone().requires_grad_()
    ref = lin_c(xr)
    ref.backward(torch.ones_like(ref))
    res["col_out"] = _err(out, ref)
    res["col_dx"] = _err(x.grad, xr.grad)                     # f summed the partial dX of every rank
    res["col_dw"] = _err(col.weight.grad, tpl.col_shard(lin_c.weight.grad, g, 0))
    lin_c.zero_grad()

    # 2) row-parallel alone: each rank holds a column slice of the input
    row = tpl.RowParallelLinear(lin_r, g)
    ys = tpl.col_shard(y_full, g, 1).requires_grad_()
    out = row(ys)
    (out * probe).sum().backward()
    yr = y_full.clone().requires_grad_()
    (lin_r(yr) * probe).sum().backward()
    res["row_out"] = _err(out, lin_r(y_full))
    res["row_dy"] = _err(ys.grad, tpl.col_shard(yr.grad, g, 1))
    res["row_dw"] = _err(row.weight.grad, tpl.col_shard(lin_r.weight.grad, g, 1))
    res["row_db"] = _err(row.bias.grad, lin_r.bias.grad)

    # 3) and 4) SwiGLU MLP: plain TP, then TP + sequence parallelism
    def ref_mlp(z):
        return w2(F.silu(w1(z)) * w3(z))

    xr = x_full.clone().requires_grad_()
    (ref_mlp(xr) * probe).sum().backward()
    ref_out = ref_mlp(x_full).detach()
    for sp in (False, True):
        tag = "sp" if sp else "tp"
        mlp = tpl.ParallelSwiGLU(w1, w3, w2, g, sequence_parallel=sp)
        n = T // world
        x = (x_full[rank * n:(rank + 1) * n] if sp else x_full).clone().requires_grad_()
        pr = probe[rank * n:(rank + 1) * n] if sp else probe
        c0 = dict(tpl.CALLS)
        out = mlp(x)
        res[tag + "_fwd_calls"] = _counts_since(c0)
        c1 = dict(tpl.CALLS)
        (out * pr).sum().backward()
        res[tag + "_bwd_calls"] = _counts_since(c1)
        want_out = ref_out[rank * n:(rank + 1) * n] if sp else ref_out
        want_dx = xr.grad[rank * n:(rank + 1) * n] if sp else xr.grad
        res[tag + "_out"] = _err(out, want_out)
        res[tag + "_dx"] = _err(x.grad, want_dx)
        res[tag + "_dw1"] = _err(mlp.w1.grad, tpl.col_shard(w1.weight.grad, g, 0))
        res[tag + "_dw2"] = _err(mlp.w2.grad, tpl.col_shard(w2.weight.grad, g, 1))

    # 5) the SP trap: a replicated parameter applied to a token shard only gets a PARTIAL gradient
    lin_r.zero_grad()
    row_sp = tpl.RowParallelLinear(lin_r, g, sequence_parallel=True)
    n = T // world
    out = row_sp(tpl.col_shard(y_full, g, 1))
    (out * probe[rank * n:(rank + 1) * n]).sum().backward()
    (lin_r(y_full) * probe).sum().backward()
    res["sp_bias_partial"] = _err(row_sp.bias.grad, lin_r.bias.grad)       # large: only my tokens' share
    tpl.allreduce_replicated_grads([row_sp.bias], g)
    res["sp_bias_synced"] = _err(row_sp.bias.grad, lin_r.bias.grad)        # ~0 after the TP all-reduce
    return res


def run(world):
    return launch(check, world)


if __name__ == "__main__":
    for world in (2, 4):
        r = run(world)[0]
        errs = {k: f"{v:.1e}" for k, v in r.items() if not k.endswith("calls")}
        print(f"world={world} max|err|: {errs}")
        print(f"  TP MLP collectives  fwd {r['tp_fwd_calls']}  bwd {r['tp_bwd_calls']}")
        print(f"  SP MLP collectives  fwd {r['sp_fwd_calls']}  bwd {r['sp_bwd_calls']}")
