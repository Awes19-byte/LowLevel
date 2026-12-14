"""T23 hands-on: top-k routing with a capacity factor (token dropping) versus dropless routing.

Capacity (Switch / GShard / Megatron):   C = ceil(CF * T * k / E)
Every expert gets a fixed buffer of C rows. A copy's position inside its expert comes from a cumulative
sum over one-hot assignments, in GShard priority order: all first choices (token order), then all
second choices, ... Copies with position >= C are DROPPED: they skip the expert and the token keeps
only its residual (+ shared expert). Static shapes [E, C, d] are easy to compile and CUDA-graph,
but they drop tokens when an expert is popular and waste compute on padding when it is not.

Dropless: sort copies by expert (argsort + bincount) and run variable-size groups (grouped GEMM).

Run:  python Training/T23_moe/router_capacity.py      (prints drop rates at CF 1.0 / 1.25 / 2.0)
"""
import math

import torch
import torch.nn.functional as F

from moe_layer import experts_padded, permute, swiglu, unpermute


def capacity(T, k, E, cf):
    return math.ceil(cf * T * k / E)


def positions_in_expert(idx, n_experts):
    """Position of every (token, slot) copy inside its expert's buffer, in GShard priority order."""
    T, k = idx.shape
    flat = idx.t().reshape(-1)                             # slot-major: all 1st choices, then all 2nd, ...
    onehot = F.one_hot(flat, n_experts)                    # [k*T, E]
    pos = (onehot.cumsum(0) - 1).gather(1, flat[:, None]).squeeze(1)   # running count per expert
    return pos.view(k, T).t()                              # back to [T, k]


def moe_capacity_forward(x, idx, gates, w13, w2, cf):
    """Static-shape MoE: buffers of exactly C rows per expert. Returns (y, stats)."""
    T, d = x.shape
    E, k = w13.shape[0], idx.shape[1]
    C = capacity(T, k, E, cf)
    pos = positions_in_expert(idx, E)
    keep = pos < C                                         # the drop mask
    tok = torch.arange(T, device=x.device)[:, None].expand(T, k)
    buf = x.new_zeros(E, C, d)                             # [E, C, d]: same shape every step
    buf[idx[keep], pos[keep]] = x[tok[keep]]
    y_buf = torch.bmm(swiglu(torch.bmm(buf, w13)), w2)     # computes padding rows too
    y = x.new_zeros(T, k, d)
    y[keep] = y_buf[idx[keep], pos[keep]]
    out = (y * (gates * keep)[..., None].to(x.dtype)).sum(1)   # a dropped copy contributes 0
    kept = int(keep.sum())
    stats = dict(C=C, dropped=1.0 - kept / (T * k), padding=1.0 - kept / (E * C),
                 tokens_fully_dropped=int((~keep).all(1).sum()))
    return out, stats


def moe_dropless_forward(x, idx, gates, w13, w2):
    """Variable-size groups: every copy is computed, nothing is padded beyond the largest group."""
    T, k = idx.shape
    order, counts, offs = permute(idx, w13.shape[0])
    ys = experts_padded(x[order // k], counts, offs, w13, w2, gates.reshape(-1)[order])
    return unpermute(ys, order, T, k)


def skewed_routing(T, E, k, skew, seed=0):
    """Token-choice top-k on random logits plus a per-expert popularity offset (lognormal-style skew)."""
    g = torch.Generator().manual_seed(seed)
    popularity = skew * torch.randn(E, generator=g)
    logits = torch.randn(T, E, generator=g) + popularity
    idx = logits.topk(k, dim=-1).indices
    gates = torch.sigmoid(logits).gather(-1, idx)
    return idx, gates


if __name__ == "__main__":
    torch.manual_seed(0)
    T, d, f, E, k = 4096, 64, 32, 64, 4
    x = torch.randn(T, d)
    w13, w2 = torch.randn(E, d, 2 * f) * 0.05, torch.randn(E, f, d) * 0.05
    for skew in (0.0, 0.25, 0.5):
        idx, gates = skewed_routing(T, E, k, skew)
        load = torch.bincount(idx.flatten(), minlength=E).float()
        y_ref = moe_dropless_forward(x, idx, gates, w13, w2)
        line = [f"skew {skew:.2f} (MaxVio {load.max() / load.mean() - 1:.2f}):"]
        for cf in (1.0, 1.25, 2.0):
            y, s = moe_capacity_forward(x, idx, gates, w13, w2, cf)
            line.append(f"CF {cf:<4} C={s['C']:<4} dropped {s['dropped']:6.1%} padding {s['padding']:6.1%}")
        print("  ".join(line))
