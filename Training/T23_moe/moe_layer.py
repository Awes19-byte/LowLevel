"""T23 hands-on: a SwiGLU Mixture-of-Experts layer, written the way GPU MoE stacks write it.

Each piece maps to one step of the forward pass in Lesson 23:
  router    : router GEMM -> sigmoid scores -> + balancing bias (selection ONLY) -> top-k
              -> gates taken from the UNBIASED scores (Kolibri: not renormalised)
  permute   : argsort by expert + scatter_add_ counts/cumsum offsets, all on the device (no .tolist(), no bincount)
  experts   : naive per-expert loop (reference) and a grouped path
              (F.grouped_mm on CUDA bf16, a padded bmm elsewhere)
  combine   : un-permute + weighted sum over the k copies, in a fixed order (no atomics)
  shared    : one always-on expert, added to the routed output

Run:  python Training/T23_moe/moe_layer.py      (prints a small timing/consistency demo)
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


def topk_low_index_wins(scores, k):
    """Top-k whose tie-break is fixed: on equal scores the LOWER expert index wins.
    torch.topk does not promise this ("indices of tied elements are not guaranteed to be stable")."""
    return torch.sort(scores, dim=-1, descending=True, stable=True).indices[..., :k]


def topk_packed_bf16(scores, k):
    """Tie-free top-k in ONE topk call: pack (order-preserving bf16 key, 65535 - expert) into an int64.
    Equal bf16 scores then differ in the low bits, so the lower expert index wins, on any device."""
    b = scores.to(torch.bfloat16).contiguous().view(torch.int16).to(torch.int64) & 0xFFFF
    key = torch.where((b & 0x8000) != 0, (~b) & 0xFFFF, b | 0x8000)          # sorts like the floats
    e = torch.arange(scores.shape[-1], device=scores.device, dtype=torch.int64)
    return ((key << 16) | (0xFFFF - e)).topk(k, dim=-1).indices


class SigmoidTopKRouter(nn.Module):
    """Token-choice top-k router with sigmoid scores and a selection-only balancing bias."""

    def __init__(self, d, n_experts, k, deterministic_ties=True):
        super().__init__()
        self.gate = nn.Linear(d, n_experts, bias=False)
        self.register_buffer("expert_bias", torch.zeros(n_experts))  # set by the balancer, never by SGD
        self.k, self.det = k, deterministic_ties

    def forward(self, x):                                  # x: [T, d]
        logits = F.linear(x, self.gate.weight.to(x.dtype)).float()   # router GEMM (x dtype), scores in fp32
        choice = logits + self.expert_bias                 # bias steers WHICH experts (Kolibri: on logits)
        idx = topk_low_index_wins(choice, self.k) if self.det else choice.topk(self.k, dim=-1).indices
        scores = torch.sigmoid(logits)                     # independent per expert: no softmax competition
        gates = scores.gather(-1, idx)                     # weights from UNBIASED scores, not renormalised
        return idx, gates, scores                          # [T,k] int64, [T,k] fp32, [T,E] fp32


def permute(idx, n_experts):
    """Group the T*k (token, expert) copies by expert. Everything stays on the device."""
    flat = idx.reshape(-1)                                 # [T*k]: expert id of copy t*k + j
    order = torch.argsort(flat, stable=True)               # copies sorted by expert id
    # tokens per expert as a device tensor; torch.bincount would force a host sync on CUDA
    counts = torch.zeros(n_experts, dtype=torch.long, device=flat.device).scatter_add_(0, flat, torch.ones_like(flat))
    offs = torch.cumsum(counts, 0).to(torch.int32)         # end row of each expert's segment
    return order, counts, offs


def swiglu(h):
    g, u = h.chunk(2, dim=-1)                              # fused gate|up GEMM output
    return F.silu(g) * u


def experts_loop(xs, counts, w13, w2, probs=None):
    """Reference: one small GEMM pair per expert. counts.tolist() is a host sync (fine here, not in production)."""
    out, start = [], 0
    for e, c in enumerate(counts.tolist()):
        a = swiglu(xs[start:start + c] @ w13[e])
        if probs is not None:
            a = a * probs[start:start + c, None].to(a.dtype)
        out.append(a @ w2[e])
        start += c
    return torch.cat(out)


def experts_padded(xs, counts, offs, w13, w2, probs=None):
    """Vectorised fallback (CPU/fp32): scatter each expert's rows into an [E, M_max, d] buffer, one bmm.
    M_max = counts.max() needs the host: this is exactly the static-shape (capacity) trade-off."""
    E = w13.shape[0]
    expert_of_row = torch.repeat_interleave(torch.arange(E, device=xs.device), counts)
    pos = torch.arange(xs.shape[0], device=xs.device) - (offs - counts)[expert_of_row]
    buf = xs.new_zeros(E, int(counts.max()), xs.shape[1])
    buf[expert_of_row, pos] = xs
    a = swiglu(torch.bmm(buf, w13))
    if probs is not None:
        pb = probs.new_zeros(E, buf.shape[1])
        pb[expert_of_row, pos] = probs
        a = a * pb[..., None].to(a.dtype)
    return torch.bmm(a, w2)[expert_of_row, pos]


def experts_grouped(xs, counts, offs, w13, w2, probs=None):
    """Grouped path: F.grouped_mm (CUDA, bf16, SM>=80) reads offs on the device -> no host sync."""
    if xs.is_cuda and xs.dtype == torch.bfloat16 and hasattr(F, "grouped_mm"):
        a = swiglu(F.grouped_mm(xs, w13, offs=offs))       # [T*k, 2f] -> [T*k, f]
        if probs is not None:
            a = a * probs[:, None].to(a.dtype)             # prob folded in BEFORE the down-projection
        return F.grouped_mm(a, w2, offs=offs)              # [T*k, d]
    return experts_padded(xs, counts, offs, w13, w2, probs)


def unpermute(y_sorted, order, T, k, gates=None):
    """Back to token order, then a fixed-order sum over the k copies (deterministic: no index_add atomics)."""
    y = torch.empty_like(y_sorted)
    y[order] = y_sorted                                    # row t*k + j again
    y = y.view(T, k, -1)
    if gates is not None:                                  # only if the prob was NOT folded in already
        y = y * gates[..., None].to(y.dtype)
    return y.sum(1)


class SwiGLU(nn.Module):
    def __init__(self, d, f, std=0.02):
        super().__init__()
        self.w13 = nn.Parameter(torch.randn(d, 2 * f) * std)
        self.w2 = nn.Parameter(torch.randn(f, d) * std)

    def forward(self, x):
        return swiglu(x @ self.w13.to(x.dtype)) @ self.w2.to(x.dtype)


class MoELayer(nn.Module):
    """y = shared(x) + sum_{e in TopK(z + b)} sigmoid(z_e) * SwiGLU_e(x)   (residual added by the caller)."""

    def __init__(self, d, f, n_experts, k, n_shared=1, std=0.02, fold_probs=True, deterministic_ties=True):
        super().__init__()
        self.E, self.k, self.fold = n_experts, k, fold_probs
        self.router = SigmoidTopKRouter(d, n_experts, k, deterministic_ties)
        self.w13 = nn.Parameter(torch.randn(n_experts, d, 2 * f) * std)   # (groups, K, N) for grouped_mm
        self.w2 = nn.Parameter(torch.randn(n_experts, f, d) * std)
        self.shared = SwiGLU(d, f, std) if n_shared else None

    def forward(self, x, impl="grouped"):
        T = x.shape[0]
        idx, gates, _ = self.router(x)                     # 1-4: router GEMM, sigmoid, +bias, top-k
        order, counts, offs = permute(idx, self.E)         # 5: sort copies by expert, offsets on device
        xs = x[order // self.k]                            # (EP would all-to-all xs here: dispatch)
        probs = gates.reshape(-1)[order] if self.fold else None
        w13, w2 = self.w13.to(x.dtype), self.w2.to(x.dtype)
        if impl == "loop":
            ys = experts_loop(xs, counts, w13, w2, probs)
        elif impl == "padded":
            ys = experts_padded(xs, counts, offs, w13, w2, probs)
        else:
            ys = experts_grouped(xs, counts, offs, w13, w2, probs)
        # (EP would all-to-all ys back here: combine)
        y = unpermute(ys, order, T, self.k, None if self.fold else gates)
        if self.shared is not None:
            y = y + self.shared(x)                         # in production: overlapped with the dispatch
        return y, counts


def dense_reference(layer, x):
    """Token-by-token evaluation of the formula, for tests. Uses the layer's own routing decision."""
    idx, gates, _ = layer.router(x)
    out = torch.zeros_like(x)
    for t in range(x.shape[0]):
        for j in range(layer.k):
            e = int(idx[t, j])
            h = swiglu(x[t] @ layer.w13[e].to(x.dtype))
            out[t] += gates[t, j].to(x.dtype) * (h @ layer.w2[e].to(x.dtype))
    if layer.shared is not None:
        out = out + layer.shared(x)
    return out


def maxvio(counts):
    """MaxVio = max load / mean load - 1 (DeepSeek's balance metric)."""
    c = counts.float()
    return float(c.max() / c.mean() - 1)


@torch.no_grad()
def bias_sign_update(bias, counts, u=1e-3):
    """Auxiliary-loss-free balancing (DeepSeek-V3): overloaded experts get a lower selection bias."""
    c = counts.float()
    bias += u * torch.sign(c.mean() - c)
    return bias


if __name__ == "__main__":
    torch.manual_seed(0)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    dt = torch.bfloat16 if dev == "cuda" else torch.float32
    layer = MoELayer(d=256, f=64, n_experts=64, k=6).to(dev)
    x = torch.randn(4096, 256, device=dev, dtype=dt)
    with torch.no_grad():
        y_loop, counts = layer(x, impl="loop")
        y_grp, _ = layer(x, impl="grouped")
    err = (y_loop.float() - y_grp.float()).abs().max().item()
    print(f"device={dev} dtype={dt}  tokens/expert min/mean/max = "
          f"{int(counts.min())}/{counts.float().mean():.0f}/{int(counts.max())}  MaxVio={maxvio(counts):.2f}")
    print(f"loop vs grouped max |diff| = {err:.2e}  (copies conserved: {int(counts.sum())} == {4096 * 6})")
    if dev == "cuda":
        import time
        for impl in ("loop", "grouped"):
            for _ in range(3):
                layer(x, impl=impl)
            torch.cuda.synchronize(); t0 = time.perf_counter()
            for _ in range(20):
                layer(x, impl=impl)
            torch.cuda.synchronize()
            print(f"{impl:8s}: {(time.perf_counter() - t0) / 20 * 1e3:.2f} ms per forward (64 experts, top-6)")
