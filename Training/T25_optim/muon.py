"""Muon (MomentUm Orthogonalized by Newton-Schulz), configured the way Kolibri-1 uses it.

What is here
- ns5():          Keller Jordan's quintic Newton-Schulz iteration, coefficients (3.4445, -4.7750, 2.0315).
                  Works on one matrix [m, n] or on a batch [b, m, n]: the batch runs as batched GEMMs, so
                  450 small expert matrices cost a handful of kernel launches instead of 450 x 15.
- sigma_map():    what one NS iteration does to a single singular value: s -> a*s + b*s^3 + c*s^5.
- ns_flops():     FLOPs of NS for an m x n matrix: steps * (4*m^2*n + 2*m^3), m = min(dims), n = max(dims).
- shape_scale():  the three per-shape LR conventions: Keller "original", Moonlight "match_rms_adamw",
                  and the "spectral" sqrt(d_out / d_in) that the Kolibri-1 tech report uses.
- KolibriMuon:    Nesterov momentum (mu = 0.95) -> NS5 -> spectral scale, with weight decay applied either
                  INDEPENDENTLY of the LR (W <- W * (1 - wd), Kolibri: wd = 2**-12) or COUPLED to it
                  (W <- W * (1 - lr * wd), the torch.optim.AdamW / torch.optim.Muon convention).
                  A 3-D parameter [E, out, in] is treated as E independent matrices (stacked experts).

Run:  python muon.py      (prints singular values before/after NS and the update RMS)
"""
import math

import torch

NS_COEFFS = (3.4445, -4.7750, 2.0315)      # Keller Jordan's quintic (maximises the slope at 0)
NS_SLOW = (2.0, -1.5, 0.5)                  # the classic cubic-like baseline: precise but slow


def ns5(G, steps=5, coeffs=NS_COEFFS, eps=1e-7, dtype=torch.bfloat16):
    """Approximately orthogonalise G (or every matrix of a batch G[b]): returns ~U V^T from G = U S V^T."""
    a, b, c = coeffs
    X = G.to(dtype)
    transpose = X.size(-2) > X.size(-1)
    if transpose:                                   # work with the smaller Gram matrix
        X = X.mT
    X = X / (X.norm(dim=(-2, -1), keepdim=True) + eps)   # Frobenius >= spectral norm, so every sigma <= 1
    for _ in range(steps):
        A = X @ X.mT                                # Gram matrix, [.., m, m]
        B = b * A + c * (A @ A)
        X = a * X + B @ X                           # each sigma -> a*s + b*s^3 + c*s^5
    if transpose:
        X = X.mT
    return X.to(G.dtype)


def sigma_map(s, steps=1, coeffs=NS_COEFFS):
    """Apply the NS polynomial to singular values s (float, list or tensor) `steps` times."""
    a, b, c = coeffs
    s = torch.as_tensor(s, dtype=torch.float64)
    for _ in range(steps):
        s = a * s + b * s ** 3 + c * s ** 5
    return s


def ns_flops(m, n, steps=5):
    """FLOPs of `steps` NS iterations on an m x n matrix (Gram on the small side)."""
    m, n = min(m, n), max(m, n)
    return steps * (4 * m * m * n + 2 * m ** 3)


def shape_scale(shape, mode="spectral"):
    """Per-shape multiplier on the LR. shape = (d_out, d_in) of an nn.Linear weight (last two dims)."""
    d_out, d_in = shape[-2], shape[-1]
    if mode == "spectral":                          # Kolibri-1 TR: keeps the Muon LR width-independent
        return math.sqrt(d_out / d_in)
    if mode == "original":                          # Keller Jordan / torch.optim.Muon default
        return math.sqrt(max(1.0, d_out / d_in))
    if mode == "match_rms_adamw":                   # Moonlight: update RMS ~ 0.2, reuse AdamW's LR and WD
        return 0.2 * math.sqrt(max(d_out, d_in))
    raise ValueError(mode)


@torch.no_grad()
def muon_direction(grad, buf, mu=0.95, nesterov=True, steps=5):
    """Momentum + Nesterov look-ahead + NS5. Updates `buf` in place and returns the orthogonalised step."""
    buf.lerp_(grad, 1 - mu)                         # M <- mu*M + (1-mu)*G   (EMA form)
    u = grad.lerp(buf, mu) if nesterov else buf     # Nesterov: (1-mu)*G + mu*M
    return ns5(u, steps=steps)                      # NS normalises, so the momentum's scale is irrelevant


class KolibriMuon(torch.optim.Optimizer):
    """Muon for 2-D matrices and stacked 3-D expert weights [E, out, in] (batched NS over dim 0)."""

    def __init__(self, params, lr=1e-3, momentum=0.95, nesterov=True, weight_decay=2 ** -12,
                 ns_steps=5, scale="spectral", wd_mode="independent"):
        if wd_mode not in ("independent", "coupled"):
            raise ValueError(wd_mode)
        defaults = dict(lr=lr, momentum=momentum, nesterov=nesterov, weight_decay=weight_decay,
                        ns_steps=ns_steps, scale=scale, wd_mode=wd_mode)
        super().__init__(params, defaults)
        for group in self.param_groups:
            for p in group["params"]:
                if p.ndim not in (2, 3):
                    raise ValueError("Muon is for matrices (2-D) or stacked matrices (3-D) only")

    @torch.no_grad()
    def step(self):
        for g in self.param_groups:
            for p in g["params"]:
                if p.grad is None:
                    continue
                st = self.state[p]
                if "momentum_buffer" not in st:
                    st["momentum_buffer"] = torch.zeros_like(p)       # one fp32 state: 4 B/param
                O = muon_direction(p.grad, st["momentum_buffer"], g["momentum"], g["nesterov"],
                                   g["ns_steps"])
                if g["wd_mode"] == "independent":
                    p.mul_(1 - g["weight_decay"])                    # same shrink every step, any LR
                else:
                    p.mul_(1 - g["lr"] * g["weight_decay"])          # PyTorch AdamW/Muon convention
                p.add_(O, alpha=-g["lr"] * shape_scale(p.shape, g["scale"]))


def singular_values(X):
    """Singular values of each matrix in X (float64), sorted descending."""
    return torch.linalg.svdvals(X.double())


if __name__ == "__main__":
    torch.manual_seed(0)
    # an ill-conditioned "momentum" matrix: singular values spread over 3 orders of magnitude
    m, n = 512, 2560
    U, _ = torch.linalg.qr(torch.randn(m, m, dtype=torch.float64))
    V, _ = torch.linalg.qr(torch.randn(n, m, dtype=torch.float64))
    s = torch.logspace(0, -3, m, dtype=torch.float64)
    G = (U * s) @ V.T
    out = ns5(G.float())
    sv = singular_values(out)
    print(f"input  sigma range: {s.min():.1e} .. {s.max():.1e}  (condition number {s.max() / s.min():.0f})")
    print(f"NS5 bf16 sigma range: {sv.min():.3f} .. {sv.max():.3f}  median {sv.median():.3f}")
    print("sigma_map, 5 steps:", [round(float(x), 3) for x in sigma_map([1e-3, 1e-2, 0.1, 0.5, 1.0], 5)])
    print(f"NS5 FLOPs for one 512x2560 expert matrix: {ns_flops(512, 2560):.3e}")
    W = torch.nn.Parameter(torch.randn(m, n) / n ** 0.5)
    W.grad = G.float()
    before = W.detach().clone()
    KolibriMuon([W], lr=1e-3).step()
    d = W.detach() - before * (1 - 2 ** -12)
    print(f"update RMS at lr 1e-3, spectral scale {shape_scale(W.shape):.3f}: {d.pow(2).mean().sqrt():.2e}")
