"""Gradient noise scale from data parallelism, almost for free (McCandlish et al. 2018, App. A).

Each rank already has a SMALL-batch gradient (its own micro-batch, B_small examples) before the
all-reduce and the BIG-batch gradient (B_big = B_small * world) after it. Two squared norms give
unbiased estimates of |G|^2 (true gradient) and tr(Sigma) (per-example gradient variance):

    |G|^2    ~= (B_big*|g_big|^2 - B_small*|g_small|^2) / (B_big - B_small)
    tr(Sigma)~= (|g_small|^2 - |g_big|^2) / (1/B_small - 1/B_big)
    B_simple  = tr(Sigma) / |G|^2          (≈ the critical batch size)

Both estimates are noisy: keep an exponential moving average of each and take the ratio of the
averages, never the average of ratios. Cost: two scalar reductions per step.
"""
import torch


def noise_scale_terms(g_small_sq, g_big_sq, b_small, b_big):
    g2 = (b_big * g_big_sq - b_small * g_small_sq) / (b_big - b_small)
    tr_sigma = (g_small_sq - g_big_sq) / (1.0 / b_small - 1.0 / b_big)
    return g2, tr_sigma


class NoiseScaleEMA:
    def __init__(self, beta=0.95):
        self.beta, self.g2, self.s = beta, None, None

    def update(self, g_small_sq, g_big_sq, b_small, b_big):
        g2, s = noise_scale_terms(g_small_sq, g_big_sq, b_small, b_big)
        if self.g2 is None:
            self.g2, self.s = g2, s
        else:
            self.g2 = self.beta * self.g2 + (1 - self.beta) * g2
            self.s = self.beta * self.s + (1 - self.beta) * s
        return self.s / self.g2


def grad_sq_norm(params):
    return float(sum((p.grad.double() ** 2).sum() for p in params if p.grad is not None))


def synthetic_check(dim=64, world=8, b_local=4, steps=400, seed=0):
    """Per-example gradients g_i = G + noise with a KNOWN covariance; returns (estimate, truth)."""
    gen = torch.Generator().manual_seed(seed)
    G = torch.randn(dim, generator=gen, dtype=torch.float64) * 0.1
    scales = torch.linspace(0.2, 1.0, dim, dtype=torch.float64)    # Sigma = diag(scales^2)
    truth = float((scales ** 2).sum() / (G ** 2).sum())
    ema = NoiseScaleEMA(beta=0.99)
    est = None
    for _ in range(steps):
        per_ex = G + torch.randn(world, b_local, dim, generator=gen, dtype=torch.float64) * scales
        g_local = per_ex.mean(1)                 # each rank's micro-batch gradient
        g_big = g_local.mean(0)                  # what the all-reduce (mean) returns
        g_small_sq = float((g_local ** 2).sum(1).mean())   # average over ranks: free extra samples
        est = ema.update(g_small_sq, float((g_big ** 2).sum()), b_local, b_local * world)
    return est, truth


# ---------------------------------------------------------------- DDP integration
class GNSState:
    """Comm-hook state: sums |bucket|^2 of the LOCAL gradient before it is averaged."""
    def __init__(self):
        self.local_sq = None

    def pop(self):
        v, self.local_sq = self.local_sq, None
        return v


def gns_comm_hook(state, bucket):
    """A DDP comm hook = the default all-reduce plus one extra squared norm per bucket.
    Kept as a tensor (no .item()), so on GPU it adds no host sync."""
    import torch.distributed as dist
    buf = bucket.buffer()
    sq = buf.double().square().sum()
    state.local_sq = sq if state.local_sq is None else state.local_sq + sq
    fut = dist.all_reduce(buf, async_op=True).get_future()
    return fut.then(lambda f: f.value()[0].div_(dist.get_world_size()))
