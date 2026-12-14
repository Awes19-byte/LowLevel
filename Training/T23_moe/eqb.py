"""T23 hands-on: an EXACT global quantile of BF16 routing margins with two tiny all-reduces
(the idea behind Exact Quantile Balancing, arXiv 2609.28053, as described in R19).

BF16 has only 65,536 bit patterns. Map each value to a 16-bit key that sorts like the float, then do a
radix select with 8-bit digits:
  pass 1: every rank histograms the HIGH byte of its keys into 256 bins per expert -> all-reduce (sum)
          -> the cumulative sum finds the bin u holding the r-th smallest value, and the rank rho inside it
  pass 2: every rank re-scans only keys whose high byte == u, histograms their LOW byte -> all-reduce
          -> the first low byte v whose cumulative count reaches rho completes the key (u, v)
Communication: 2 x 256 x E int32 per layer per optimizer step, independent of the number of tokens,
and the answer does not depend on how tokens were split across ranks (partition-invariant).

Run:  python Training/T23_moe/eqb.py
"""
import torch


def bf16_key(x):
    """bf16 -> int32 key in [0, 65535] with the same order as the floats."""
    b = x.contiguous().view(torch.int16).to(torch.int32) & 0xFFFF
    return torch.where((b & 0x8000) != 0, (~b) & 0xFFFF, b | 0x8000)   # negatives: flip all; else set sign bit


def key_to_bf16(key):
    b = torch.where((key & 0x8000) != 0, key & 0x7FFF, (~key) & 0xFFFF)
    return torch.where(b >= 0x8000, b - 0x10000, b).to(torch.int16).view(torch.bfloat16)


def byte_hist(keys, shift, mask):
    """[E, 256] counts of one byte of the keys (keys: [T, E] int32), only where mask is True."""
    E = keys.shape[1]
    h = torch.zeros(E, 256, dtype=torch.int64)
    h.scatter_add_(1, ((keys >> shift) & 0xFF).t().contiguous(), mask.t().contiguous().long())
    return h


def eqb_select(rank_margins, r, all_reduce=lambda hs: torch.stack(hs).sum(0)):
    """r-th smallest margin per expert over ALL ranks' tokens. rank_margins: list (one per rank and
    micro-batch) of [T_local, E] bf16 tensors. all_reduce sums a list of per-rank [E, 256] histograms."""
    keys = [bf16_key(m) for m in rank_margins]       # kept (or recomputed) for pass 2
    ones = lambda k: torch.ones_like(k, dtype=torch.bool)
    H = all_reduce([byte_hist(k, 8, ones(k)) for k in keys])           # pass 1
    cum = H.cumsum(1)
    u = (cum < r).sum(1)                             # high byte holding the r-th value
    prev = cum.gather(1, (u - 1).clamp(min=0)[:, None])[:, 0]
    rho = r - torch.where(u > 0, prev, torch.zeros_like(u))   # rank inside that bin
    L = all_reduce([byte_hist(k, 0, (k >> 8) == u[None, :]) for k in keys])  # pass 2
    v = (L.cumsum(1) < rho[:, None]).sum(1)
    return key_to_bf16((u << 8) | v)                 # exact bf16 quantile per expert


def margins_bf16(z, bias, K):
    """Margin of token t for expert e = cutoff_t - z_te, cutoff_t = (K+1)-th largest biased logit.
    Expert e makes token t's top-K roughly when its bias exceeds that margin."""
    biased = z.float() + bias.float()
    cutoff = biased.topk(K + 1, dim=-1).values[:, K:K + 1]
    return (cutoff - z.float()).to(torch.bfloat16)


def eqb_bias(rank_logits, bias, K):
    """New bias = per-expert r-th smallest margin over the global batch (r = T*K/E), mean-centred."""
    T = sum(z.shape[0] for z in rank_logits)
    E = rank_logits[0].shape[1]
    b_hat = eqb_select([margins_bf16(z, bias, K) for z in rank_logits], r=T * K // E).float()
    return b_hat - b_hat.mean()                            # a common shift changes no top-K choice


if __name__ == "__main__":
    torch.manual_seed(0)
    ranks, mbs, T_mb, E, K = 8, 2, 512, 64, 4
    pop = 1.0 * torch.randn(E)                             # some experts are popular
    logits = [(torch.randn(T_mb, E) + pop).bfloat16() for _ in range(ranks * mbs)]
    bias = torch.zeros(E)
    load0 = torch.bincount(torch.cat([(z.float() + bias).topk(K).indices for z in logits]).flatten(), minlength=E)
    b = eqb_bias(logits, bias, K)
    load1 = torch.bincount(torch.cat([(z.float() + b).topk(K).indices for z in logits]).flatten(), minlength=E)
    target = ranks * mbs * T_mb * K // E
    print(f"target load {target}; MaxVio before {load0.max() / load0.float().mean() - 1:.2f}, "
          f"after one EQB update {load1.max() / load1.float().mean() - 1:.2f}")
    print(f"communication for Kolibri (E=384): 2 x 256 x 384 x 4 B = {2 * 256 * 384 * 4 / 1024:.0f} KiB per layer, "
          f"x 50 layers = {2 * 256 * 384 * 4 * 50 / 2**20:.1f} MiB per optimizer step")
