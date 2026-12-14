"""How much error does a ring reduction add when partial sums are kept (and sent) in bf16 instead of fp32?

Run:  python precision.py

Model: every rank holds a bf16 gradient (what backward produces with bf16 compute params). A ring
reduce-scatter adds one rank's contribution per hop to the partial sum it received, then stores/sends the
result in the wire dtype. So a bf16 ring rounds the running sum N-1 times. Reference = exact sum in float64.
"""
import torch


def ring_sum(contribs, dtype):
    """Sequential ring accumulation. The add itself is done in fp32 (as a kernel would); the result is
    rounded to `dtype` at every hop, because that is the format the next hop receives."""
    acc = contribs[0].to(dtype)
    for c in contribs[1:]:
        acc = (acc.float() + c.float()).to(dtype)
    return acc


def a2a_then_local_fp32(contribs):
    """bf16 on the wire, fp32 accumulation: exchange the raw bf16 contributions (all-to-all), then each
    rank sums its shard locally in fp32. Same bytes as a bf16 reduce-scatter, no rounding of partial sums."""
    acc = torch.zeros_like(contribs[0], dtype=torch.float32)
    for c in contribs:
        acc += c.float()
    return acc


def rel_err(approx, exact):
    return ((approx.double() - exact).norm() / exact.norm()).item()


def sweep(ranks=(2, 8, 16, 64, 128, 768), numel=1 << 14, seed=0):
    g = torch.Generator().manual_seed(seed)
    rows = []
    for n in ranks:
        contribs = [torch.randn(numel, generator=g).to(torch.bfloat16) for _ in range(n)]
        exact = torch.zeros(numel, dtype=torch.float64)
        for c in contribs:
            exact += c.double()
        rows.append({"ranks": n,
                     "fp32_ring": rel_err(ring_sum(contribs, torch.float32), exact),
                     "bf16_ring": rel_err(ring_sum(contribs, torch.bfloat16), exact),
                     "bf16_wire_fp32_acc": rel_err(a2a_then_local_fp32(contribs), exact)})
    return rows


if __name__ == "__main__":
    print(f"{'ranks':>6} {'fp32 ring':>11} {'bf16 ring':>11} {'bf16 wire+fp32 acc':>19}")
    for row in sweep():
        print(f"{row['ranks']:>6} {row['fp32_ring']:>11.2e} {row['bf16_ring']:>11.2e} {row['bf16_wire_fp32_acc']:>19.2e}")
    print("bf16 unit roundoff u = 2^-8 =", 2 ** -8)
