"""The kernel ledger of one Kolibri-1 block (Lesson 09): FLOPs and HBM bytes per op, eager vs fused.

Forward pass of ONE layer for ONE micro-step on ONE GPU: T = 49,152 tokens (3 x 16k, official), bf16 activations,
balanced routing with EP8 (each GPU receives T*k = 294,912 expert rows; official shapes, derived count).
"eager" = one kernel per PyTorch op as reference model code writes it (HF-style RMSNorm with an fp32 upcast);
"fused" = the fusion this lesson describes. The lesson's interactive widget uses the same formulas (JS mirror).
All byte counts are first-order estimates: tiny per-row tensors are ignored.
"""
from __future__ import annotations

from dataclasses import dataclass

# Kolibri-1 (official config) and B200 (course constants HW.B200)
T, D, NQ, NKV, DH = 49152, 2560, 48, 4, 128
Q, KV = NQ * DH, NKV * DH                     # 6,144 and 512
E, K, W, SW, EP, SEQ, WIN, L, V = 384, 6, 512, 512, 8, 16384, 512, 50, 128000
R = T * K                                     # routed rows received per GPU (balanced)
B = 2                                         # bf16 bytes
MATMUL = 1.439e15                             # sustained BF16 matmul (Stas Bekman MSMF, HW.B200.msmf.bf16)
HBM = 0.9 * 8e12                              # achieved HBM bandwidth: 90% of 8 TB/s = 7.2 TB/s
NVLINK = 900e9                                # per direction
A2A_BYTES = 0.975e9                           # per op per GPU per layer (dedup, bf16; R19/T23 canonical)


@dataclass
class Op:
    name: str
    flops: float
    eager: float          # HBM bytes, eager
    fused: float          # HBM bytes, fused
    k_eager: int          # kernel launches, eager
    k_fused: int
    key: str | None       # which fusion toggle switches eager -> fused (None: always the same)
    comm: float = 0.0     # NVLink bytes (all-to-all), not HBM


def s_eff(global_layer: bool) -> float:
    """Mean keys per query, causal-aware (course convention, same as trainFlopsPerToken)."""
    return SEQ / 2 if global_layer else WIN * (1 - WIN / (2 * SEQ))


def ops(global_layer: bool = False) -> list[Op]:
    site_e, site_f = 78 * D * T, 8 * D * T     # post-norm + residual add + next pre-norm: 36 + 6 + 36 vs 8 B/elt
    qk = T * (Q + KV)                          # q and k elements after the QKV GEMM
    qk_e = (36 + (0 if global_layer else 20)) * qk   # HF-style per-head RMSNorm (36 B) + HF RoPE (20 B, SWA only)
    gemm = lambda m, k, n, wcount=1: B * (m * k + m * n + wcount * k * n)   # read A, write C, read weights
    return [
        Op("QKV projection (GEMM)", 2 * T * D * (Q + 2 * KV),
           B * (3 * T * D + T * (Q + 2 * KV) + D * (Q + 2 * KV)), gemm(T, D, Q + 2 * KV), 3, 1, "qkv"),
        Op("QK-norm + RoPE", 0, qk_e, 4 * qk, 14 if global_layer else 24, 1, "qk"),
        Op("attention core (FA4)", 4 * T * NQ * DH * s_eff(global_layer),
           B * T * (2 * Q + 2 * KV) + 4 * T * NQ, B * T * (2 * Q + 2 * KV) + 4 * T * NQ, 1, 1, None),
        Op("O projection (GEMM)", 2 * T * Q * D, gemm(T, Q, D), gemm(T, Q, D), 1, 1, None),
        Op("post-norm + residual + pre-norm", 0, site_e, site_f, 15, 1, "norm"),
        Op("router GEMM", 2 * T * D * E, gemm(T, D, E), gemm(T, D, E), 1, 1, None),
        Op("sigmoid + bias + top-k", 0, T * (10 * E + 40 * K), T * (2 * E + 8 * K), 5, 1, "router"),
        Op("permute (+ receiver re-sort)", 0, 8 * K * D * T + 384 * T, 4 * K * D * T, 5, 1, "permute"),
        Op("dispatch all-to-all", 0, 0, 0, 1, 1, None, comm=A2A_BYTES),
        Op("expert gate/up (grouped GEMM)", 2 * R * D * 2 * W, gemm(R, D, 2 * W, 0) + B * (E // EP) * D * 2 * W,
           gemm(R, D, 2 * W, 0) + B * (E // EP) * D * 2 * W, 1, 1, None),
        Op("SwiGLU x router weight", 0, 14 * R * W, 6 * R * W, 3, 1, "swiglu"),
        Op("expert down (grouped GEMM)", 2 * R * W * D, gemm(R, W, D, 0) + B * (E // EP) * W * D,
           gemm(R, W, D, 0) + B * (E // EP) * W * D, 1, 1, None),
        Op("combine all-to-all", 0, 0, 0, 1, 1, None, comm=A2A_BYTES),
        Op("unpermute + weighted sum + shared add", 0, (10 * K + 8) * D * T, (6 * K + 4) * D * T, 5, 1, "permute"),
        Op("shared expert gate/up (GEMM)", 2 * T * D * 2 * SW, gemm(T, D, 2 * SW), gemm(T, D, 2 * SW), 1, 1, None),
        Op("shared SwiGLU", 0, 10 * T * SW, 6 * T * SW, 2, 1, "swiglu"),
        Op("shared expert down (GEMM)", 2 * T * SW * D, gemm(T, SW, D), gemm(T, SW, D), 1, 1, None),
        Op("post-norm + residual + next pre-norm", 0, site_e, site_f, 15, 1, "norm"),
    ]


ALL = {"qkv", "qk", "norm", "router", "permute", "swiglu"}


def ledger(fused: set[str] = frozenset(), global_layer: bool = False, overlap_shared: bool = False,
           hbm: float = HBM, matmul: float = MATMUL):
    rows, t_comp, t_mem_ops, nbytes, nkern, comm = [], 0.0, 0.0, 0.0, 0, 0.0
    shared_t = 0.0
    for op in ops(global_layer):
        on = op.key in fused
        b = op.fused if on else op.eager
        kern = op.k_fused if on else op.k_eager
        if op.comm:
            t = op.comm / NVLINK
            comm += t
            rows.append((op.name, 0.0, b, t, "nvlink"))
            continue
        t = max(op.flops / matmul, b / hbm)
        bound = "compute" if op.flops / matmul >= b / hbm else "memory"
        if op.name.startswith("shared"):
            shared_t += t
        t_comp += t
        if bound == "memory":
            t_mem_ops += t
        nbytes += b
        nkern += kern
        rows.append((op.name, op.flops, b, t, bound))
    hidden = min(shared_t, comm / 2) if overlap_shared else 0.0    # shared expert hides under the dispatch only
    total = t_comp + comm - hidden
    return dict(rows=rows, bytes=nbytes, kernels=nkern, t_compute=t_comp, t_memory_ops=t_mem_ops, t_comm=comm,
                hidden=hidden, total=total)


# ---------- LM head + cross-entropy and optimizer (per micro-step / per step) ----------
LOGITS = T * V                                     # 6.29e9 per micro-step
HEAD_FWD_FLOPS = 2 * T * D * V                     # 3.22e13
CE_EAGER_BYTES_PER_LOGIT = 42                      # my count of the eager kernels, fwd + bwd (see lesson)
ADAMW_BYTES_PER_PARAM = 16 + 12                    # read p, g, m, v (fp32) + write p, m, v


if __name__ == "__main__":
    for glob in (False, True):
        for name, f in (("eager", set()), ("fused", ALL)):
            r = ledger(f, glob)
            print(f"{'global' if glob else 'SWA':6s} {name}: {r['bytes'] / 1e9:6.2f} GB HBM, {r['kernels']:3d} kernels,"
                  f" compute+glue {r['t_compute'] * 1e3:6.2f} ms (memory-bound ops {r['t_memory_ops'] * 1e3:5.2f} ms),"
                  f" all-to-all {r['t_comm'] * 1e3:4.2f} ms")
    r = ledger(set(), False)
    for n, fl, b, t, bd in r["rows"]:
        print(f"  {n:40s} {fl / 1e12:7.2f} TFLOP {b / 1e9:6.2f} GB {t * 1e3:6.3f} ms  {bd}")
    print(f"logits: {LOGITS:.3e}; bf16 {LOGITS * 2 / 1e9:.1f} GB; fp32 {LOGITS * 4 / 1e9:.1f} GB; "
          f"head fwd {HEAD_FWD_FLOPS:.3e} FLOP = {HEAD_FWD_FLOPS / MATMUL * 1e3:.1f} ms; "
          f"eager CE traffic {LOGITS * CE_EAGER_BYTES_PER_LOGIT / 1e9:.0f} GB = "
          f"{LOGITS * CE_EAGER_BYTES_PER_LOGIT / HBM * 1e3:.0f} ms")
