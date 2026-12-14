"""Back-of-envelope TP and CP costs used in Lesson 21 (same formulas as the lesson's widgets).

Conventions: bf16 activations (2 bytes); bandwidth per GPU per direction (NVLink 5 = 900 GB/s on HGX B200,
one 400 Gb/s NIC = 50 GB/s); F = ACHIEVED FLOP/s; ring algorithms; forward pass unless stated.
Kolibri-1 shapes are official (config.json); every time and ratio here is a derived estimate.
"""
NVLINK5, NIC400, PEAK_B200_BF16 = 900e9, 50e9, 2.25e15

KOL = dict(L=50, d=2560, nq=48, nkv=4, dh=128, vocab=128000, window=512, n_global=10, n_swa=40,
           micro_tokens=3 * 16384, tokens_per_gpu_step=2 * 3 * 16384,
           matmul_active=3_129_344_000)        # attention projections + 6 routed + 1 shared expert + router


# ---------------------------------------------------------------- tensor parallelism
def tp_message_bytes(tokens, h, dtype_bytes=2):
    """One Megatron TP all-reduce carries the layer's [b*s, h] activation."""
    return tokens * h * dtype_bytes


def tp_layer_bytes_per_gpu(tokens, h, t, dtype_bytes=2):
    """4 ring all-reduces per layer (2 forward, 2 backward), each sends 2(t-1)/t of the message."""
    return 4 * 2 * (t - 1) / t * tp_message_bytes(tokens, h, dtype_bytes)


def kolibri_layer_flops_per_token(s=16384):
    """Training FLOPs per token per layer, causal-aware, LM head excluded (same as trainFlopsPerToken)."""
    k = KOL
    dense = 6 * k["matmul_active"]
    s_glob = s / 2
    s_win = min(k["window"], s) * (1 - min(k["window"], s) / (2 * s))
    attn = 12 * k["nq"] * k["dh"] * (k["n_global"] * s_glob + k["n_swa"] * s_win)
    return (dense + attn) / k["L"]


def tp_ratio(t, h, flops, bw, layer_flops_per_token=None):
    """Exposed-TP-communication ratio = comm time / compute time per layer (no overlap).
    comm = 16*h*(t-1)/t bytes per token; compute = c_L/t FLOPs per token per GPU.
    With c_L = 72*h^2 (GPT-3-style block, attention-score FLOPs ignored) this is (2/9)(t-1)F/(hB)."""
    c_l = 72 * h * h if layer_flops_per_token is None else layer_flops_per_token
    return 16 * h * (t - 1) * flops / (c_l * bw)


def gemm_intensity_cap(n, k):
    """Upper bound on FLOP/B for a [M x K] @ [K x N] bf16 GEMM as M (tokens) grows:
    2MNK FLOPs / 2(MK + KN + MN) bytes -> N*K/(N+K). Below the B200 BF16 ridge (2.25e15/8e12 = 281) it is memory-bound."""
    return n * k / (n + k)


def tp_comm_bound_degree(h, flops, bw):
    """Smallest t at which the GPT-style ratio reaches 1: t = 1 + 4.5*h*B/F."""
    return 1 + 4.5 * h * bw / flops


# ---------------------------------------------------------------- context parallelism (per rank, per layer)
def kv_bytes_per_token(nkv, dh, dtype_bytes=2):
    return 2 * nkv * dh * dtype_bytes                  # K and V


def cp_ring_bytes(s, P, nkv, dh):
    """Pass-KV ring (or all-gather): every rank receives the other P-1 K/V shards."""
    return (P - 1) * (s // P) * kv_bytes_per_token(nkv, dh)


def cp_ulysses_bytes(s, P, nq, nkv, dh, replicate_kv=True, dtype_bytes=2):
    """Two all-to-alls: Q, K, V in and O out; each rank keeps 1/P and sends (P-1)/P of its shard.
    When P > n_kv each KV head must reach P/n_kv ranks (replication)."""
    rep = max(1, P / nkv) if replicate_kv else 1
    per_token = 2 * nq * dh * dtype_bytes + kv_bytes_per_token(nkv, dh, dtype_bytes) * rep
    return (P - 1) / P * (s // P) * per_token


def cp_halo_bytes(s, P, window, nkv, dh):
    """Window-aware exchange for sliding-window layers: the predecessor's last `window` tokens of K/V."""
    return min(window, (P - 1) * (s // P)) * kv_bytes_per_token(nkv, dh)


def attn_fwd_flops_per_rank(s, P, nq, dh, window=None):
    """Forward attention FLOPs per rank: causal global = 2*s^2*nq*dh/P (balanced); SWA ~ 4*(s/P)*W*nq*dh."""
    if window is None:
        return 2 * s * s * nq * dh / P
    return 4 * (s // P) * min(window, s) * nq * dh


def ring_min_tokens_per_rank(flops, bw, nq, nkv, causal=True):
    """Ring attention hides its transfer when tokens per rank c >= (F/B)*(n_kv/n_q) (x2 if causal)."""
    return (2 if causal else 1) * flops / bw * nkv / nq


if __name__ == "__main__":
    k = KOL
    msg = tp_message_bytes(k["micro_tokens"], k["d"])
    print(f"Kolibri TP all-reduce message: {msg / 1e6:.1f} MB; per layer per GPU at TP4: "
          f"{tp_layer_bytes_per_gpu(k['micro_tokens'], k['d'], 4) / 1e9:.2f} GB")
    c_l = kolibri_layer_flops_per_token()
    print(f"Kolibri training FLOPs per token per layer (16k, causal): {c_l:.3e}")
    for t in (2, 4, 8):
        print(f"  TP{t}: ratio at 40% MFU over NVLink 5 = {tp_ratio(t, k['d'], 0.4 * PEAK_B200_BF16, NVLINK5, c_l):.2f}")
    caps = [gemm_intensity_cap(512 // t if t <= 4 else 128, k["d"]) for t in (1, 2, 4, 8)]
    print("Kolibri K/V projection intensity cap at TP1/2/4/8 (FLOP/B; B200 ridge 281):", [round(c) for c in caps])
    print(f"Llama 3 405B TP8 on H100: NVLink {tp_ratio(8, 16384, 430e12, 450e9):.3f}, IB {tp_ratio(8, 16384, 430e12, 50e9):.3f}")
    s, P = 262144, 8
    print(f"Kolibri 262k, CP8, per rank per layer: halo {cp_halo_bytes(s, P, 512, 4, 128) / 2**20:.2f} MiB, "
          f"ring {cp_ring_bytes(s, P, 4, 128) / 1e6:.0f} MB, Ulysses {cp_ulysses_bytes(s, P, 48, 4, 128, False) / 1e6:.0f}"
          f"-{cp_ulysses_bytes(s, P, 48, 4, 128) / 1e6:.0f} MB")
    print(f"  global-layer forward FLOPs per rank {attn_fwd_flops_per_rank(s, P, 48, 128):.3e}; "
          f"SWA {attn_fwd_flops_per_rank(s, P, 48, 128, 512):.3e}")
    print(f"  ring hides its transfer above {ring_min_tokens_per_rank(1.1e15, NVLINK5, 48, 4):.0f} tokens/rank on NVLink, "
          f"{ring_min_tokens_per_rank(1.1e15, NIC400, 48, 4):.0f} on IB")
