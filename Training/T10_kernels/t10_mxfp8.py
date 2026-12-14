"""MXFP8 quantisation (row-wise 1x32 blocks along the last dim) in Triton, plus a bit-exact PyTorch reference.

Recipe (OCP MX element/scale formats, scale rounded UP as in the MXFP8 pre-training recipe and cuBLAS):
  1. amax = max |x| over each block of 32 consecutive values along K (the GEMM reduction dim)
  2. scale = 2^e with e = ceil(log2(amax / 448)), stored as one E8M0 byte (biased exponent e + 127)
  3. q = cast_E4M3(x / scale), round-to-nearest-even; by construction |x / scale| <= 448 (E4M3 max)

We compute e WITHOUT division or log2. Write amax = m * 2^E with m in [1, 2). Since 448 = 1.75 * 2^8:
  e = E - 8 + (1 if m > 1.75 else 0)        i.e. in bits: biased = Eb - 8 + (mantissa > 0x600000)
This is the exact real-number ceiling; implementations that compute amax * (1/448) in floating point can
differ at exact boundaries, so a bit-exact test must pin the formula.
Special values (our documented choice, matched by the reference): a block containing NaN or +-inf gets the
E8M0 NaN code 0xFF and all its 32 outputs are NaN. All-zero blocks get scale byte 0 (2^-127) and q = 0.
Cost: one read of x (2 B/elem for bf16) + one write of q (1 B) + 1/32 B of scale = 3.03 B/elem.
"""
import torch
import triton
import triton.language as tl

E4M3_MAX = 448.0
BLOCK = 32


@triton.jit
def _mxfp8_quant(X, Q, S, M, K, stride_x, stride_q, stride_s,
                 BLOCK_M: tl.constexpr, BLOCK_K: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_k = tl.program_id(1)
    G: tl.constexpr = BLOCK_K // 32                       # scale blocks per tile row
    rows = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    cols = pid_k * BLOCK_K + tl.arange(0, BLOCK_K)
    mask = (rows[:, None] < M) & (cols[None, :] < K)
    x = tl.load(X + rows[:, None].to(tl.int64) * stride_x + cols[None, :], mask=mask, other=0.0)
    xb = tl.reshape(x.to(tl.float32), (BLOCK_M, G, 32))
    amax = tl.max(tl.abs(xb), axis=2)                     # [BLOCK_M, G]
    bad = tl.sum((xb != xb).to(tl.int32), axis=2) > 0     # tl.max may drop NaN: detect it explicitly
    bits = amax.to(tl.int32, bitcast=True)
    eb = (bits >> 23) & 0xFF                              # biased exponent of amax
    up = ((bits & 0x7FFFFF) > 0x600000).to(tl.int32)      # mantissa > 1.75 ?
    e = tl.minimum(tl.maximum(eb - 8 + up, 0), 254)       # exact ceil(log2(amax / 448)), biased, clamped
    e = tl.where((eb == 255) | bad, 255, e)               # inf or NaN in the block -> E8M0 NaN
    inv = ((254 - tl.minimum(e, 254)) << 23).to(tl.float32, bitcast=True)   # 2^(127 - e): no division
    q = xb * inv[:, :, None]                              # exact (power-of-two scaling)
    q = tl.minimum(tl.maximum(q, -448.0), 448.0)
    q = tl.where((e == 255)[:, :, None], float("nan"), q)
    q = tl.reshape(q, (BLOCK_M, BLOCK_K))
    tl.store(Q + rows[:, None].to(tl.int64) * stride_q + cols[None, :], q.to(tl.float8e4nv), mask=mask)
    scol = pid_k * G + tl.arange(0, G)
    smask = (rows[:, None] < M) & (scol[None, :] < K // 32)
    tl.store(S + rows[:, None].to(tl.int64) * stride_s + scol[None, :], e.to(tl.uint8), mask=smask)


def mxfp8_quantize(x: torch.Tensor, block_m: int = 64, block_k: int = 256, num_warps: int = 2):
    """x: [M, K] (K % 32 == 0) -> (q [M, K] float8_e4m3fn, scale bytes [M, K // 32] uint8, biased E8M0).
    Defaults from a sweep on an RTX 4080 Laptop: 33 GB/s (worst tile config) to 360 GB/s (this one)."""
    assert x.dim() == 2 and x.shape[1] % BLOCK == 0, "K must be a multiple of 32 (pad first)"
    x = x.contiguous()
    m, k = x.shape
    q = torch.empty((m, k), device=x.device, dtype=torch.float8_e4m3fn)
    s = torch.empty((m, k // BLOCK), device=x.device, dtype=torch.uint8)
    if m and k:
        grid = (triton.cdiv(m, block_m), triton.cdiv(k, block_k))
        _mxfp8_quant[grid](x, q, s, m, k, x.stride(0), q.stride(0), s.stride(0),
                           BLOCK_M=block_m, BLOCK_K=block_k, num_warps=num_warps)
    return q, s


def mxfp8_quantize_ref(x: torch.Tensor):
    """Bit-exact PyTorch reference (same formula, integer bit tricks, NaN/inf rules)."""
    m, k = x.shape
    xb = x.float().reshape(m, k // BLOCK, BLOCK)
    amax = xb.abs().amax(-1)                               # propagates NaN
    bits = amax.view(torch.int32)
    eb = (bits >> 23) & 0xFF
    up = ((bits & 0x7FFFFF) > 0x600000).int()
    e = (eb - 8 + up).clamp(0, 254)
    e = torch.where(eb == 255, torch.full_like(e, 255), e)
    inv = ((254 - e.clamp(max=254)) << 23).view(torch.float32)
    q = (xb * inv[..., None]).clamp(-E4M3_MAX, E4M3_MAX)
    q = torch.where((e == 255)[..., None], torch.full_like(q, float("nan")), q)
    return q.reshape(m, k).to(torch.float8_e4m3fn), e.to(torch.uint8)


def mxfp8_dequantize(q: torch.Tensor, s: torch.Tensor) -> torch.Tensor:
    m, k = q.shape
    scale = torch.exp2(s.float() - 127.0)                  # E8M0 byte -> 2^(byte - 127)
    scale = torch.where(s == 255, torch.full_like(scale, float("nan")), scale)
    return (q.float().reshape(m, k // BLOCK, BLOCK) * scale[..., None]).reshape(m, k)


def scales_to_blocked(s: torch.Tensor) -> torch.Tensor:
    """Rearrange [M, K/32] scale bytes into the 512-byte (128 rows x 4 scales) tiles that Blackwell's
    block-scaled tcgen05 MMA reads: inside a tile, offset = (row % 32) * 16 + (row // 32) * 4 + kblock.
    Tiles of one 128-row group are consecutive along K. Partial tiles are zero-padded."""
    m, kb = s.shape
    mp, kp = triton.cdiv(m, 128) * 128, triton.cdiv(kb, 4) * 4
    pad = torch.zeros((mp, kp), dtype=s.dtype, device=s.device)
    pad[:m, :kb] = s
    t = pad.view(mp // 128, 128, kp // 4, 4).permute(0, 2, 1, 3)       # (row tile, k tile, 128, 4)
    t = t.reshape(-1, 4, 32, 4).transpose(1, 2)                         # (tile, row % 32, row // 32, k)
    return t.reshape(-1).contiguous()
