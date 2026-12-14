"""Reference (emulated) low-precision training formats for Lesson 15.

Everything here runs on CPU or any CUDA GPU: the formats are *emulated* with
torch.float8_e4m3fn / float8_e5m2 casts and plain fp32 math. Blackwell hardware does the
same arithmetic inside tcgen05 block-scaled MMAs; these functions are the "golden model"
you would test a real kernel against.

Conventions
- A GEMM Y = X @ W.T has X: (M, K) and W: (N, K). Blocks always run along the axis that the
  consuming GEMM reduces over ("axis" below).
- MXFP8 = OCP MX v1.0 element E4M3 (or E5M2) + one E8M0 (power-of-two) scale per 32 values.
- NVFP4 = E2M1 elements, one E4M3 scale per 16 values, plus one FP32 scale per tensor.
"""
from __future__ import annotations

import math

import torch

E4M3_MAX = 448.0          # OCP E4M3 "fn": no Inf, S.1111.111 is NaN -> max 1.75 * 2**8
E5M2_MAX = 57344.0
E2M1_MAX = 6.0
E2M1_GRID = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0])   # all non-negative E2M1 values

_ELEM_MAX = {torch.float8_e4m3fn: E4M3_MAX, torch.float8_e5m2: E5M2_MAX}


# ----------------------------------------------------------------------------------------------
# MXFP8: 1x32 blocks, E8M0 scale
# ----------------------------------------------------------------------------------------------
def _blocks(x: torch.Tensor, axis: int, block: int) -> torch.Tensor:
    """Move `axis` last and split it into (n_blocks, block)."""
    xt = x.movedim(axis, -1)
    if xt.shape[-1] % block:
        raise ValueError(f"dim {xt.shape[-1]} is not a multiple of the block size {block}")
    return xt.reshape(*xt.shape[:-1], xt.shape[-1] // block, block)


def _unblocks(xb: torch.Tensor, axis: int, shape) -> torch.Tensor:
    moved = list(shape)
    moved.append(moved.pop(axis if axis >= 0 else len(shape) + axis))
    return xb.reshape(moved).movedim(-1, axis)


def mx_scale_exponent(amax: torch.Tensor, elem_max: float, rounding: str = "rceil") -> torch.Tensor:
    """Unbiased E8M0 exponent e so that the block is stored as x / 2**e.

    rceil: e = ceil(log2(amax / elem_max))  -> amax / 2**e <= elem_max, the max always fits
           (cuBLAS, Transformer Engine, torchao RCEIL, Mishra et al. 2025).
    floor: e = floor(log2(amax)) - emax_elem  (the OCP v1.0 suggestion); for E4M3 emax_elem = 8,
           so amax / 2**e lands in [256, 512) and anything in (448, 512) is clipped.
    """
    amax = amax.clamp_min(2.0 ** -127)
    if rounding == "rceil":
        e = torch.ceil(torch.log2(amax / elem_max))
    elif rounding == "truncate":                              # naive: drop the mantissa of amax/elem_max
        e = torch.floor(torch.log2(amax / elem_max))          # -> amax / 2**e in [448, 896): max clips
    elif rounding == "floor":
        emax_elem = math.floor(math.log2(elem_max))          # 8 for E4M3, 15 for E5M2
        e = torch.floor(torch.log2(amax)) - emax_elem
    else:
        raise ValueError(rounding)
    return e.clamp(-127, 127)


def mx_quantize(x: torch.Tensor, axis: int = -1, block: int = 32,
                elem: torch.dtype = torch.float8_e4m3fn, rounding: str = "rceil"):
    """Quantize to MX format along `axis`. Returns (payload, e8m0_bytes, scale).

    payload: same shape as x, dtype `elem`; e8m0_bytes: uint8 biased exponents (bias 127),
    one per block; scale: the fp32 power-of-two scale per block (broadcastable to the blocks).
    """
    emax = _ELEM_MAX[elem]
    xb = _blocks(x.float(), axis, block)
    amax = xb.abs().amax(-1, keepdim=True)
    e = mx_scale_exponent(amax, emax, rounding)
    scale = torch.exp2(e)                                        # exact power of two
    q = (xb / scale).clamp(-emax, emax).to(elem)                 # RNE + explicit saturation
    payload = _unblocks(q, axis, x.shape)
    return payload, (e + 127).to(torch.uint8), scale


def mx_dequantize(payload: torch.Tensor, scale: torch.Tensor, axis: int = -1, block: int = 32):
    qb = _blocks(payload.float(), axis, block)
    return _unblocks(qb * scale, axis, payload.shape)


def mx_roundtrip(x, axis=-1, block=32, elem=torch.float8_e4m3fn, rounding="rceil"):
    q, _, s = mx_quantize(x, axis, block, elem, rounding)
    return mx_dequantize(q, s, axis, block)


def mx_matmul(x: torch.Tensor, w: torch.Tensor, block: int = 32) -> torch.Tensor:
    """Emulated MXFP8 fprop Y = X @ W.T: both operands blocked along K, fp32 accumulation.

    Equivalent to OCP Dot(A,B) = X_A * X_B * sum(P_A * P_B) summed over blocks in fp32.
    """
    xq = mx_roundtrip(x, axis=-1, block=block)           # X (M, K): 1x32 blocks along K
    wq = mx_roundtrip(w, axis=-1, block=block)           # W (N, K): 1x32 blocks along K
    return xq @ wq.T


def requantize_row_to_col(x: torch.Tensor, block: int = 32, elem=torch.float8_e4m3fn):
    """Dequantize a row-wise (blocks along dim 1) copy and re-quantize it column-wise (dim 0)."""
    row = mx_roundtrip(x, axis=1, block=block, elem=elem)
    return mx_roundtrip(row, axis=0, block=block, elem=elem)


def distinct_scales_per_column_group(x: torch.Tensor, block: int = 32) -> int:
    """How many different row-wise scales feed one 32-long column group?

    Wgrad needs one scale per 32 consecutive values along M (a column group). A row-wise copy
    has one scale per (row, K-block), so a column group of 32 rows sees up to 32 different
    scales: there is no single scale to hand to the tensor core -> you must re-quantize.
    """
    _, _, s = mx_quantize(x, axis=1, block=block)        # s: (M, K/block, 1)
    col_group = s[:block, 0, 0]                          # the 32 rows of the first column group
    return int(torch.unique(col_group).numel())


# ----------------------------------------------------------------------------------------------
# Per-tensor FP8 (the H100-era recipes), delayed vs current scaling
# ----------------------------------------------------------------------------------------------
def fp8_per_tensor_roundtrip(x: torch.Tensor, amax: float | None = None, elem=torch.float8_e4m3fn):
    """Current scaling if amax is None (scale from this tensor), else use the given amax."""
    emax = _ELEM_MAX[elem]
    a = float(x.abs().max()) if amax is None else float(amax)
    s = emax / max(a, 1e-30)
    return (x.float() * s).clamp(-emax, emax).to(elem).float() / s


class DelayedScaler:
    """Transformer-Engine-style delayed scaling: scale from the max of the last `history` amaxes.

    The current tensor's amax is recorded only AFTER it has been cast, so a sudden outlier is
    clipped on the step it appears, and then keeps the scale too small for `history` steps.
    """

    def __init__(self, history: int = 16, elem=torch.float8_e4m3fn):
        self.history, self.elem, self.amaxes = history, elem, []

    def cast(self, x: torch.Tensor):
        emax = _ELEM_MAX[self.elem]
        amax_used = max(self.amaxes[-self.history:]) if self.amaxes else float(x.abs().max())
        y = fp8_per_tensor_roundtrip(x, amax_used, self.elem)
        clipped = int((x.abs() > amax_used * (1 + 1e-6)).sum())
        self.amaxes.append(float(x.abs().max()))
        return y, clipped, amax_used


# ----------------------------------------------------------------------------------------------
# FP4: E2M1 rounding (nearest-even or stochastic), NVFP4 two-level scaling, Hadamard
# ----------------------------------------------------------------------------------------------
def e2m1_round(x: torch.Tensor, stochastic: bool = False, generator: torch.Generator | None = None):
    """Round values already scaled into [-6, 6] onto the E2M1 grid (saturating)."""
    grid = E2M1_GRID.to(x.device)
    a = x.abs().clamp(max=E2M1_MAX)
    hi_idx = torch.searchsorted(grid, a.contiguous()).clamp(1, len(grid) - 1)
    lo, hi = grid[hi_idx - 1], grid[hi_idx]
    frac = (a - lo) / (hi - lo)                                  # 0 at lo, 1 at hi
    if stochastic:
        u = torch.rand(a.shape, generator=generator, device=x.device)
        up = u < frac                                            # P(up) = distance to lo -> unbiased
    else:
        lo_even = ((hi_idx - 1) % 2 == 0)                        # even grid index = even mantissa
        up = (frac > 0.5) | ((frac == 0.5) & ~lo_even)
    return torch.where(up, hi, lo) * x.sign()


def e4m3_round(x: torch.Tensor) -> torch.Tensor:
    return x.clamp(-E4M3_MAX, E4M3_MAX).to(torch.float8_e4m3fn).float()


def nvfp4_roundtrip(x: torch.Tensor, block: int = 16, two_d: bool = False,
                    stochastic: bool = False, generator: torch.Generator | None = None):
    """NVFP4 quantize->dequantize along the last dim (TE form: x = q * s_block * s_global).

    s_global = amax_tensor / (448 * 6) (FP32), s_block = e4m3((amax_block / 6) / s_global).
    two_d=True uses 16x16 tiles (weights): the same scale for a whole tile, so the row-wise and
    column-wise quantized copies are identical (forward and backward see the same weights).
    """
    x = x.float()
    amax_t = float(x.abs().max())
    if amax_t == 0:
        return torch.zeros_like(x)
    s_global = amax_t / (E4M3_MAX * E2M1_MAX)
    if two_d:
        m, n = x.shape
        t = x.reshape(m // block, block, n // block, block)
        amax_b = t.abs().amax(dim=(1, 3), keepdim=True)
    else:
        t = x.reshape(*x.shape[:-1], x.shape[-1] // block, block)
        amax_b = t.abs().amax(-1, keepdim=True)
    s_block = e4m3_round((amax_b / E2M1_MAX) / s_global)
    s = (s_block * s_global).clamp_min(1e-30)
    q = e2m1_round(t / s, stochastic=stochastic, generator=generator)
    return (q * s).reshape(x.shape)


def mxfp4_roundtrip(x: torch.Tensor, block: int = 32):
    """MXFP4: E2M1 elements with a power-of-two (E8M0) scale, RCEIL so the max fits."""
    xb = x.float().reshape(*x.shape[:-1], x.shape[-1] // block, block)
    e = mx_scale_exponent(xb.abs().amax(-1, keepdim=True), E2M1_MAX, "rceil")
    s = torch.exp2(e)
    return (e2m1_round(xb / s) * s).reshape(x.shape)


def hadamard(n: int) -> torch.Tensor:
    """Orthonormal Sylvester Hadamard matrix (n a power of two): H @ H.T = I."""
    h = torch.ones(1, 1)
    while h.shape[0] < n:
        h = torch.cat([torch.cat([h, h], 1), torch.cat([h, -h], 1)], 0)
    return h / math.sqrt(n)


def random_hadamard(n: int = 16, seed: int = 0) -> torch.Tensor:
    """diag(random signs) @ H: still orthonormal. Flipping signs BEFORE H matters: H alone maps a
    constant block onto a single spike; random signs first make every input look 'random'."""
    g = torch.Generator().manual_seed(seed)
    signs = torch.randint(0, 2, (n,), generator=g).float() * 2 - 1
    return signs[:, None] * hadamard(n)  # row i scaled by signs[i]  ==  diag(signs) @ H


def rht_blocks(x: torch.Tensor, r: torch.Tensor) -> torch.Tensor:
    """Apply the 16x16 rotation to consecutive 16-blocks along the last dim."""
    n = r.shape[0]
    xb = x.float().reshape(*x.shape[:-1], x.shape[-1] // n, n)
    return (xb @ r).reshape(x.shape)


# ----------------------------------------------------------------------------------------------
# QAT: fake quantization with a straight-through estimator (Kolibri-RL style FP8 128x128 blocks)
# ----------------------------------------------------------------------------------------------
def fake_quant_fp8_blockwise(w: torch.Tensor, block: int = 128) -> torch.Tensor:
    """Quantize-dequantize W in 128x128 blocks with FP32 scales (amax / 448); STE backward.

    Values stay floats on the FP8 grid, so the math can stay BF16/FP32 (no FP8 kernels).
    w + (q - w).detach() has the value q and the gradient of the identity.
    """
    m, n = w.shape
    t = w.reshape(m // block, block, n // block, block)
    s = (t.detach().abs().amax(dim=(1, 3), keepdim=True) / E4M3_MAX).clamp_min(1e-30)
    q = ((t / s).clamp(-E4M3_MAX, E4M3_MAX).to(torch.float8_e4m3fn).float() * s).reshape(m, n)
    return w + (q - w).detach()


# ----------------------------------------------------------------------------------------------
# Metrics
# ----------------------------------------------------------------------------------------------
def rel_err(a: torch.Tensor, ref: torch.Tensor) -> float:
    """Relative Frobenius error ||a - ref|| / ||ref||."""
    return float((a.float() - ref.float()).norm() / ref.float().norm())


def quant_health(x: torch.Tensor, axis: int = -1, block: int = 32) -> dict:
    """Per-tensor health counters for an MXFP8 (E4M3, RCEIL) cast: what you would log per layer.

    rel_err: ||q - x|| / ||x||; zero_frac: non-zero inputs flushed to 0; subnormal_frac: non-zero
    inputs that land below E4M3's smallest normal (2**-6) after scaling, i.e. lose mantissa bits;
    clip_frac: elements saturated at 448 (0 with RCEIL, by construction); amax: max |x|.
    """
    x = x.float()
    q, _, s = mx_quantize(x, axis=axis, block=block)
    scaled = _blocks(x, axis, block) / s
    nz = x != 0
    deq = mx_dequantize(q, s, axis=axis, block=block)
    n = max(int(nz.sum()), 1)
    return {"rel_err": rel_err(deq, x),
            "zero_frac": float(((deq == 0) & nz).sum()) / n,
            "subnormal_frac": float(((scaled.abs() < 2.0 ** -6) & (scaled != 0)).sum()) / n,
            "clip_frac": float((scaled.abs() > E4M3_MAX).sum()) / n,
            "amax": float(x.abs().max())}


def heavy_tailed(shape, seed: int = 0, outlier_cols: int = 4, outlier_gain: float = 50.0):
    """Activation-like test data: Gaussian rows with a log-normal spread plus outlier channels."""
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(shape, generator=g)
    x = x * torch.exp(torch.randn(shape[0], 1, generator=g) * 1.5)       # rows span ~2^4 binades
    cols = torch.randperm(shape[1], generator=g)[:outlier_cols]
    x[:, cols] *= outlier_gain
    return x
