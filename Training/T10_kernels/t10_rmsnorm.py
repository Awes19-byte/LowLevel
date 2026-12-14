"""Fused residual-add + RMSNorm, forward AND backward, in Triton, wired into PyTorch two ways.

Math (one row of width N, eps > 0):
    h    = x + residual                      the new residual stream (returned, rounded to the input dtype)
    rstd = 1 / sqrt(mean(h^2) + eps)         one fp32 number per row (saved for backward: 4 bytes/row)
    y    = h * rstd * w
Backward, with g = dy * w and c = mean(g * h) over the row:
    dh = rstd * (g - h * rstd^2 * c) + dh_out    (dh_out = gradient arriving at the residual output h)
    dx = dresidual = dh
    dw = sum over rows of dy * h * rstd           (a cross-row reduction: partial sums per program, then .sum(0))

Two integrations of the SAME kernels:
  * add_rmsnorm(...)      torch.library.custom_op + register_fake + register_autograd
                          (opaque to torch.compile, but traceable: no graph break)
  * AddRMSNormFn.apply()  classic torch.autograd.Function (shows mark_non_differentiable,
                          set_materialize_grads, once_differentiable)
The kernels are dtype-generic: with float64 inputs they compute in float64, so gradcheck can run on the
real kernel, not only on a reference.
"""
from typing import Optional, Tuple

import torch
import triton
import triton.language as tl
from torch.autograd.function import once_differentiable


def launch_config(n_cols: int) -> Tuple[int, int]:
    """BLOCK_N covers the whole row (power of two >= N); about one warp per 256 elements, 1..16 warps."""
    block = triton.next_power_of_2(n_cols)
    num_warps = min(max(block // 256, 1), 16)
    return block, num_warps


@triton.jit
def _add_rmsnorm_fwd(X, R, W, Y, H, RSTD, stride, N, eps,
                     BLOCK_N: tl.constexpr, FP64: tl.constexpr):
    row = tl.program_id(0)                               # one program per row
    cols = tl.arange(0, BLOCK_N)                         # BLOCK_N lanes; the tail beyond N is masked
    mask = cols < N
    off = row.to(tl.int64) * stride + cols               # int64: rows*stride can exceed 2^31
    acc = tl.float64 if FP64 else tl.float32             # accumulate in fp32 (fp64 for gradcheck)
    x = tl.load(X + off, mask=mask, other=0.0)
    r = tl.load(R + off, mask=mask, other=0.0)
    h = (x.to(acc) + r.to(acc)).to(H.dtype.element_ty)   # round like the unfused graph would
    tl.store(H + off, h, mask=mask)
    hf = h.to(acc)
    rstd = 1.0 / tl.sqrt(tl.sum(hf * hf, axis=0) / N + eps)   # masked lanes are 0: they do not count
    w = tl.load(W + cols, mask=mask, other=0.0).to(acc)
    tl.store(Y + off, (hf * rstd * w).to(Y.dtype.element_ty), mask=mask)
    tl.store(RSTD + row, rstd)


@triton.jit
def _add_rmsnorm_bwd(DY, DHO, H, W, RSTD, DH, DW_PART, stride, N, M, rows_per_prog,
                     HAS_DHO: tl.constexpr, BLOCK_N: tl.constexpr, FP64: tl.constexpr):
    pid = tl.program_id(0)                               # each program owns rows_per_prog consecutive rows
    cols = tl.arange(0, BLOCK_N)
    cmask = cols < N
    acc = tl.float64 if FP64 else tl.float32
    w = tl.load(W + cols, mask=cmask, other=0.0).to(acc)
    dw = tl.zeros([BLOCK_N], dtype=acc)                  # partial dW for this program, in registers
    for i in range(0, rows_per_prog):
        row = pid * rows_per_prog + i
        rmask = cmask & (row < M)
        off = row.to(tl.int64) * stride + cols
        h = tl.load(H + off, mask=rmask, other=0.0).to(acc)
        dy = tl.load(DY + off, mask=rmask, other=0.0).to(acc)
        rstd = tl.load(RSTD + row, mask=row < M, other=0.0).to(acc)
        g = dy * w
        c = tl.sum(g * h, axis=0) / N
        dh = rstd * (g - h * (rstd * rstd * c))
        if HAS_DHO:                                       # gradient that reached the residual output
            dh += tl.load(DHO + off, mask=rmask, other=0.0).to(acc)
        tl.store(DH + off, dh.to(DH.dtype.element_ty), mask=rmask)
        dw += dy * h * rstd
    tl.store(DW_PART + pid * N + cols, dw, mask=cmask)  # one partial row per program; no atomics


# ----------------------------------------------------------------------------- python launchers
def _rstd_dtype(dtype):
    return torch.float64 if dtype == torch.float64 else torch.float32


def add_rmsnorm_fwd_impl(x, residual, weight, eps):
    n = x.shape[-1]
    x2 = x.reshape(-1, n).contiguous()
    r2 = residual.reshape(-1, n).contiguous()
    m = x2.shape[0]
    y, h = torch.empty_like(x2), torch.empty_like(x2)
    rstd = torch.empty(m, device=x.device, dtype=_rstd_dtype(x.dtype))
    if m > 0:                                            # an "empty expert": launch nothing
        block, warps = launch_config(n)
        _add_rmsnorm_fwd[(m,)](x2, r2, weight, y, h, rstd, x2.stride(0), n, eps,
                               BLOCK_N=block, FP64=(x.dtype == torch.float64), num_warps=warps)
    return y.view(x.shape), h.view(x.shape), rstd


def add_rmsnorm_bwd_impl(dy, dh_out, h, weight, rstd):
    n = h.shape[-1]
    h2 = h.reshape(-1, n)
    dy2 = dy.reshape(-1, n).contiguous()                 # incoming grads may be non-contiguous
    dho2 = dh_out.reshape(-1, n).contiguous() if dh_out is not None else dy2
    m = h2.shape[0]
    dh = torch.empty_like(h2)
    acc = _rstd_dtype(h.dtype)
    if m == 0:
        return dh.view(h.shape), torch.zeros_like(weight)
    block, warps = launch_config(n)
    sms = torch.cuda.get_device_properties(h.device).multi_processor_count
    n_prog = min(m, 4 * sms)                             # a few programs per SM, many rows each
    rows_per_prog = triton.cdiv(m, n_prog)
    n_prog = triton.cdiv(m, rows_per_prog)
    dw_part = torch.empty((n_prog, n), device=h.device, dtype=acc)
    _add_rmsnorm_bwd[(n_prog,)](dy2, dho2, h2, weight, rstd, dh, dw_part, h2.stride(0), n, m,
                                rows_per_prog, HAS_DHO=dh_out is not None, BLOCK_N=block,
                                FP64=(h.dtype == torch.float64), num_warps=warps)
    dw = dw_part.sum(0).to(weight.dtype)                 # fixed order: deterministic
    return dh.view(h.shape), dw


# ----------------------------------------------------------------------------- 1) torch.library custom op
@torch.library.custom_op("t10::add_rmsnorm", mutates_args=())
def add_rmsnorm(x: torch.Tensor, residual: torch.Tensor, weight: torch.Tensor,
                eps: float) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Returns (y, h, rstd). rstd is an auxiliary output, kept only for backward."""
    return add_rmsnorm_fwd_impl(x, residual, weight, eps)


@add_rmsnorm.register_fake
def _(x, residual, weight, eps):
    # shapes and dtypes only: never read data, never sync, never launch kernels
    m = x.numel() // x.shape[-1]
    return torch.empty_like(x), torch.empty_like(x), x.new_empty((m,), dtype=_rstd_dtype(x.dtype))


@torch.library.custom_op("t10::add_rmsnorm_bwd", mutates_args=())
def add_rmsnorm_bwd(dy: torch.Tensor, dh_out: Optional[torch.Tensor], h: torch.Tensor,
                    weight: torch.Tensor, rstd: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    return add_rmsnorm_bwd_impl(dy, dh_out, h, weight, rstd)


@add_rmsnorm_bwd.register_fake
def _(dy, dh_out, h, weight, rstd):
    return torch.empty_like(h), torch.empty_like(weight)


def _setup_context(ctx, inputs, output):
    _x, _residual, weight, _eps = inputs
    _y, h, rstd = output
    ctx.save_for_backward(h, weight, rstd)   # NOT x, residual or y: h replaces both inputs; rstd is 4 B/row
    ctx.mark_non_differentiable(rstd)        # an auxiliary output, never differentiated
    ctx.set_materialize_grads(False)         # unused output grads arrive as None, not zero-filled tensors


def _backward(ctx, dy, dh_out, _drstd):
    h, weight, rstd = ctx.saved_tensors
    if dy is None:                           # only h was used downstream
        dy = torch.zeros_like(h)
    dh, dw = add_rmsnorm_bwd(dy, dh_out, h, weight, rstd)
    return dh, dh, dw, None                  # x and residual get the same gradient (like aten add)


add_rmsnorm.register_autograd(_backward, setup_context=_setup_context)


# ----------------------------------------------------------------------------- 2) torch.autograd.Function
class AddRMSNormFn(torch.autograd.Function):
    """Same kernels, classic API. Fine in eager; under torch.compile prefer the custom op above."""

    @staticmethod
    def forward(x, residual, weight, eps):
        return add_rmsnorm_fwd_impl(x, residual, weight, eps)

    @staticmethod
    def setup_context(ctx, inputs, output):
        _setup_context(ctx, inputs, output)

    @staticmethod
    @once_differentiable                     # our backward is not itself differentiable
    def backward(ctx, dy, dh_out, _drstd):
        h, weight, rstd = ctx.saved_tensors
        if dy is None:
            dy = torch.zeros_like(h)
        dh, dw = add_rmsnorm_bwd_impl(dy, dh_out, h, weight, rstd)
        return dh, dh, dw, None


# ----------------------------------------------------------------------------- reference (any device, any dtype)
def add_rmsnorm_ref(x, residual, weight, eps=1e-6, compute_dtype=None):
    """Unfused PyTorch reference with the SAME rounding points as the kernel: h is rounded to x.dtype,
    everything after that runs in compute_dtype (default fp32, or fp64 for float64 inputs)."""
    h = x + residual
    cd = compute_dtype or (torch.float64 if x.dtype == torch.float64 else torch.float32)
    hf = h.to(cd)
    rstd = torch.rsqrt(hf.pow(2).mean(-1, keepdim=True) + eps)
    y = (hf * rstd * weight.to(cd)).to(x.dtype)
    return y, h


def rmsnorm_eager_hf(x, weight, eps=1e-6):
    """How many model files write it (HF LlamaRMSNorm style): 6 separate kernels in eager mode."""
    xf = x.to(torch.float32)
    var = xf.pow(2).mean(-1, keepdim=True)
    return weight * (xf * torch.rsqrt(var + eps)).to(x.dtype)
