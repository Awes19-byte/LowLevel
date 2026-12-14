"""Fused SwiGLU activation h = silu(g) * u as a compiler-VISIBLE op: torch.library.triton_op + wrap_triton.

Forward reads g and u and writes h (3 tensor passes instead of 5 for eager F.silu(g) * u).
Backward recomputes sigmoid(g) instead of loading a saved silu(g):
    s = sigmoid(g), silu = g * s
    du = dh * silu
    dg = dh * u * (s + silu * (1 - s))
Only (g, u) are saved for backward. The forward kernel is autotuned over BLOCK and num_warps;
torch.compile supports only the configs/key/restore_value/reset_to_zero arguments of triton.autotune.
"""
from typing import Tuple

import torch
import triton
import triton.language as tl
from torch.library import triton_op, wrap_triton


@triton.autotune(
    configs=[triton.Config({"BLOCK": 1024}, num_warps=4),
             triton.Config({"BLOCK": 2048}, num_warps=8),
             triton.Config({"BLOCK": 4096}, num_warps=8)],
    key=["n"],                                   # re-tunes for every new n: bucket n in production
)
@triton.jit
def _swiglu_fwd(G, U, H, n, BLOCK: tl.constexpr):
    offs = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)   # flat 1-D grid
    m = offs < n                                                          # ragged tail of the last block
    g = tl.load(G + offs, mask=m, other=0.0).to(tl.float32)
    u = tl.load(U + offs, mask=m, other=0.0).to(tl.float32)
    tl.store(H + offs, (g * tl.sigmoid(g) * u).to(H.dtype.element_ty), mask=m)


@triton.jit
def _swiglu_bwd(G, U, DH, DG, DU, n, BLOCK: tl.constexpr):
    offs = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    m = offs < n
    g = tl.load(G + offs, mask=m, other=0.0).to(tl.float32)
    u = tl.load(U + offs, mask=m, other=0.0).to(tl.float32)
    dh = tl.load(DH + offs, mask=m, other=0.0).to(tl.float32)
    s = tl.sigmoid(g)                            # recomputed: cheaper than storing and re-reading silu(g)
    silu = g * s
    tl.store(DU + offs, (dh * silu).to(DU.dtype.element_ty), mask=m)
    tl.store(DG + offs, (dh * u * (s + silu * (1.0 - s))).to(DG.dtype.element_ty), mask=m)


@triton_op("t10::swiglu", mutates_args={})
def swiglu(g: torch.Tensor, u: torch.Tensor) -> torch.Tensor:
    g, u = g.contiguous(), u.contiguous()
    h = torch.empty_like(g)
    n = g.numel()
    if n:
        grid = lambda meta: (triton.cdiv(n, meta["BLOCK"]),)
        wrap_triton(_swiglu_fwd)[grid](g, u, h, n)
    return h


@triton_op("t10::swiglu_bwd", mutates_args={})
def swiglu_bwd(g: torch.Tensor, u: torch.Tensor, dh: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    dh = dh.contiguous()                          # gradient strides are not guaranteed
    dg, du = torch.empty_like(g), torch.empty_like(u)
    n = g.numel()
    if n:
        wrap_triton(_swiglu_bwd)[(triton.cdiv(n, 1024),)](g, u, dh, dg, du, n, BLOCK=1024, num_warps=4)
    return dg, du


def _setup_context(ctx, inputs, output):
    g, u = inputs
    ctx.save_for_backward(g, u)                   # the inputs are needed anyway; silu(g) is recomputed


def _backward(ctx, dh):
    g, u = ctx.saved_tensors
    return swiglu_bwd(g, u, dh)                   # a triton_op too, so the compiler can see it


swiglu.register_autograd(_backward, setup_context=_setup_context)


def swiglu_ref(g, u):
    return torch.nn.functional.silu(g) * u        # eager: 2 kernels, 5 tensor passes
