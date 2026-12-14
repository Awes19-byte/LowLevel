"""Row softmax in Triton, two designs.

1) softmax_rowblock: one program per row, the WHOLE row in registers (BLOCK = next_power_of_2(N)).
   One HBM read, one HBM write: the minimum. Works while the row fits in registers (N up to ~8-16k).
2) softmax_online:   one program per row, the row streamed in chunks of BLOCK with an online
   (running max, running sum) pass, then a second pass that writes. Two reads + one write, but works for
   any N, e.g. a 128k-vocabulary logit row, without spilling registers.

Both subtract the row max first (exp never overflows) and accumulate in fp32.
NaN/inf semantics match torch.softmax: a NaN anywhere in a row makes that whole row NaN, and a row that is
entirely -inf gives NaN (0/0), exactly like PyTorch.
"""
import torch
import triton
import triton.language as tl

MAX_ROWBLOCK = 16384          # above this, the one-block design starts to spill registers


@triton.jit
def _softmax_rowblock(X, Y, stride, N, BLOCK: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    cols = tl.arange(0, BLOCK)
    mask = cols < N
    x = tl.load(X + row * stride + cols, mask=mask, other=-float("inf")).to(tl.float32)
    x = x - tl.max(x, axis=0)                 # masked lanes are -inf -> exp(-inf) = 0: they add nothing
    e = tl.exp(x)
    tl.store(Y + row * stride + cols, (e / tl.sum(e, axis=0)).to(Y.dtype.element_ty), mask=mask)


@triton.jit
def _softmax_online(X, Y, stride, N, BLOCK: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    xr = X + row * stride
    yr = Y + row * stride
    m = tl.full([BLOCK], -float("inf"), tl.float32)     # per-lane running max
    s = tl.zeros([BLOCK], tl.float32)                   # per-lane running sum of exp(x - m)
    for start in range(0, N, BLOCK):
        cols = start + tl.arange(0, BLOCK)
        x = tl.load(xr + cols, mask=cols < N, other=-float("inf")).to(tl.float32)
        # tl.maximum drops NaN by default; without propagate_nan the 'dead' guard below would swallow a NaN
        m_new = tl.maximum(m, x, propagate_nan=tl.PropagateNan.ALL)
        dead = m_new == -float("inf")                   # lane has seen only -inf so far: avoid exp(-inf+inf)=NaN
        s = tl.where(dead, 0.0, s * tl.exp(m - m_new) + tl.exp(x - m_new))
        m = m_new
    m_row = tl.max(m, axis=0)
    s_row = tl.sum(tl.where(m == -float("inf"), 0.0, s * tl.exp(m - m_row)), axis=0)
    for start in range(0, N, BLOCK):                    # second pass: normalise and write
        cols = start + tl.arange(0, BLOCK)
        mask = cols < N
        x = tl.load(xr + cols, mask=mask, other=-float("inf")).to(tl.float32)
        tl.store(yr + cols, (tl.exp(x - m_row) / s_row).to(Y.dtype.element_ty), mask=mask)


def _rows(x):
    n = x.shape[-1]
    return x.reshape(-1, n).contiguous(), n


def softmax_rowblock(x: torch.Tensor) -> torch.Tensor:
    x2, n = _rows(x)
    y = torch.empty_like(x2)
    if x2.shape[0]:
        block = triton.next_power_of_2(n)
        warps = min(max(block // 256, 1), 16)
        _softmax_rowblock[(x2.shape[0],)](x2, y, x2.stride(0), n, BLOCK=block, num_warps=warps)
    return y.view(x.shape)


def softmax_online(x: torch.Tensor, block: int = 4096) -> torch.Tensor:
    x2, n = _rows(x)
    y = torch.empty_like(x2)
    if x2.shape[0]:
        block = min(block, triton.next_power_of_2(n))
        _softmax_online[(x2.shape[0],)](x2, y, x2.stride(0), n, BLOCK=block, num_warps=8)
    return y.view(x.shape)


def softmax(x: torch.Tensor) -> torch.Tensor:
    """Dispatch on row length, like production libraries do."""
    return softmax_rowblock(x) if x.shape[-1] <= MAX_ROWBLOCK else softmax_online(x)
