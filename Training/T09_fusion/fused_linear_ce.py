"""Chunked ("fused") LM head + cross-entropy with a custom autograd backward (Lesson 09, R9).

The naive loss materialises the full [T, V] logits (and a same-size fp32 copy, the saved log-softmax and the
gradient). At Kolibri-1's 49,152 tokens x 128,000 vocabulary that is 12.6 GB of bf16 logits per micro-step,
25.2 GB in fp32, plus the gradient. These functions never create more than one [chunk_t, chunk_v] block.

Two variants of the same math:

* ``LinearCrossEntropy`` (recompute, Cut-Cross-Entropy style). The forward walks over token chunks and, inside each,
  over vocabulary blocks, keeping a running max ``m`` and running sum ``s`` (online log-sum-exp). It saves only
  h, W, labels and one fp32 LSE per token. The backward recomputes each logit block, turns it into
  softmax - onehot, and accumulates dh and dW. Cost: one extra logits GEMM (4 GEMMs instead of 3).
* ``LinearCrossEntropyGradInForward`` (Liger FLCE style). Full-vocabulary rows per token chunk; the gradients are
  computed during the forward and stored; the backward only multiplies them by grad_output. 3 GEMMs, but it does
  the gradient work even if no backward follows, and it holds dW from the forward onwards.

Math, per valid token t with logits z = h_t W^T and label y_t:
    loss_t = LSE(z) - z[y_t]  (+ z_loss * LSE(z)^2)
    d loss_t / d z = softmax(z) * (1 + 2 * z_loss * LSE) - onehot(y_t)
    dh_t = (d loss_t/d z) @ W        dW += (d loss_t/d z)^T h_t
The mean is over valid tokens (labels != ignore_index), like F.cross_entropy.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F

IGNORE_INDEX = -100


def _acc_dtype(dtype: torch.dtype) -> torch.dtype:
    """Accumulate in fp32 (or fp64 when the inputs are fp64, so gradcheck works)."""
    return torch.promote_types(dtype, torch.float32)


def naive_linear_ce(h, W, labels, ignore_index=IGNORE_INDEX, z_loss=0.0):
    """Reference: what eager model code does. Materialises [T, V] logits, upcasts them, then cross-entropy."""
    logits = (h @ W.t()).to(_acc_dtype(h.dtype))
    loss = F.cross_entropy(logits, labels, ignore_index=ignore_index)
    if z_loss:
        valid = labels != ignore_index
        lse = torch.logsumexp(logits, dim=-1)
        loss = loss + z_loss * (lse.square() * valid).sum() / valid.sum().clamp(min=1)
    return loss


class LinearCrossEntropy(torch.autograd.Function):
    """Recompute variant: saves h, W, labels and the per-token LSE only."""

    @staticmethod
    def forward(ctx, h, W, labels, chunk_t, chunk_v, ignore_index, z_loss):
        T, V = h.shape[0], W.shape[0]
        cv = chunk_v or V
        acc = _acc_dtype(h.dtype)
        valid = labels != ignore_index
        n = valid.sum().clamp(min=1)                     # stays on the GPU: no host sync
        lse = torch.empty(T, device=h.device, dtype=acc)
        tgt = torch.zeros(T, device=h.device, dtype=acc)
        for t0 in range(0, T, chunk_t):
            hc, yc = h[t0:t0 + chunk_t], labels[t0:t0 + chunk_t]
            m = torch.full((hc.shape[0],), float("-inf"), device=h.device, dtype=acc)
            s = torch.zeros_like(m)
            for v0 in range(0, V, cv):
                z = (hc @ W[v0:v0 + cv].t()).to(acc)      # the only logits that ever exist: [chunk_t, chunk_v]
                hit = (yc >= v0) & (yc < v0 + z.shape[1])  # is this token's label in this block?
                col = (yc - v0).clamp(0, z.shape[1] - 1)
                tgt[t0:t0 + chunk_t] += torch.where(hit, z.gather(1, col[:, None]).squeeze(1), 0.0)
                m_new = torch.maximum(m, z.amax(dim=1))   # running max, then rescale the running sum
                s = s * torch.exp(m - m_new) + z.sub_(m_new[:, None]).exp_().sum(dim=1)
                m = m_new
            lse[t0:t0 + chunk_t] = m + torch.log(s)
        per_tok = (lse - tgt + z_loss * lse.square()) * valid
        ctx.save_for_backward(h, W, labels, lse, n)
        ctx.cfg = (chunk_t, cv, ignore_index, z_loss)
        return per_tok.sum() / n

    @staticmethod
    def backward(ctx, gout):
        h, W, labels, lse, n = ctx.saved_tensors
        chunk_t, cv, ignore_index, z_loss = ctx.cfg
        T, V = h.shape[0], W.shape[0]
        acc = _acc_dtype(h.dtype)
        need_h, need_W = ctx.needs_input_grad[0], ctx.needs_input_grad[1]
        dh = torch.empty_like(h) if need_h else None
        dW = torch.zeros(W.shape, device=W.device, dtype=acc) if need_W else None
        scale = gout.to(acc) / n                          # d(mean)/d(per-token loss), times grad_output
        for t0 in range(0, T, chunk_t):
            hc, yc, lc = h[t0:t0 + chunk_t], labels[t0:t0 + chunk_t], lse[t0:t0 + chunk_t]
            w_tok = scale * (yc != ignore_index)          # 0 for ignored tokens
            coef = w_tok * (1 + 2 * z_loss * lc)          # multiplies softmax
            dhc = torch.zeros(hc.shape, device=h.device, dtype=acc) if need_h else None
            for v0 in range(0, V, cv):
                Wb = W[v0:v0 + cv]
                z = (hc @ Wb.t()).to(acc)                 # recompute the block (no stored logits)
                g = z.sub_(lc[:, None]).exp_().mul_(coef[:, None])    # softmax block (in place), scaled
                hit = (yc >= v0) & (yc < v0 + z.shape[1])
                col = (yc - v0).clamp(0, z.shape[1] - 1)
                g.scatter_add_(1, col[:, None], (-w_tok * hit)[:, None])  # minus onehot (0 if not here)
                g = g.to(h.dtype)                         # GEMM inputs in the model dtype, like autograd
                if need_h:
                    dhc += g @ Wb
                if need_W:
                    dW[v0:v0 + cv] += g.t() @ hc
            if need_h:
                dh[t0:t0 + chunk_t] = dhc
        return dh, (dW.to(W.dtype) if need_W else None), None, None, None, None, None


class LinearCrossEntropyGradInForward(torch.autograd.Function):
    """Liger-FLCE-style variant: full-vocabulary rows per token chunk; gradients computed in the forward."""

    @staticmethod
    def forward(ctx, h, W, labels, chunk_t, ignore_index, z_loss):
        T = h.shape[0]
        acc = _acc_dtype(h.dtype)
        valid = labels != ignore_index
        n = valid.sum().clamp(min=1)
        loss = torch.zeros((), device=h.device, dtype=acc)
        dh = torch.empty_like(h)
        dW = torch.zeros(W.shape, device=W.device, dtype=acc)
        for t0 in range(0, T, chunk_t):
            hc, yc = h[t0:t0 + chunk_t], labels[t0:t0 + chunk_t]
            vc = (yc != ignore_index)
            z = (hc @ W.t()).to(acc)                      # [chunk_t, V]
            lse = torch.logsumexp(z, dim=1)
            col = yc.clamp(min=0)
            loss += ((lse - z.gather(1, col[:, None]).squeeze(1) + z_loss * lse.square()) * vc).sum()
            g = z.sub_(lse[:, None]).exp_().mul_(((1 + 2 * z_loss * lse) * vc)[:, None])   # softmax, in place
            g.scatter_add_(1, col[:, None], -vc.to(acc)[:, None])
            g = g.div_(n).to(h.dtype)
            dh[t0:t0 + chunk_t] = g @ W                   # gradient work happens in the FORWARD
            dW += g.t() @ hc
        ctx.save_for_backward(dh, dW.to(W.dtype))
        return loss / n

    @staticmethod
    def backward(ctx, gout):
        dh, dW = ctx.saved_tensors
        return dh * gout.to(dh.dtype), dW * gout.to(dW.dtype), None, None, None, None


def linear_cross_entropy(h, W, labels, chunk_t=1024, chunk_v=None, ignore_index=IGNORE_INDEX, z_loss=0.0,
                         grad_in_forward=False):
    """Mean cross-entropy of softmax(h @ W^T) against labels without materialising the logits.

    h: [T, H] hidden states (bf16/fp32), W: [V, H] LM-head weight, labels: [T] int64.
    chunk_t tokens per chunk; chunk_v vocabulary entries per block (None = whole rows; recompute variant only).
    """
    if grad_in_forward:
        return LinearCrossEntropyGradInForward.apply(h, W, labels, chunk_t, ignore_index, z_loss)
    return LinearCrossEntropy.apply(h, W, labels, chunk_t, chunk_v, ignore_index, z_loss)


def liger_chunk_size(T: int, V: int, H: int) -> int:
    """Liger's rule: 2^ceil(log2(ceil(T / ceil(V/H)))), so one chunk of logits ~ the size of the hidden states."""
    import math
    inc = math.ceil(V / H)
    return 2 ** math.ceil(math.log2(math.ceil(T / inc)))


if __name__ == "__main__":
    torch.manual_seed(0)
    T, H, V = 512, 64, 1000
    h = torch.randn(T, H, requires_grad=True)
    W = (torch.randn(V, H) * 0.1).requires_grad_()
    y = torch.randint(0, V, (T,))
    y[::7] = IGNORE_INDEX
    ref = naive_linear_ce(h, W, y)
    gh, gW = torch.autograd.grad(ref, (h, W))
    for kw in ({}, {"chunk_v": 128}, {"grad_in_forward": True}):
        out = linear_cross_entropy(h, W, y, chunk_t=96, **kw)
        dh, dW = torch.autograd.grad(out, (h, W))
        print(f"{str(kw):26s} loss {out.item():.6f} (naive {ref.item():.6f})  "
              f"max|dh-ref| {(dh - gh).abs().max():.1e}  max|dW-ref| {(dW - gW).abs().max():.1e}")
    print("Liger chunk size for Kolibri (T=49,152, V=128,000, H=2,560):", liger_chunk_size(49152, 128000, 2560))
