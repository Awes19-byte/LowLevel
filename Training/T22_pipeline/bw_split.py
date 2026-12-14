"""Zero-bubble's key trick on one layer: split the backward into B (input-grad) and W (weight-grad).

For y = x @ W.T + b:   dx = dy @ W        (B: the previous stage is waiting for this, do it now)
                       dW = dy.T @ x      (W: only the optimizer needs this, do it whenever a GPU idles)
                       db = dy.sum(0)
B and W are independent matmuls, so W can be moved later in the schedule as long as x and dy are kept.

    python bw_split.py
"""
import torch


def backward_input(y, x, dy):
    """B pass: gradient w.r.t. the stage input only. Keep the graph alive for the later W pass."""
    (dx,) = torch.autograd.grad(y, x, dy, retain_graph=True)
    return dx


def backward_weight(y, params, dy):
    """W pass: gradient w.r.t. the parameters only (frees the graph)."""
    return torch.autograd.grad(y, params, dy)


def demo(seed=0):
    torch.manual_seed(seed)
    lin = torch.nn.Linear(8, 4)
    x = torch.randn(5, 8, requires_grad=True)
    dy = torch.randn(5, 4)
    y = lin(x)
    dx = backward_input(y, x, dy)                         # B now ...
    dW, db = backward_weight(y, list(lin.parameters()), dy)   # ... W later
    manual = (dy @ lin.weight, dy.T @ x.detach(), dy.sum(0))
    return (dx, dW, db), manual


if __name__ == "__main__":
    (dx, dW, db), (mdx, mdW, mdb) = demo()
    print("dx matches dy @ W   :", torch.allclose(dx, mdx))
    print("dW matches dy.T @ x :", torch.allclose(dW, mdW))
    print("db matches sum(dy)  :", torch.allclose(db, mdb))
