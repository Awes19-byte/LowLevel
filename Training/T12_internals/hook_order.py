"""hook_order.py - print the order in which every autograd and module hook fires.

A two-layer model gets one hook of every kind:
  module forward pre/post hooks, module full backward pre/post hooks, saved-tensor pack/unpack hooks,
  tensor hooks on each parameter, post-accumulate-grad hooks on each parameter, Node pre/post hooks
  on the loss's grad_fn, and an end-of-backward callback (queue_callback, what FSDP2's root uses).
It also records which thread ran each backward hook: on CUDA the autograd engine runs backward on
one worker thread per device, on CPU it runs on the calling thread.

MiniReducer shows the DDP idea with post-accumulate-grad hooks: parameters are packed into buckets
in reverse registration order, and a bucket is "ready" (DDP would launch its all-reduce) as soon as
the last of its gradients has been accumulated.

Usage:  python hook_order.py [--cuda] [--input-grad]
"""
from __future__ import annotations

import argparse
import threading

import torch
import torch.nn as nn


def build(device="cpu", seed=0):
    torch.manual_seed(seed)
    return nn.Sequential(nn.Linear(4, 4), nn.Linear(4, 1)).to(device)


def trace_hooks(device="cpu", input_requires_grad=False):
    """Runs one forward + backward and returns the ordered list of hook events (strings)."""
    ev: list[str] = []
    main = threading.get_ident()
    who = lambda: "main" if threading.get_ident() == main else "worker"   # noqa: E731
    m = build(device)
    for i, layer in enumerate(m):
        layer.register_forward_pre_hook(lambda mod, inp, i=i: ev.append(f"fwd_pre      L{i}"))
        layer.register_forward_hook(lambda mod, inp, out, i=i: ev.append(f"fwd_post     L{i}"))
        layer.register_full_backward_pre_hook(lambda mod, go, i=i: ev.append(f"mod_bwd_pre  L{i}"))
        layer.register_full_backward_hook(lambda mod, gi, go, i=i: ev.append(f"mod_bwd_post L{i}"))
        for n, p in layer.named_parameters():
            p.register_hook(lambda g, i=i, n=n: ev.append(f"tensor_hook  L{i}.{n} [{who()}]"))
            p.register_post_accumulate_grad_hook(
                lambda p, i=i, n=n: ev.append(f"post_acc     L{i}.{n} grad_ready={p.grad is not None}"))
    x = torch.randn(2, 4, device=device, requires_grad=input_requires_grad)

    def pack(t):
        ev.append(f"pack         {tuple(t.shape)}")
        return t

    def unpack(t):
        ev.append(f"unpack       {tuple(t.shape)}")
        return t

    with torch.autograd.graph.saved_tensors_hooks(pack, unpack):
        loss = m(x).sum()
    loss.grad_fn.register_prehook(lambda go: ev.append(f"node_pre     {type(loss.grad_fn).__name__}"))
    loss.grad_fn.register_hook(lambda gi, go: ev.append(f"node_post    {type(loss.grad_fn).__name__}"))
    ev.append("--- backward() ---")

    def first_hook(g):                                   # queue the end-of-backward callback from inside backward
        torch.autograd.Variable._execution_engine.queue_callback(lambda: ev.append(f"end_callback [{who()}]"))
        return g

    loss.register_hook(first_hook)
    loss.backward()
    return ev


class MiniReducer:
    """DDP's bucketing idea, built on post-accumulate-grad hooks (DDP itself uses a C++ post-hook on each
    parameter's AccumulateGrad node). Buckets are filled in REVERSE parameter order, because the last
    layers' gradients are produced first in backward."""

    def __init__(self, model: nn.Module, bucket_cap_bytes: int):
        self.events: list[str] = []
        self.buckets: list[list[str]] = []
        named = list(model.named_parameters())[::-1]
        cur, size = [], 0
        for n, p in named:
            nbytes = p.numel() * p.element_size()
            if cur and size + nbytes > bucket_cap_bytes:
                self.buckets.append(cur)
                cur, size = [], 0
            cur.append(n)
            size += nbytes
        if cur:
            self.buckets.append(cur)
        self.where = {n: b for b, names in enumerate(self.buckets) for n in names}
        self.pending = [len(b) for b in self.buckets]
        for n, p in named:
            p.register_post_accumulate_grad_hook(lambda p, n=n: self._ready(n))

    def _ready(self, name):
        b = self.where[name]
        self.events.append(f"grad {name}")
        self.pending[b] -= 1
        if self.pending[b] == 0:                        # DDP: launch the async all-reduce of bucket b here
            self.events.append(f"bucket {b} ready -> all-reduce {self.buckets[b]}")

    def reset(self):
        self.events.clear()
        self.pending = [len(b) for b in self.buckets]


def bucket_demo(n_layers=4, width=64, bucket_cap_bytes=40_000):
    torch.manual_seed(0)
    model = nn.Sequential(*[nn.Linear(width, width) for _ in range(n_layers)])
    red = MiniReducer(model, bucket_cap_bytes)
    model(torch.randn(8, width)).square().mean().backward()
    return red


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cuda", action="store_true")
    ap.add_argument("--input-grad", action="store_true", help="make the model input require grad")
    a = ap.parse_args()
    dev = "cuda" if a.cuda and torch.cuda.is_available() else "cpu"
    print(f"== hook order on {dev} (input requires grad: {a.input_grad}) ==")
    print("\n".join(trace_hooks(dev, a.input_grad)))
    red = bucket_demo()
    print("\n== MiniReducer: buckets of <= 40 kB, filled in reverse order ==")
    print("\n".join(red.events))


if __name__ == "__main__":
    import warnings
    warnings.filterwarnings("ignore", message="Full backward hook is firing")
    main()
