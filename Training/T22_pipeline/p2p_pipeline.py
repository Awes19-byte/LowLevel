"""A real 1F1B pipeline over torch.distributed point-to-point (Lesson 22, drill F18).

p CPU processes (gloo) each own one stage of a small MLP. They run the Megatron / PyTorch 1F1B loop:
warm-up forwards, then steady-state pairs that send an activation forward while receiving a gradient
back, then a drain of backwards. Gradients are checked against a one-process reference.

The steady state is where hand-written P2P deadlocks. Stage s calls "send my output to s+1, then
receive a gradient from s+1"; at the same moment stage s+1 calls "send a gradient to s, then receive
an activation from s". With blocking sends both wait forever. Three exchange modes:

  naive    blocking send, then blocking recv          -> deadlocks (caught by a short timeout)
  evenodd  blocking, but in Megatron's even/odd order -> works
  batched  isend + irecv posted together via dist.batch_isend_irecv (NCCL: one group) -> works

    python p2p_pipeline.py --p 3 --m 6 --mode batched
    python p2p_pipeline.py --p 2 --m 4 --mode naive        # hangs for 3 s, then reports the deadlock
"""
from __future__ import annotations

import argparse
import datetime
import os
import socket
from collections import deque

import torch
import torch.distributed as dist
import torch.multiprocessing as mp

H, B_MB, LAYERS_PER_STAGE = 16, 4, 2      # hidden size, micro-batch rows, Linear+Tanh blocks per stage


def build_model(p):
    torch.manual_seed(0)                   # every rank builds the SAME full model, then keeps its slice
    return [torch.nn.Sequential(*[m for _ in range(LAYERS_PER_STAGE)
                                  for m in (torch.nn.Linear(H, H), torch.nn.Tanh())]) for _ in range(p)]


def make_data(m):
    g = torch.Generator().manual_seed(1)
    return torch.randn(m * B_MB, H, generator=g), torch.randn(m * B_MB, H, generator=g)


# ----------------------------------------------------------------------------- P2P exchange
class P2P:
    """send_forward / recv_forward / send_backward / recv_backward and the two combined steady-state
    calls, in the style of megatron/core/pipeline_parallel/p2p_communication.py."""

    def __init__(self, mode):
        self.mode, self.s, self.p = mode, dist.get_rank(), dist.get_world_size()

    def _exchange(self, send_next=None, recv_prev=False, send_prev=None, recv_next=False):
        s, shape = self.s, (B_MB, H)
        bufs = {"prev": torch.empty(shape) if recv_prev else None,
                "next": torch.empty(shape) if recv_next else None}
        ops = []                                   # (kind, tensor, peer) in posting order
        if send_next is not None: ops.append(("send", send_next, s + 1))
        if recv_prev: ops.append(("recv", bufs["prev"], s - 1))
        if send_prev is not None: ops.append(("send", send_prev, s - 1))
        if recv_next: ops.append(("recv", bufs["next"], s + 1))
        if not ops:                                # first/last stage: nothing to exchange on one side
            return bufs["prev"], bufs["next"]
        if self.mode == "batched":                 # post everything, then wait: no ordering hazard
            reqs = dist.batch_isend_irecv([dist.P2POp(dist.isend if k == "send" else dist.irecv, t, peer)
                                           for k, t, peer in ops])
            for r in reqs:
                r.wait()
        else:
            if self.mode == "evenodd" and s % 2 == 1:
                # Megatron _p2p_ops: even ranks post send-next, recv-prev, send-prev, recv-next;
                # odd ranks post recv-prev, send-next, recv-next, send-prev
                rank_of = {("recv", s - 1): 0, ("send", s + 1): 1, ("recv", s + 1): 2, ("send", s - 1): 3}
                ops.sort(key=lambda o: rank_of[(o[0], o[2])])
            elif self.mode == "naive":             # what people write first: all sends, then all receives
                ops.sort(key=lambda o: o[0] != "send")
            for k, t, peer in ops:                 # blocking calls, one after the other
                (dist.send if k == "send" else dist.recv)(t, peer)
        return bufs["prev"], bufs["next"]

    # single-direction calls (warm-up and drain)
    def recv_forward(self):          return self._exchange(recv_prev=self.s > 0)[0]
    def send_forward(self, y):       self._exchange(send_next=y if self.s < self.p - 1 else None)
    def recv_backward(self):         return self._exchange(recv_next=self.s < self.p - 1)[1]
    def send_backward(self, dx):     self._exchange(send_prev=dx if self.s > 0 else None)

    # combined steady-state calls
    def send_forward_recv_backward(self, y):
        last = self.s == self.p - 1
        return self._exchange(send_next=None if last else y, recv_next=not last)[1]

    def send_backward_recv_forward(self, dx):
        first = self.s == 0
        return self._exchange(send_prev=None if first else dx, recv_prev=not first)[0]


# ----------------------------------------------------------------------------- the 1F1B loop
def run_1f1b(stage, p2p, m, xs, ys):
    """One training step of 1F1B on this rank. Returns this stage's parameter gradients."""
    s, p = p2p.s, p2p.p
    warm, saved = min(p - s - 1, m), deque()      # saved = (input, output) of in-flight micro-batches

    def forward(i, x):
        x = xs[i] if s == 0 else x.requires_grad_()
        y = stage(x)
        if s == p - 1:                             # last stage: loss of this micro-batch, scaled by 1/m
            y = torch.nn.functional.mse_loss(y, ys[i]) / m
        saved.append((x, y))
        return y

    def backward(dy):
        x, y = saved.popleft()
        y.backward() if s == p - 1 else y.backward(dy)
        return x.grad if s > 0 else None

    for i in range(warm):                          # warm-up: forwards only
        y = forward(i, p2p.recv_forward())
        p2p.send_forward(y.detach())
    x = p2p.recv_forward() if m > warm else None
    for k in range(m - warm):                      # steady state: one forward, one backward
        y = forward(warm + k, x)
        dy = p2p.send_forward_recv_backward(y.detach())
        dx = backward(dy)
        if k == m - warm - 1:
            p2p.send_backward(dx); x = None
        else:
            x = p2p.send_backward_recv_forward(dx)
    for _ in range(warm):                          # drain: backwards only
        p2p.send_backward(backward(p2p.recv_backward()))
    return [q.grad for q in stage.parameters()]


def reference_grads(p, m, s):
    """Full model, full batch, one process: the gradients the pipeline must reproduce."""
    model = torch.nn.Sequential(*build_model(p))
    xs, ys = make_data(m)
    torch.nn.functional.mse_loss(model(xs), ys).backward()
    return [q.grad for q in model[s].parameters()]


# ----------------------------------------------------------------------------- launcher
def _free_port():
    with socket.socket() as k:
        k.bind(("127.0.0.1", 0))
        return k.getsockname()[1]


def _worker(rank, p, m, mode, port, timeout_s):
    os.environ.update(MASTER_ADDR="127.0.0.1", MASTER_PORT=str(port))
    torch.set_num_threads(1)
    dist.init_process_group("gloo", rank=rank, world_size=p, timeout=datetime.timedelta(seconds=timeout_s))
    stage = build_model(p)[rank]
    xs, ys = (t.split(B_MB) for t in make_data(m))
    try:
        grads = run_1f1b(stage, P2P(mode), m, list(xs), list(ys))
    except RuntimeError as e:                      # gloo timeout = the deadlock we wanted to show
        print(f"[{mode}] stage {rank}: stuck, timed out after {timeout_s} s ({type(e).__name__}: {str(e)[:300]})", flush=True)
        os._exit(0 if mode == "naive" else 1)      # a timed-out gloo group cannot be torn down cleanly
    ref = reference_grads(p, m, rank)
    err = max((g - r).abs().max().item() for g, r in zip(grads, ref))
    print(f"[{mode}] stage {rank}: max |grad - reference| = {err:.2e}", flush=True)
    ok = err < 1e-6 and mode != "naive"            # naive must NOT finish
    dist.barrier()
    dist.destroy_process_group()
    os._exit(0 if ok else 1)


def launch(p, m, mode, timeout_s=None):
    timeout_s = timeout_s or (3 if mode == "naive" else 30)
    mp.spawn(_worker, args=(p, m, mode, _free_port(), timeout_s), nprocs=p, join=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--p", type=int, default=3)
    ap.add_argument("--m", type=int, default=6)
    ap.add_argument("--mode", default="batched", choices=["naive", "evenodd", "batched"])
    a = ap.parse_args()
    launch(a.p, a.m, a.mode)
