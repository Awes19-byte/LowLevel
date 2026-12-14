"""Shared helpers for the T16 hands-on: start N CPU processes (gloo) and do one deadlock-free ring step.

Everything here also works with the NCCL backend on GPUs (tensors on cuda, torch.cuda.set_device(rank)),
but the tests run on CPU with gloo so they work on any laptop.
"""
import datetime
import os
import socket

import torch
import torch.distributed as dist
import torch.multiprocessing as mp


def free_port() -> int:
    """Ask the OS for an unused TCP port (bind to port 0) so parallel test runs never collide."""
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _entry(rank, world, port, timeout_s, fn, args):
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    torch.manual_seed(1234 + rank)
    torch.set_num_threads(1)                       # N processes share the CPU; avoid oversubscription
    dist.init_process_group("gloo", rank=rank, world_size=world,
                            timeout=datetime.timedelta(seconds=timeout_s))
    try:
        fn(rank, world, *args)
    finally:
        dist.destroy_process_group()


def launch(fn, world, *args, timeout_s=60):
    """Run fn(rank, world, *args) in `world` processes; raises in the parent if any rank fails."""
    mp.spawn(_entry, args=(world, free_port(), timeout_s, fn, args), nprocs=world, join=True)


def neighbours():
    """(right, left): the rank I send to and the rank I receive from on the ring 0 -> 1 -> ... -> N-1 -> 0."""
    r, n = dist.get_rank(), dist.get_world_size()
    return (r + 1) % n, (r - 1) % n


def ring_exchange(send_buf, recv_buf):
    """Send right and receive left AT THE SAME TIME: both ops are posted before we wait."""
    r, n = dist.get_rank(), dist.get_world_size()
    ops = [dist.P2POp(dist.isend, send_buf, (r + 1) % n),
           dist.P2POp(dist.irecv, recv_buf, (r - 1) % n)]
    for req in dist.batch_isend_irecv(ops):    # NCCL: one ncclGroupStart/End
        req.wait()
    return send_buf.numel() * send_buf.element_size()
