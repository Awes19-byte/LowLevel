"""Spawn a CPU process group (gloo) and run fn(rank, world, *args) on every rank."""
import os
import socket

import torch
import torch.distributed as dist
import torch.multiprocessing as mp


def free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _entry(rank, world, port, fn, args):
    os.environ["MASTER_ADDR"], os.environ["MASTER_PORT"] = "127.0.0.1", str(port)
    torch.set_num_threads(1)                      # be polite to other jobs on the machine
    dist.init_process_group("gloo", rank=rank, world_size=world)
    try:
        fn(rank, world, *args)
    finally:
        dist.destroy_process_group()


def run(fn, world=2, *args):
    """Exceptions raised on any rank fail the caller (mp.spawn re-raises them)."""
    mp.spawn(_entry, args=(world, free_port(), fn, args), nprocs=world, join=True)
