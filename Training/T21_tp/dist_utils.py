"""Start N CPU processes with the gloo backend and collect one small result dict per rank.

The same code runs on GPUs with NCCL (move tensors to cuda and call torch.cuda.set_device(rank)),
but the tests use CPU + gloo so they run on any laptop.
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


def _entry(rank, world, port, timeout_s, fn, args, queue):
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    torch.set_num_threads(1)                    # several processes share the CPU
    dist.init_process_group("gloo", rank=rank, world_size=world,
                            timeout=datetime.timedelta(seconds=timeout_s))
    try:
        queue.put((rank, fn(rank, world, *args)))   # results must be small and picklable (floats, ints, str)
    finally:
        dist.destroy_process_group()


def launch(fn, world, *args, timeout_s=90):
    """Run fn(rank, world, *args) on `world` processes; returns {rank: result}. Raises if any rank fails."""
    queue = mp.get_context("spawn").SimpleQueue()
    mp.spawn(_entry, args=(world, free_port(), timeout_s, fn, args, queue), nprocs=world, join=True)
    out = {}
    while not queue.empty():
        rank, res = queue.get()
        out[rank] = res
    return out
