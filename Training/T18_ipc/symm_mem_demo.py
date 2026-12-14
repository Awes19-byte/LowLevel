"""PyTorch SymmetricMemory: the API, run for real at world size 1, plus a multi-GPU sketch.

`run_world1()` RUNS on one GPU (CUDA backend, torch 2.13): allocate from the symmetric pool, rendezvous
(the collective step where ranks exchange IPC handles), inspect the handle, call the custom collectives.
With one rank there are no peers, so it checks API and semantics only -- no NVLink speedups.

`multi_gpu_sketch()` is a SKETCH, NOT RUN here: it needs >= 2 NVLink-connected GPUs (and NVSHMEM for
all_to_all_vdev). Op schemas were checked against torch 2.13 (`torch.ops.symm_mem.*._schemas`).
Run:  python symm_mem_demo.py
"""
import os
import socket

import numpy  # noqa: F401  (import before torch: avoids an MKL/libgomp clash in spawned children)
import torch
import torch.distributed as dist
import torch.distributed._symmetric_memory as symm_mem


def free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def run_world1(port=None):
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port or free_port())
    torch.cuda.set_device(0)
    dist.init_process_group("nccl", rank=0, world_size=1, device_id=torch.device("cuda", 0))
    try:
        group = dist.group.WORLD
        t = symm_mem.empty(4096, device="cuda")           # from the symmetric memory pool
        t.fill_(1.0)
        hdl = symm_mem.rendezvous(t, group)               # collective: exchange handles, map peers' buffers
        out = dict(backend=symm_mem.get_backend(torch.device("cuda", 0)), rank=hdl.rank,
                   world=hdl.world_size, n_ptrs=len(hdl.buffer_ptrs), own_ptr_is_t=hdl.buffer_ptrs[0] == t.data_ptr(),
                   signal_pad_bytes=hdl.signal_pad_size, is_symm=symm_mem.is_symm_mem_tensor(t))
        peer0 = hdl.get_buffer(0, (4096,), torch.float32)  # "peer" 0 is me: the same bytes
        out["peer_view_aliases"] = peer0.data_ptr() == t.data_ptr()
        r = torch.ops.symm_mem.one_shot_all_reduce(t, "sum", group.group_name)
        out["one_shot_ok"] = bool(torch.equal(r, t))      # sum over 1 rank = identity
        a = torch.randn(256, 64, device="cuda")
        b = torch.randn(64, 32, device="cuda")
        ag, (y,) = torch.ops.symm_mem.fused_all_gather_matmul(a, [b], 0, group.group_name)
        out["fused_ag_mm_ok"] = bool(torch.allclose(y, a @ b, atol=1e-3, rtol=1e-3))
        torch.cuda.synchronize()
        return out
    finally:
        dist.destroy_process_group()


def multi_gpu_sketch():  # pragma: no cover - SKETCH, needs >= 2 NVLink GPUs; launch with torchrun
    """SKETCH (not run): what the same API buys you with real peers on an NVLink node."""
    rank = int(os.environ["RANK"])
    torch.cuda.set_device(rank)
    dist.init_process_group("nccl", device_id=torch.device("cuda", rank))
    group = dist.group.WORLD
    buf = symm_mem.empty(1 << 20, dtype=torch.bfloat16, device="cuda")
    hdl = symm_mem.rendezvous(buf, group)
    # 1) Direct load/store into a peer's buffer over NVLink (no NCCL kernel, no proxy):
    right = hdl.get_buffer((rank + 1) % hdl.world_size, buf.shape, buf.dtype)
    right.copy_(buf)                                     # a copy kernel or the copy engine writes over NVLink
    hdl.barrier()                                        # signal-pad based barrier among the ranks
    # 2) Latency-optimal small all-reduce: every GPU reads all peers once (1 step instead of 2(P-1)).
    y = torch.ops.symm_mem.one_shot_all_reduce(buf, "sum", group.group_name)
    # 3) Async TP building block: all-gather pipelined with the matmul, shard by shard (Lesson 21).
    # ag, (out,) = torch.ops.symm_mem.fused_all_gather_matmul(x_shard, [w], 0, group.group_name)
    # 4) NVSHMEM backend: MoE token exchange whose split sizes stay on the GPU (no host sync):
    # symm_mem.set_backend("NVSHMEM")  (before allocating)
    # torch.ops.symm_mem.all_to_all_vdev(inp, out, in_splits, out_splits_offsets, group.group_name)
    return y


if __name__ == "__main__":
    for k, v in run_world1().items():
        print(f"{k:>18}: {v}")
