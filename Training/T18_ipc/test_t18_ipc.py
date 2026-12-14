"""Tests for Lesson 18 hands-on: CUDA IPC (GPU), SymmetricMemory at world size 1 (GPU), toy NVSHMEM (CPU)."""
import multiprocessing as mp

import numpy as np
import pytest
import torch

import toy_shmem

gpu = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA GPU")


# ------------------------------------------------------------------------------------- CUDA IPC (GPU)
@gpu
def test_t18_torch_ipc_is_zero_copy_and_writable():
    import ipc_demo
    r = ipc_demo.share_with_torch(1 << 16, explicit=True)
    assert r["exitcode"] == 0
    assert r["seen_sum"] == r["expect_sum"]               # child reads the producer's data
    assert r["doubled"]                                   # child's in-place write is visible to the producer
    assert r["alloc_delta"] == 0                          # nothing was allocated (or copied) in the child
    assert r["handle_len"] == 66 and r["handle_tail"] == r["raw_handle"]   # 2-byte header + cudaIpcMemHandle
    assert r["storage_offset_in_segment"] == r["segment_offset"] > 0       # handle names the whole segment
    assert r["event_sync_required"]                       # an event orders the consumer after the producer


@gpu
def test_t18_queue_put_does_the_same():
    import ipc_demo
    r = ipc_demo.share_with_torch(1 << 12, explicit=False)
    assert r["exitcode"] == 0 and r["doubled"] and r["alloc_delta"] == 0


@gpu
def test_t18_raw_driver_ipc_roundtrip():
    import ipc_demo
    r = ipc_demo.share_raw(1 << 14)
    assert r["exitcode"] == 0
    assert r["seen_sum"] == r["expect_sum"] and r["now_all_four"]
    assert r["segment_offset"] > 0


@gpu
def test_t18_one_handle_per_segment():
    import ipc_demo
    a = torch.empty(1000, device="cuda")
    b = torch.empty(256, device="cuda")                   # same 2 MiB small-pool segment as a
    ha, sa, oa = ipc_demo.raw_ipc_handle(a)
    hb, sb, ob = ipc_demo.raw_ipc_handle(b)
    assert len(ha) == 64 and ha == hb and sa == sb and oa != ob


# ------------------------------------------------------------------------- SymmetricMemory (GPU, world 1)
def _symm_child(q):
    import symm_mem_demo
    q.put(symm_mem_demo.run_world1())


@gpu
def test_t18_symmetric_memory_world1():
    ctx = mp.get_context("spawn")
    q = ctx.Queue()
    p = ctx.Process(target=_symm_child, args=(q,))
    p.start()
    r = q.get(timeout=120)
    p.join(60)
    assert r["is_symm"] and r["n_ptrs"] == r["world"] == 1 and r["own_ptr_is_t"]
    assert r["signal_pad_bytes"] > 0 and r["peer_view_aliases"]
    assert r["one_shot_ok"] and r["fused_ag_mm_ok"]


# ------------------------------------------------------------------------------------ toy NVSHMEM (CPU)
@pytest.mark.parametrize("npes,topk", [(2, 2), (4, 4)])
def test_t18_toy_dispatch_both_layouts(npes, topk):
    n_tokens, n_experts, d = 24, 4 * npes, 6
    res = toy_shmem.run_dispatch(npes, n_tokens, n_experts, topk, d, seed=7)
    want_pe, want_exp = toy_shmem.expected(npes, n_tokens, n_experts, topk, d, seed=7)
    assert all(r["offsets"] == res[0]["offsets"] for r in res)            # symmetric allocation
    for r in res:
        assert np.array_equal(r["counts"], want_pe[r["pe"]])              # dedup per destination PE
        assert np.array_equal(r["slots"], want_exp[r["pe"]])              # one copy per (token, expert)
        assert r["copies"] >= r["received"]                               # dedup never sends more
        assert r["bytes_slots"] > r["bytes_exact"]                        # fixed slots cost memory


def test_t18_no_signal_no_data():
    """One-sided: the receiver cannot know data arrived unless the sender signals."""
    from multiprocessing import shared_memory
    tag = "t18_test_" + str(np.random.default_rng().integers(1 << 30))
    shm = shared_memory.SharedMemory(name=f"{tag}_0", create=True, size=toy_shmem.HEAP_BYTES)
    try:
        heap = toy_shmem.SymmetricHeap(tag, 0, 1)
        data = heap.malloc((4,), np.float32)
        sig = heap.malloc((1,), np.uint64)
        toy_shmem.put(data, np.ones(4, np.float32), 0, at=0)               # data landed ...
        with pytest.raises(TimeoutError):
            toy_shmem.wait_until(sig, 0, timeout=0.05)                    # ... but nobody was told
        toy_shmem.signal(sig, 0, 0)
        toy_shmem.wait_until(sig, 0, timeout=0.05)
        heap.close()
    finally:
        shm.close()
        shm.unlink()


# ------------------------------------------------------------------------------ host round trip (GPU)
@gpu
def test_t18_host_sync_leaves_gpu_idle():
    """A .tolist() between two kernels opens a GPU idle gap; without it the kernels run back to back."""
    import host_sync_cost
    r = host_sync_cost.measure(n_iter=60, busy_n=512)
    assert r["gap_sync_us"] > 2 * r["gap_no_sync_us"]
    assert r["gap_sync_us"] > 3.0                         # a host round trip is microseconds, not nanoseconds
