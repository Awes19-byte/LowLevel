"""CUDA IPC on one GPU: two processes share one CUDA allocation, with zero copies.

Two routes to the same mechanism:
  A. torch.multiprocessing -- what you normally write: put a CUDA tensor on a Queue. Here we unpack what
     Queue.put does (reduce_tensor -> a 66-byte handle + offsets + an event) and rebuild it by hand in the child.
  B. the raw CUDA driver API -- cuMemGetAddressRange + cuIpcGetMemHandle in the producer, cuIpcOpenMemHandle
     in the consumer. This is what PyTorch's C++ code does underneath route A.

Run:  python ipc_demo.py        (needs one CUDA GPU on Linux; uses < 300 MB of GPU memory)
"""
import ctypes
import time

import numpy  # noqa: F401  (import before torch: avoids an MKL/libgomp clash in spawned children)
import torch
import torch.multiprocessing as mp
from torch.multiprocessing.reductions import rebuild_cuda_tensor, reduce_tensor

CU_IPC_MEM_LAZY_ENABLE_PEER_ACCESS = 1


class CUipcMemHandle(ctypes.Structure):
    _fields_ = [("reserved", ctypes.c_char * 64)]          # opaque, 64 bytes (CU_IPC_HANDLE_SIZE)


_CU = None


def cu():
    """The CUDA driver library, with the argument types of the calls we use."""
    global _CU
    if _CU is None:
        lib = ctypes.CDLL("libcuda.so.1")
        lib.cuMemGetAddressRange_v2.argtypes = [ctypes.POINTER(ctypes.c_uint64),
                                                ctypes.POINTER(ctypes.c_size_t), ctypes.c_uint64]
        lib.cuIpcGetMemHandle.argtypes = [ctypes.POINTER(CUipcMemHandle), ctypes.c_uint64]
        lib.cuIpcOpenMemHandle_v2.argtypes = [ctypes.POINTER(ctypes.c_uint64), CUipcMemHandle, ctypes.c_uint]
        lib.cuIpcCloseMemHandle.argtypes = [ctypes.c_uint64]
        _CU = lib
    return _CU


def _check(rc, what):
    if rc != 0:
        raise RuntimeError(f"{what} failed with CUresult {rc}")


def segment_of(t):
    """(base, size, offset of t) of the cudaMalloc segment that holds t.

    PyTorch's caching allocator carves many tensors out of one cudaMalloc segment (2 MiB for small
    tensors), so a tensor usually does not start at the base of an allocation."""
    base, size = ctypes.c_uint64(), ctypes.c_size_t()
    _check(cu().cuMemGetAddressRange_v2(ctypes.byref(base), ctypes.byref(size), t.data_ptr()),
           "cuMemGetAddressRange")
    return base.value, size.value, t.data_ptr() - base.value


def raw_ipc_handle(t):
    """64-byte IPC handle of the whole segment holding t, plus (segment size, offset of t)."""
    base, size, off = segment_of(t)
    h = CUipcMemHandle()
    _check(cu().cuIpcGetMemHandle(ctypes.byref(h), base), "cuIpcGetMemHandle")
    return ctypes.string_at(ctypes.addressof(h), 64), size, off   # (h.reserved would stop at the first NUL)


class _CudaArray:
    """Minimal __cuda_array_interface__ exporter, so torch.as_tensor can wrap a raw device pointer."""

    def __init__(self, ptr, numel):
        self.__cuda_array_interface__ = {"shape": (numel,), "typestr": "<f4", "data": (ptr, False),
                                         "version": 3, "strides": None, "stream": None}


# ----------------------------------------------------------------------------------------- consumers
def _torch_consumer(in_q, out_q, explicit):
    torch.cuda.set_device(0)
    torch.zeros(1, device="cuda")                          # create the CUDA context before timing
    alloc_before = torch.cuda.memory_allocated()
    item = in_q.get()
    t0 = time.perf_counter()
    # explicit: exactly what torch.multiprocessing's unpickler calls -> cudaIpcOpenMemHandle + event wait
    x = rebuild_cuda_tensor(*item) if explicit else item
    t_open = time.perf_counter() - t0                      # cudaIpcOpenMemHandle (+ event open), no data moved
    seen_sum = float(x.double().sum())
    x.mul_(2.0)                                            # write in place: the producer must see this
    torch.cuda.synchronize()
    out_q.put(dict(child_ptr=x.data_ptr(), seen_sum=seen_sum, open_s=t_open,
                   alloc_delta=torch.cuda.memory_allocated() - alloc_before))
    del x                                                  # releases the producer's ref-count slot


def _raw_consumer(in_q, out_q):
    torch.cuda.set_device(0)
    torch.zeros(1, device="cuda")                          # primary context is now current on this thread
    handle, offset, numel = in_q.get()
    dptr = ctypes.c_uint64()
    t0 = time.perf_counter()
    _check(cu().cuIpcOpenMemHandle_v2(ctypes.byref(dptr), CUipcMemHandle.from_buffer_copy(handle),
                                      CU_IPC_MEM_LAZY_ENABLE_PEER_ACCESS), "cuIpcOpenMemHandle")
    t_open = time.perf_counter() - t0
    x = torch.as_tensor(_CudaArray(dptr.value + offset, numel), device="cuda")   # zero-copy view
    seen_sum = float(x.double().sum())
    x.add_(1.0)
    torch.cuda.synchronize()
    child_ptr = x.data_ptr()
    del x
    _check(cu().cuIpcCloseMemHandle(dptr.value), "cuIpcCloseMemHandle")
    out_q.put(dict(child_ptr=child_ptr, seen_sum=seen_sum, open_s=t_open))


# ----------------------------------------------------------------------------------------- producers
def _get(q, proc, timeout):
    """Queue.get that fails fast if the child died instead of waiting for the full timeout."""
    t0 = time.perf_counter()
    while True:
        try:
            return q.get(timeout=0.2)
        except Exception:
            if not proc.is_alive() or time.perf_counter() - t0 > timeout:
                raise RuntimeError(f"consumer exited with code {proc.exitcode} before replying")


def share_with_torch(numel=1 << 16, explicit=True, timeout=60):
    """Producer side of route A. Returns what both sides saw."""
    ctx = mp.get_context("spawn")                          # CUDA cannot be used in forked children
    torch.cuda.set_device(0)
    pad = torch.empty(1000, device="cuda")                 # so t is NOT at offset 0 of its segment
    t = torch.arange(numel, device="cuda", dtype=torch.float32)
    expect = float(t.double().sum())
    in_q, out_q = ctx.Queue(), ctx.Queue()
    p = ctx.Process(target=_torch_consumer, args=(in_q, out_q, explicit))
    p.start()
    info = {}
    if explicit:
        _rebuild, args = reduce_tensor(t)                  # what Queue.put(t) pickles
        handle, stor_bytes, stor_off, ev_handle, ev_sync = args[7], args[8], args[9], args[13], args[14]
        info.update(handle_len=len(handle), handle_header=handle[:2], handle_tail=handle[2:],
                    storage_bytes=stor_bytes, storage_offset_in_segment=stor_off,
                    event_handle_len=len(ev_handle), event_sync_required=ev_sync)
        in_q.put(args)
    else:
        in_q.put(t)                                        # the one-liner everybody writes
    res = _get(out_q, p, timeout)
    p.join(timeout)
    torch.cuda.synchronize()
    raw, seg_size, seg_off = raw_ipc_handle(t)
    info.update(res, parent_ptr=t.data_ptr(), expect_sum=expect, segment_size=seg_size,
                segment_offset=seg_off, raw_handle=raw, exitcode=p.exitcode,
                doubled=bool(torch.equal(t, 2 * torch.arange(numel, device="cuda", dtype=torch.float32))))
    del pad
    return info


def share_raw(numel=1 << 20, timeout=60):
    """Producer side of route B: hand a 64-byte handle and an offset to another process."""
    ctx = mp.get_context("spawn")
    torch.cuda.set_device(0)
    pad = torch.empty(3000, device="cuda")
    t = torch.full((numel,), 3.0, device="cuda")
    torch.cuda.synchronize()          # raw IPC carries no event: order the producer's writes ourselves
    handle, seg_size, off = raw_ipc_handle(t)
    in_q, out_q = ctx.Queue(), ctx.Queue()
    p = ctx.Process(target=_raw_consumer, args=(in_q, out_q))
    p.start()
    in_q.put((handle, off, numel))
    res = _get(out_q, p, timeout)
    p.join(timeout)
    res.update(parent_ptr=t.data_ptr(), segment_size=seg_size, segment_offset=off, exitcode=p.exitcode,
               expect_sum=3.0 * numel, now_all_four=bool((t == 4.0).all()))
    del pad
    return res


def main():
    print(f"torch {torch.__version__}, GPU: {torch.cuda.get_device_name(0)}")
    a = share_with_torch(1 << 16, explicit=True)          # 256 KiB: lands in a 2 MiB small-pool segment
    print("\n[A] torch.multiprocessing (unpacked)")
    print(f"  handle: {a['handle_len']} bytes = 2-byte header {a['handle_header']!r} + 64-byte cudaIpcMemHandle")
    print(f"  64-byte part equals the raw cuIpcGetMemHandle of the segment: {a['handle_tail'] == a['raw_handle']}")
    print(f"  segment {a['segment_size'] / 2**20:.0f} MiB, tensor at byte offset {a['storage_offset_in_segment']}"
          f" (driver says {a['segment_offset']}); event handle {a['event_handle_len']} bytes,"
          f" event_sync_required={a['event_sync_required']}")
    print(f"  parent VA {a['parent_ptr']:#x}  child VA {a['child_ptr']:#x}  (same physical memory)")
    print(f"  child saw sum {a['seen_sum']:.0f} (expected {a['expect_sum']:.0f}); child allocated "
          f"{a['alloc_delta']} new bytes; parent sees x2: {a['doubled']}")
    b = share_raw(1 << 20)
    print("\n[B] raw driver API")
    print(f"  cuIpcOpenMemHandle took {b['open_s'] * 1e3:.2f} ms; child saw sum {b['seen_sum']:.0f};"
          f" parent now sees 4.0 everywhere: {b['now_all_four']}")
    print("\n[C] cost of opening a handle vs copying the data")
    for n in (1 << 18, 1 << 26):                             # 1 MiB and 256 MiB of fp32
        r = share_with_torch(n, explicit=True)
        x = torch.empty(n, device="cuda")
        x.clone()                                          # warm-up (first launch loads the kernel)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        x.clone()
        torch.cuda.synchronize()
        print(f"  {n * 4 / 2**20:6.0f} MiB: rebuild (IPC open) {r['open_s'] * 1e3:6.2f} ms,"
              f" a device-to-device copy instead {(time.perf_counter() - t0) * 1e3:6.2f} ms")
        del x


if __name__ == "__main__":
    main()
