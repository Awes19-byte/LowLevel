"""stream_race.py - two classic side-stream hazards, and their fixes.

1) Use-after-free through the caching allocator.
   A buffer is produced on the compute (current) stream and read by a "comm" kernel on a side stream.
   The Python code drops its last reference while the side stream has not read it yet. The allocator
   puts the block back in the COMPUTE stream's pool at once (it only tracks the allocation stream), so
   the next same-size allocation on the compute stream gets the same address and overwrites it.
   Fixes:  record_stream  - the allocator records an event on the side stream and refuses to reuse
                            the block until a later malloc sees that event complete;
           keepalive      - keep a Python reference, make the allocation stream wait_event(done),
                            then del (what FSDP2 and ProcessGroupNCCL do; no record_stream).

2) Read-before-write.
   The side stream reads a buffer that the compute stream has not finished writing.
   Fix: side.wait_stream(compute) before the read.

The slow party is delayed with torch.cuda._sleep (a GPU spin), like a slow collective. Tests check
invariants that hold whatever the timing (the address is reused at once; a fixed version is always
correct), plus an "adversarial" read-before-write schedule that forces the bad order with an event.

Usage:  python stream_race.py
"""
from __future__ import annotations

import torch

N = 1 << 20                     # 4 MiB of fp32: large pool, its own 20 MiB segment
SLEEP_CYCLES = 50_000_000       # ~20-30 ms of GPU spin on a 2 GHz-class GPU


def use_after_free(fix="none"):
    """Returns dict(ok, same_address, read_after_reuse, side_sum, expected).
    read_after_reuse comes from timing events: True if the comm's read started after the next buffer's
    fill finished. Without a fix, ok == not read_after_reuse whenever the address was reused."""
    assert fix in ("none", "record_stream", "keepalive")
    torch.cuda.synchronize()
    compute, side = torch.cuda.current_stream(), torch.cuda.Stream()
    buf = torch.full((N,), 1.0, device="cuda")              # produced on the compute stream
    addr = buf.data_ptr()
    side.wait_stream(compute)                               # correct: the comm waits for its producer
    read_start, fill_done = (torch.cuda.Event(enable_timing=True) for _ in range(2))
    with torch.cuda.stream(side):
        torch.cuda._sleep(SLEEP_CYCLES)                     # a slow collective
        read_start.record(side)
        received = buf.clone()                              # the "comm" reads buf
        done = side.record_event()
    keep = None
    if fix == "record_stream":
        buf.record_stream(side)
    elif fix == "keepalive":
        keep = buf
    del buf                                                 # Python is done with it ...
    if fix == "keepalive":
        compute.wait_event(done)                            # ... but the GPU may not be: wait, then free
        del keep
    nxt = torch.full((N,), 7.0, device="cuda")              # next layer's buffer, same size, same stream
    fill_done.record(compute)
    torch.cuda.synchronize()
    s = received.sum().item()
    return dict(ok=s == float(N), same_address=nxt.data_ptr() == addr,
                read_after_reuse=fill_done.elapsed_time(read_start) > 0, side_sum=s, expected=float(N))


def read_before_write(fix=False, schedule="natural"):
    """The side stream copies `x` while the compute stream is still producing it."""
    assert not (fix and schedule == "adversarial"), "would deadlock"
    torch.cuda.synchronize()
    compute, side = torch.cuda.current_stream(), torch.cuda.Stream()
    x = torch.zeros(N, device="cuda")
    torch.cuda.synchronize()                                # x is zero-filled before the race starts
    read_done = torch.cuda.Event()
    if schedule == "adversarial":
        with torch.cuda.stream(side):
            sent = x.clone()                                # no wait_stream: reads whatever is there
            read_done.record(side)
        compute.wait_event(read_done)
        x.fill_(1.0)
    else:
        torch.cuda._sleep(SLEEP_CYCLES)                     # the producer is slow (a big GEMM, say)
        x.fill_(1.0)
        if fix:
            side.wait_stream(compute)
        with torch.cuda.stream(side):
            sent = x.clone()
        x.record_stream(side)
    torch.cuda.synchronize()
    return dict(ok=bool((sent == 1.0).all()), sent_mean=sent.mean().item())


def run_ahead(layers=6, fix="record_stream", inflight=2):
    """CPU runs ahead over `layers` layers; each layer's buffer is read by a slow comm on a side stream.
    record_stream: every freed block stays parked until its event completes, so the number of distinct
    blocks grows with CPU run-ahead (nondeterministic peak memory, FSDP1's problem).
    keepalive: at most `inflight` buffers; before allocating a new one the compute stream waits on the
    oldest comm's event and frees it, so exactly `inflight` blocks are reused (FSDP2's fixed buffers)."""
    assert fix in ("record_stream", "keepalive")
    torch.cuda.synchronize()
    compute, side = torch.cuda.current_stream(), torch.cuda.Stream()
    addrs, sums, keep = [], [], []
    for layer in range(layers):
        if fix == "keepalive" and len(keep) == inflight:
            old, ev = keep.pop(0)
            compute.wait_event(ev)                          # GPU-side wait; the CPU does not block
            del old
        buf = torch.full((N,), float(layer), device="cuda")
        addrs.append(buf.data_ptr())
        side.wait_stream(compute)
        with torch.cuda.stream(side):
            torch.cuda._sleep(SLEEP_CYCLES // 5)            # slow collective
            sums.append(buf.sum())
            ev = side.record_event()
        if fix == "record_stream":
            buf.record_stream(side)
        else:
            keep.append((buf, ev))
        del buf
    torch.cuda.synchronize()
    ok = all(s.item() == float(i) * N for i, s in enumerate(sums))
    return dict(ok=ok, distinct_blocks=len(set(addrs)))


def main():
    print("use-after-free (natural schedule, comm delayed ~25 ms):")
    for fix in ("none", "record_stream", "keepalive"):
        r = use_after_free(fix)
        print(f"  fix={fix:13s} correct={r['ok']!s:5s}  next buffer reused the address={r['same_address']!s:5s}"
              f"  comm summed {r['side_sum']:.0f} (want {r['expected']:.0f})")
    print("read-before-write (natural schedule, producer delayed ~25 ms):")
    for fix in (False, True):
        r = read_before_write(fix)
        print(f"  wait_stream={fix!s:5s} correct={r['ok']!s:5s} mean of what was sent={r['sent_mean']:.3f}")
    print("CPU run-ahead over 6 layers (blocks used = memory footprint):")
    for fix in ("record_stream", "keepalive"):
        r = run_ahead(fix=fix)
        print(f"  {fix:13s} correct={r['ok']!s:5s} distinct buffers={r['distinct_blocks']}")


if __name__ == "__main__":
    main()
