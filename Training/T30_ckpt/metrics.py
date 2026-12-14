"""Monitoring without host syncs (Lesson 30, N10).

`loss.item()` every step forces the CPU to wait for the GPU: the launch queue drains and the next step
starts cold. AsyncMetrics keeps running sums ON the device, copies them to pinned host memory with
non_blocking=True every `every` steps, records a CUDA event, and reads the host copy only once that
event has completed (event.query() never blocks). Reported values are one interval late; nothing waits.
"""
import json
import time

import torch


class AsyncMetrics:
    def __init__(self, names, device, every=50):
        self.names, self.every, self.device = list(names), every, torch.device(device)
        cuda = self.device.type == "cuda"
        self.acc = torch.zeros(len(self.names), device=self.device)       # running sums, on device
        self.n = 0
        self.host = torch.zeros(len(self.names), pin_memory=cuda)        # landing zone for the async copy
        self.event, self.pending = None, None

    def update(self, *values):
        """values: 0-d tensors on the device (e.g. loss.detach()). No .item(), no sync."""
        self.acc += torch.stack([v.float() for v in values])
        self.n += 1

    def poll(self, step):
        """Call once per step. Returns a dict for the interval whose copy has landed, else None."""
        out = None
        if self.event is not None and self.event.query():               # non-blocking check
            s, n = self.pending
            out = {"step": s, **{k: v / n for k, v in zip(self.names, self.host.tolist())}}
            self.event = None
        if step % self.every == 0 and self.n and self.event is None:
            self.host.copy_(self.acc, non_blocking=True)                   # D2H on the current stream
            if self.device.type == "cuda":
                self.event = torch.cuda.Event()
                self.event.record()
            else:
                self.event = _Done()
            self.pending = (step, self.n)
            self.acc = torch.zeros_like(self.acc)                         # new buffer: no write-after-read race
            self.n = 0
        return out

    def flush(self):
        """End of run: one deliberate sync, outside the hot loop, for the last pending interval."""
        if self.event is None:
            return None
        if self.device.type == "cuda":
            self.event.synchronize()
        (s, n), self.event = self.pending, None
        return {"step": s, **{k: v / n for k, v in zip(self.names, self.host.tolist())}}


class _Done:
    def query(self):
        return True


def event_line(run, step, rank, kind, **fields):
    """One structured event per line (JSON): easy to ship asynchronously and to aggregate later."""
    return json.dumps({"ts": round(time.time(), 3), "run": run, "step": step, "rank": rank,
                       "event": kind, **fields}, sort_keys=True)
