"""rank_timer.py - always-on per-section GPU timing without host syncs (double-buffered CUDA events).

The pattern Kolibri-1's tech report describes for straggler detection: record CUDA events around
each section, and during step k read the events of step k-1, which have normally finished by then.
The CPU never waits for the GPU (Event.query() and Event.elapsed_time() on completed events do not
synchronise), so the timer can stay on in production. Gather the per-rank numbers on rank 0 every
N steps to find the slow rank.

Usage (inside a training loop):
    timer = RankTimer()
    for step in ...:
        with timer.section("forward"): ...
        with timer.section("backward"): ...
        timer.end_step()
    timer.summary()   # {"forward": median ms, ...}
"""
from __future__ import annotations

import statistics
from collections import defaultdict
from contextlib import contextmanager

import torch


class RankTimer:
    def __init__(self):
        self.current = []          # [(name, start_event, end_event)] recorded this step
        self.pending = []          # events of earlier steps not read yet
        self.times = defaultdict(list)
        self.dropped = 0           # sections whose events were not finished (CPU far ahead)

    @contextmanager
    def section(self, name):
        start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        start.record()
        try:
            yield
        finally:
            end.record()
            self.current.append((name, start, end))

    def end_step(self, max_pending_steps=2):
        """Read whatever has finished; never blocks."""
        self.pending.append(self.current)
        self.current = []
        still = []
        for sections in self.pending:
            if all(e.query() for _, _, e in sections):
                for name, s, e in sections:
                    self.times[name].append(s.elapsed_time(e))
            else:
                still.append(sections)
        while len(still) > max_pending_steps:      # keep memory bounded if the CPU races ahead
            self.dropped += len(still.pop(0))
        self.pending = still

    def flush(self):
        """End of run only: wait for the last events (this one does synchronise)."""
        torch.cuda.synchronize()
        self.end_step()

    def summary(self):
        return {k: statistics.median(v) for k, v in self.times.items() if v}
