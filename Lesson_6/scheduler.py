"""
Rung 6b — the scheduler.

Three policies. `Static` is written for you as the baseline. The other two are
yours.

A scheduler decides, at every step, which requests contribute tokens to this
forward pass. That single decision determines throughput, TTFT, inter-token
latency, and whether long prompts stall everyone else. There is no clever
algorithm here — the difficulty is entirely in the constraints interacting.

Constraints every policy must respect:
  - at most `max_seqs` sequences in the batch
  - at most `max_batched_tokens` tokens in the forward pass
    (a decode contributes 1 token; a prefill contributes its chunk size)
  - the page pool must be able to hold everything you admit, at every future
    step, or you must be willing to preempt

    python scheduler.py --demo
"""

import argparse
from dataclasses import dataclass, field
from typing import List, Optional, Tuple

from paged_kv import PagePool, PoolExhausted


@dataclass
class Request:
    rid: int
    arrival: float
    prompt_len: int
    output_len: int
    # filled in by the runtime
    prefilled: int = 0
    generated: int = 0
    ttft: Optional[float] = None
    finish: Optional[float] = None
    start: Optional[float] = None
    preemptions: int = 0

    @property
    def done(self) -> bool:
        return self.generated >= self.output_len

    @property
    def prefill_done(self) -> bool:
        return self.prefilled >= self.prompt_len

    @property
    def kv_len(self) -> int:
        return self.prefilled + self.generated


@dataclass
class Batch:
    """What one forward pass will contain."""
    prefill: List[Tuple[Request, int]] = field(default_factory=list)
    decode: List[Request] = field(default_factory=list)

    @property
    def n_tokens(self) -> int:
        return sum(c for _, c in self.prefill) + len(self.decode)

    @property
    def n_seqs(self) -> int:
        return len(self.prefill) + len(self.decode)

    @property
    def total_kv(self) -> int:
        return (sum(r.kv_len for r in self.decode)
                + sum(r.kv_len for r, _ in self.prefill))

    @property
    def empty(self) -> bool:
        return not self.prefill and not self.decode


class Policy:
    name = "base"

    def __init__(self, pool: PagePool, max_seqs=256, max_batched_tokens=8192):
        self.pool = pool
        self.max_seqs = max_seqs
        self.max_batched_tokens = max_batched_tokens
        self.running: List[Request] = []
        self.waiting: List[Request] = []

    def arrive(self, r: Request):
        self.waiting.append(r)

    def build(self, now: float) -> Batch:
        raise NotImplementedError

    def retire(self, now: float):
        for r in list(self.running):
            if r.done:
                r.finish = now
                self.pool.release(r.rid)
                self.running.remove(r)

    @property
    def idle(self) -> bool:
        return not self.running and not self.waiting


class Static(Policy):
    """Classic static batching, provided as the baseline.

    Admit a full batch, prefill it all at once, decode until EVERY member has
    finished, then admit the next batch. Nobody joins mid-flight.

    Note what this costs: a batch containing one 2000-token generation and
    fifteen 50-token generations spends most of its life at batch size 1 while
    still holding all sixteen sequences' KV.
    """
    name = "static"

    def __init__(self, *a, **kw):
        super().__init__(*a, **kw)
        self.phase = "fill"

    def build(self, now):
        b = Batch()
        if not self.running:
            while (self.waiting and len(self.running) < self.max_seqs):
                r = self.waiting[0]
                if r.arrival > now:
                    break
                try:
                    self.pool.admit(r.rid, r.prompt_len)
                except PoolExhausted:
                    break
                self.waiting.pop(0)
                r.start = now
                self.running.append(r)
            self.phase = "prefill"

        if self.phase == "prefill" and self.running:
            for r in self.running:
                b.prefill.append((r, r.prompt_len))
            return b

        for r in self.running:
            if not r.done:
                b.decode.append(r)
        return b

    def commit(self, b: Batch, now: float):
        for r, c in b.prefill:
            r.prefilled += c
            if r.prefill_done:
                r.generated += 1
                r.ttft = now
                self.pool.grow(r.rid, 1)
            self.phase = "decode"
        for r in b.decode:
            r.generated += 1
            self.pool.grow(r.rid, 1)


class Continuous(Policy):
    """YOUR WORK.

    Every step: retire finished sequences, admit as many waiting ones as fit,
    and put every running sequence in the batch. New arrivals join mid-flight.

    Decisions you have to make explicitly, because they are the whole point:

      - admission order: FCFS, shortest-prompt-first, or something else?
      - a sequence that cannot grow its KV next step: preempt it (free its
        pages, return it to the queue, recompute later) or refuse admission to
        new work until it finishes? Both are defensible; they trade tail
        latency against throughput in opposite directions.
      - do prefill and decode share a batch, or does a prefill block decodes
        that step? This one choice moves TTFT and ITL in opposite directions
        and it is the reason chunked prefill exists.

    Predict the effect of each choice on p99 TTFT before you implement it.
    """
    name = "continuous"

    def build(self, now):
        # TODO
        raise NotImplementedError

    def commit(self, b, now):
        # TODO
        raise NotImplementedError


class Chunked(Continuous):
    """YOUR WORK.

    Continuous batching, but a prefill longer than `chunk` tokens is split
    across steps and rides along with ongoing decodes, so a 4000-token prompt
    no longer freezes every other sequence for one very long forward pass.

    The budget is `max_batched_tokens`. Decodes get first claim on it; whatever
    remains goes to prefill chunks. Predict what that does to TTFT for the long
    prompt itself versus ITL for everyone else, and predict the sign of the
    throughput change before measuring it.
    """
    name = "chunked"

    def __init__(self, *a, chunk=512, **kw):
        super().__init__(*a, **kw)
        self.chunk = chunk

    def build(self, now):
        # TODO
        raise NotImplementedError


POLICIES = {"static": Static, "continuous": Continuous, "chunked": Chunked}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--demo", action="store_true")
    ap.parse_args()
    pool = PagePool(2000, 16, 32768)
    p = Static(pool, max_seqs=8, max_batched_tokens=8192)
    for i in range(8):
        p.arrive(Request(i, 0.0, prompt_len=200 + 50 * i, output_len=20))
    t = 0.0
    for _ in range(6):
        b = p.build(t)
        if b.empty:
            break
        print(f"t={t:5.2f}  prefill={len(b.prefill):2d} decode={len(b.decode):2d} "
              f"tokens={b.n_tokens:5d} kv={b.total_kv:6d}")
        p.commit(b, t)
        p.retire(t)
        t += 0.01
