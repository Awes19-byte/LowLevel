"""
Rung 6a — the paged KV allocator.

A page pool plus per-sequence block tables. The allocator itself is simple; the
part worth your attention is the accounting, which is where the TODOs are.

Paging buys you two different things and people conflate them:

  - it removes *over-provisioning* waste (reserving max_seq_len per sequence
    when the average sequence is a quarter of that)
  - it introduces a small *internal* waste (the partial last page)

One of those is measured in factors, the other in percent. Predict which
before you fill in the functions.

    python paged_kv.py --demo
"""

import argparse
import random
from dataclasses import dataclass, field
from typing import Dict, List, Optional


class PoolExhausted(Exception):
    pass


@dataclass
class PagePool:
    n_pages: int
    page_size: int
    bytes_per_token: int

    def __post_init__(self):
        self.free: List[int] = list(range(self.n_pages))
        self.tables: Dict[int, List[int]] = {}
        self.lengths: Dict[int, int] = {}
        self.peak_used = 0

    # --- capacity ----------------------------------------------------------

    @property
    def total_bytes(self) -> int:
        return self.n_pages * self.page_size * self.bytes_per_token

    @property
    def used_pages(self) -> int:
        return self.n_pages - len(self.free)

    def pages_for(self, n_tokens: int) -> int:
        return -(-n_tokens // self.page_size)

    # --- allocation --------------------------------------------------------

    def admit(self, sid: int, n_tokens: int):
        need = self.pages_for(n_tokens)
        if need > len(self.free):
            raise PoolExhausted(f"need {need}, have {len(self.free)}")
        self.tables[sid] = [self.free.pop() for _ in range(need)]
        self.lengths[sid] = n_tokens
        self.peak_used = max(self.peak_used, self.used_pages)

    def can_grow(self, sid: int, n_new: int = 1) -> bool:
        cur, new = self.lengths[sid], self.lengths[sid] + n_new
        return (self.pages_for(new) - self.pages_for(cur)) <= len(self.free)

    def grow(self, sid: int, n_new: int = 1):
        cur = self.lengths[sid]
        extra = self.pages_for(cur + n_new) - self.pages_for(cur)
        if extra > len(self.free):
            raise PoolExhausted(f"grow {sid}: need {extra}")
        for _ in range(extra):
            self.tables[sid].append(self.free.pop())
        self.lengths[sid] = cur + n_new
        self.peak_used = max(self.peak_used, self.used_pages)

    def release(self, sid: int):
        for p in self.tables.pop(sid, []):
            self.free.append(p)
        self.lengths.pop(sid, None)

    # --- accounting. YOUR WORK. -------------------------------------------

    def live_tokens(self) -> int:
        """Tokens that actually hold data right now."""
        # TODO
        raise NotImplementedError

    def allocated_tokens(self) -> int:
        """Token slots currently reserved, including the unused tail of every
        sequence's last page."""
        # TODO
        raise NotImplementedError

    def internal_fragmentation(self) -> float:
        """Fraction of allocated slots that hold nothing.

        Derive its expectation analytically first, as a function of page_size
        and the number of live sequences, assuming sequence lengths are
        uniform modulo page_size. Then check the simulation against it.
        """
        # TODO
        raise NotImplementedError

    def overprovision_waste(self, max_seq_len: int) -> float:
        """What fraction of KV memory a NON-paged allocator would waste, given
        the sequences currently live, if it reserved max_seq_len for each.

        This is the number paging actually exists to fix. Compare it to
        internal_fragmentation() and note which is bigger by how much."""
        # TODO
        raise NotImplementedError


# ---------------------------------------------------------------------------

def demo(page_size=16, n_pages=4000, bpt=32768, n_seq=64, seed=0):
    rng = random.Random(seed)
    pool = PagePool(n_pages, page_size, bpt)
    for sid in range(n_seq):
        try:
            pool.admit(sid, rng.randint(200, 3000))
        except PoolExhausted:
            break
    print(f"page_size {page_size:>4}  live seqs {len(pool.tables):>4}  "
          f"pages used {pool.used_pages}/{n_pages}")
    for name in ("live_tokens", "allocated_tokens", "internal_fragmentation"):
        try:
            print(f"  {name:<24} {getattr(pool, name)()}")
        except NotImplementedError:
            print(f"  {name:<24} TODO")
    try:
        print(f"  {'overprovision_waste':<24} "
              f"{pool.overprovision_waste(8192):.4f}")
    except NotImplementedError:
        print(f"  {'overprovision_waste':<24} TODO")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--demo", action="store_true")
    a = ap.parse_args()
    if a.demo:
        for ps in (1, 16, 64, 128, 256):
            demo(page_size=ps)
