"""Deterministic, resumable data order (Lesson 27: O1, O4, O5).

GlobalShuffleSampler  the global batch of step s is a pure function of (seed, s): same order for any DP size,
                      exact resume from `consumed_samples`, which the TRAINING LOOP owns (the loader runs ahead).
StagedBlend           deterministic mixture of sources ("draw from the source with the largest sampling error",
                      Megatron's BlendedDataset rule) whose weights change at stage boundaries; O(1) state.
TimedIter             wraps any iterator and records how long the training loop waited for each batch.
"""
import time
import numpy as np
from torch.utils.data import Sampler


class GlobalShuffleSampler(Sampler):
    def __init__(self, n, global_batch, dp_rank=0, dp_size=1, seed=1234, consumed_samples=0):
        assert global_batch % dp_size == 0, "global batch must split evenly over data-parallel ranks"
        assert consumed_samples % global_batch == 0, "resume on a step boundary"
        self.n, self.gb, self.seed = n, global_batch, seed
        self.rank, self.dp, self.per_rank = dp_rank, dp_size, global_batch // dp_size
        self.n_usable = n - n % global_batch          # whole batches per epoch; the tail is dropped
        self.consumed = consumed_samples
        self._perm_epoch, self._perm = None, None

    def _permutation(self, epoch):
        if self._perm_epoch != epoch:                 # one permutation per epoch, keyed by (seed, epoch)
            self._perm = np.random.default_rng([self.seed, epoch]).permutation(self.n)[: self.n_usable]
            self._perm_epoch = epoch
        return self._perm

    def global_batch_indices(self, step):
        """All sample ids of optimizer step `step` (every DP rank computes the same thing)."""
        epoch, off = divmod(step * self.gb, self.n_usable)
        return self._permutation(epoch)[off: off + self.gb]

    def rank_indices(self, step):
        g = self.global_batch_indices(step)
        return g[self.rank * self.per_rank: (self.rank + 1) * self.per_rank]

    def __iter__(self):
        step = self.consumed // self.gb
        while True:                                    # infinite: the trainer stops by step count
            yield from (int(i) for i in self.rank_indices(step))
            step += 1

    # The trainer calls this after each OPTIMIZER step, never the loader (prefetching runs ahead).
    def advance(self, steps=1):
        self.consumed += steps * self.gb

    def state_dict(self):
        return dict(version=1, consumed_samples=self.consumed, seed=self.seed, n=self.n, global_batch=self.gb)

    def load_state_dict(self, sd):
        assert sd["version"] == 1 and sd["n"] == self.n and sd["seed"] == self.seed, "different dataset or seed"
        assert sd["global_batch"] == self.gb, "global batch changed: re-derive consumed_samples explicitly"
        self.consumed = sd["consumed_samples"]


class StagedBlend:
    """Mixture of K sources with stage-dependent weights.

    stages: list of (start_sample, weights) with start_sample increasing and the first one 0.
    Inside a stage, draw t picks argmax_k(w_k * (t + 1) - count_k), Megatron's deterministic
    "greatest sampling error" rule; each source is read in its own seeded permutation, epoch by epoch.
    State = global draw counter + per-source cursors + per-stage counts: a few integers."""

    def __init__(self, source_sizes, stages, seed=0):
        assert stages[0][0] == 0
        self.sizes, self.stages, self.seed = list(source_sizes), stages, seed
        self.K = len(self.sizes)
        self.t, self.cursor, self.stage_counts = 0, [0] * self.K, [0] * self.K
        self._cache = {}

    def _stage(self, t):
        s = 0
        while s + 1 < len(self.stages) and t >= self.stages[s + 1][0]:
            s += 1
        return s

    def _perm(self, k, epoch):
        key = (k, epoch)
        if key not in self._cache:
            self._cache = {key: np.random.default_rng([self.seed, k, epoch]).permutation(self.sizes[k])}
        return self._cache[key]

    def next(self):
        s = self._stage(self.t)
        start, w = self.stages[s]
        if self.t == start and s > 0:
            self.stage_counts = [0] * self.K             # weights restart at a stage boundary
        tt = self.t - start
        k = max(range(self.K), key=lambda j: w[j] * (tt + 1) - self.stage_counts[j])
        epoch, off = divmod(self.cursor[k], self.sizes[k])
        idx = int(self._perm(k, epoch)[off])
        self.cursor[k] += 1; self.stage_counts[k] += 1; self.t += 1
        return k, idx

    def state_dict(self):
        return dict(t=self.t, cursor=list(self.cursor), stage_counts=list(self.stage_counts), seed=self.seed,
                    sizes=list(self.sizes))

    def load_state_dict(self, sd):
        assert sd["sizes"] == self.sizes and sd["seed"] == self.seed
        self.t, self.cursor, self.stage_counts = sd["t"], list(sd["cursor"]), list(sd["stage_counts"])


class TimedIter:
    """for batch in TimedIter(loader): ... -> .waits holds the seconds the loop was blocked on each batch."""

    def __init__(self, iterable):
        self.it, self.waits = iter(iterable), []

    def __iter__(self):
        return self

    def __next__(self):
        t0 = time.perf_counter()
        b = next(self.it)
        self.waits.append(time.perf_counter() - t0)
        return b


if __name__ == "__main__":
    s1 = GlobalShuffleSampler(10_000, global_batch=64, dp_size=1)
    s8 = [GlobalShuffleSampler(10_000, 64, r, 8) for r in range(8)]
    same = all(np.array_equal(s1.global_batch_indices(t),
                              np.concatenate([s.rank_indices(t) for s in s8])) for t in range(300))
    print("same global order for DP=1 and DP=8 over 300 steps:", same)
    b = StagedBlend([1000, 500, 200], stages=[(0, [0.7, 0.2, 0.1]), (600, [0.4, 0.3, 0.3])], seed=7)
    picks = [b.next()[0] for _ in range(1000)]
    print("stage 1 counts", np.bincount(picks[:600], minlength=3), "stage 2 counts", np.bincount(picks[600:], minlength=3))
