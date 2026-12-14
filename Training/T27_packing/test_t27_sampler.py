import os, sys, time
import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

sys.path.insert(0, os.path.dirname(__file__))
from sampler import GlobalShuffleSampler, StagedBlend, TimedIter

torch.set_num_threads(1)


def test_same_global_order_for_any_dp_size():
    ref = GlobalShuffleSampler(10_000, 64, 0, 1, seed=3)
    for dp in (2, 4, 8):
        ranks = [GlobalShuffleSampler(10_000, 64, r, dp, seed=3) for r in range(dp)]
        for step in (0, 1, 155, 156, 400):                 # 156 batches per epoch: crosses an epoch boundary
            got = np.concatenate([s.rank_indices(step) for s in ranks])
            assert np.array_equal(got, ref.global_batch_indices(step))


def test_no_repeats_within_epoch_and_new_order_next_epoch():
    s = GlobalShuffleSampler(1_000, 50, seed=1)
    ep0 = np.concatenate([s.global_batch_indices(t) for t in range(20)])
    ep1 = np.concatenate([s.global_batch_indices(t) for t in range(20, 40)])
    assert len(set(ep0.tolist())) == 1_000 and len(set(ep1.tolist())) == 1_000
    assert not np.array_equal(ep0, ep1)


def test_exact_resume_and_elastic_resume():
    gb = 32
    full = GlobalShuffleSampler(5_000, gb, 1, 4, seed=9)
    it = iter(full)
    uninterrupted = [next(it) for _ in range(200 * gb // 4)]          # rank 1's first 200 steps
    a = GlobalShuffleSampler(5_000, gb, 1, 4, seed=9)
    a.advance(130)                                                     # trainer finished 130 optimizer steps
    sd = a.state_dict()
    b = GlobalShuffleSampler(5_000, gb, 1, 4, seed=9); b.load_state_dict(sd)
    it_b = iter(b)
    resumed = [next(it_b) for _ in range(70 * gb // 4)]
    assert resumed == uninterrupted[130 * gb // 4:]
    # elastic: restart the same step on DP=2 and get the same GLOBAL batch
    two = [GlobalShuffleSampler(5_000, gb, r, 2, seed=9) for r in range(2)]
    for s in two:
        s.load_state_dict(sd)
    assert np.array_equal(np.concatenate([s.rank_indices(130) for s in two]), full.global_batch_indices(130))


class _Counting(GlobalShuffleSampler):
    yielded = 0

    def __iter__(self):
        for i in super().__iter__():
            _Counting.yielded += 1
            yield i


class _Ids(Dataset):
    def __len__(self):
        return 10_000

    def __getitem__(self, i):
        return torch.tensor(i)


def test_loader_runs_ahead_of_the_trainer():
    """Why consumed_samples must come from the training loop: prefetching pulls indices early."""
    _Counting.yielded = 0
    s = _Counting(10_000, 8, seed=0)
    dl = DataLoader(_Ids(), batch_size=8, sampler=s, num_workers=2, prefetch_factor=2)
    it = iter(dl)
    for _ in range(5):
        next(it)
    consumed = 5 * 8
    assert _Counting.yielded > consumed                    # the sampler is several batches ahead
    del it


def test_staged_blend_resume_weights_and_prefix_stability():
    stages = [(0, [0.5, 0.25, 0.25]), (400, [0.2, 0.2, 0.6])]
    a = StagedBlend([100, 300, 50], stages, seed=5)
    full = [a.next() for _ in range(1000)]
    assert [k for k, _ in full[:4]] == [0, 1, 2, 0]        # Megatron docs' example for W = [1/2, 1/4, 1/4]
    c1 = np.bincount([k for k, _ in full[:400]], minlength=3)
    c2 = np.bincount([k for k, _ in full[400:]], minlength=3)
    assert np.all(np.abs(c1 - np.array([200, 100, 100])) <= 1)
    assert np.all(np.abs(c2 - np.array([120, 120, 360])) <= 1)
    b = StagedBlend([100, 300, 50], stages, seed=5)
    for _ in range(537):
        b.next()
    sd = b.state_dict()
    c = StagedBlend([100, 300, 50], stages, seed=5); c.load_state_dict(sd)
    assert [c.next() for _ in range(463)] == full[537:]
    # changing the FUTURE stage's weights leaves everything already trained on unchanged
    d = StagedBlend([100, 300, 50], [(0, [0.5, 0.25, 0.25]), (400, [0.1, 0.1, 0.8])], seed=5)
    assert [d.next() for _ in range(400)] == full[:400]


class _Slow(Dataset):
    def __len__(self):
        return 64

    def __getitem__(self, i):
        time.sleep(0.02)                                   # 20 ms to produce one batch (batch_size=1)
        return torch.tensor(i)


def _median_wait(num_workers):
    kw = dict(num_workers=num_workers, prefetch_factor=4, persistent_workers=False) if num_workers else {}
    it = TimedIter(DataLoader(_Slow(), batch_size=1, **kw))
    for _, _b in zip(range(24), it):
        time.sleep(0.03)                                   # the "GPU step" is longer than producing a batch
    return float(np.median(it.waits[6:]))                  # ignore start-up


def test_stall_probe_sees_the_difference_prefetch_makes():
    sync, prefetched = _median_wait(0), _median_wait(2)
    assert sync > 0.015                                    # every step waits ~20 ms for its batch
    assert prefetched < sync / 3                           # workers produce the next batches during the step
