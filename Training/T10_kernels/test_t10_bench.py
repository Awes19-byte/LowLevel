"""The benchmark harness itself needs tests: statistics, flush size, and the classic CPU-clock mistake."""
import os
import sys

import pytest
import torch

sys.path.insert(0, os.path.dirname(__file__))
from t10_bench import Stats, bench, cpu_time_no_sync, l2_flush_buffer  # noqa: E402

CUDA = torch.cuda.is_available()
gpu = pytest.mark.skipif(not CUDA, reason="needs a CUDA GPU")


def test_stats_quantiles_cpu():
    st = Stats([5.0, 1.0, 2.0, 3.0, 4.0, 100.0, 2.5, 3.5, 4.5, 1.5, 2.0])   # one outlier
    assert st.min == 1.0 and st.max == 100.0 and st.n == 11
    assert st.p10 <= st.median <= st.p90
    assert st.median == 3.0 and st.mean > 10                     # the mean is dragged by the outlier
    assert abs(st.gbps(3e6) - 1.0) < 1e-12                       # 3 MB in 3 ms = 1 GB/s
    assert abs(st.tflops(3e9) - 1.0) < 1e-12               # 3 GFLOP in 3 ms = 1 TFLOP/s


@gpu
def test_flush_buffer_exceeds_l2():
    l2 = torch.cuda.get_device_properties(0).L2_cache_size
    assert l2_flush_buffer().numel() >= 2 * l2


@gpu
def test_bench_returns_sane_stats():
    a = torch.randn(1 << 22, device="cuda")
    st = bench(lambda: a.mul_(1.0), warmup=3, iters=20)
    assert st.n == 20 and 0 < st.min <= st.p10 <= st.median <= st.p90 <= st.max


@gpu
def test_cpu_clock_without_sync_measures_only_the_launch():
    src = torch.empty(256 * 2**20, dtype=torch.uint8, device="cuda")
    dst = torch.empty_like(src)
    copy = lambda: dst.copy_(src)
    gpu_ms = bench(copy, warmup=3, iters=10).median
    assert cpu_time_no_sync(copy) < 0.5 * gpu_ms                  # an async launch returns immediately


@gpu
def test_queue_lead_removes_host_gaps_for_tiny_kernels():
    """A 4 KB kernel is far shorter than its launch: with the queue pre-filled, events see only the GPU."""
    a = torch.zeros(1024, device="cuda")
    starved = bench(lambda: a.add_(1.0), warmup=3, iters=50, flush=False)
    fed = bench(lambda: a.add_(1.0), warmup=3, iters=50, flush=False, lead_ms=50)
    assert fed.n == 50 and 0 < fed.median <= 1.5 * starved.median
