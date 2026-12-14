"""What a host round trip costs the GPU: the idle gap between two kernels, with and without a `.tolist()` between them.

A host-launched MoE dispatch (count all-to-all -> `.tolist()` -> `all_to_all_single`) needs the split sizes on the CPU.
The CPU must wait for the GPU to produce them, copy them over, wake up, and only then launch the next kernel. While
that happens the GPU has nothing queued: it idles. A GPU-initiated dispatch reads the counts on the device and never
pays this gap. We measure the gap with CUDA events recorded right after kernel 1 and right before kernel 2.

Run:  python host_sync_cost.py        (one CUDA GPU, < 50 MB)
"""
import statistics
import time

import torch


def _gap_us(sync, n_iter, busy_n):
    """Median GPU-side gap (us) between the end of kernel 1 and the start of kernel 2."""
    x = torch.randn(4096, device="cuda")
    counts = torch.randint(0, 100, (8,), device="cuda")    # stands in for per-rank token counts
    a = torch.randn(busy_n, busy_n, device="cuda")
    gaps = []
    for _ in range(n_iter):
        a @ a                                              # queue real work so the CPU can run ahead
        e1, e2 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        y = x * 2.0                                        # kernel 1 (e.g. the router / count kernel)
        e1.record()
        if sync:
            splits = counts.tolist()                       # D2H copy + the CPU blocks until the GPU gets here
            assert len(splits) == 8
        e2.record()
        y.add_(1.0)                                        # kernel 2 (e.g. the dispatch all-to-all)
        torch.cuda.synchronize()
        gaps.append(e1.elapsed_time(e2) * 1e3)
    return statistics.median(gaps[n_iter // 5:])           # drop warm-up iterations


def measure(n_iter=200, busy_n=1024):
    torch.cuda.init()
    torch.zeros(1, device="cuda")
    no_sync = _gap_us(False, n_iter, busy_n)
    with_sync = _gap_us(True, n_iter, busy_n)
    # launch cost: back-to-back tiny kernels, wall clock per launch
    x = torch.randn(16, device="cuda")
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(2000):
        x.add_(1.0)
    t_launch = (time.perf_counter() - t0) / 2000 * 1e6
    torch.cuda.synchronize()
    return dict(gap_no_sync_us=no_sync, gap_sync_us=with_sync, launch_us=t_launch)


if __name__ == "__main__":
    r = measure()
    print(f"GPU idle gap between two kernels, nothing in between : {r['gap_no_sync_us']:6.1f} us")
    print(f"GPU idle gap with counts.tolist() in between         : {r['gap_sync_us']:6.1f} us")
    print(f"CPU cost of one eager kernel launch (back to back)   : {r['launch_us']:6.1f} us")
    print("A host-launched dispatch pays the second line once per call; 200 calls per Kolibri step "
          f"=> {200 * r['gap_sync_us'] / 1e3:.1f} ms of GPU idle time per step (plus no CUDA graphs).")
