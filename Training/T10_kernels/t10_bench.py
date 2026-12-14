"""A small, honest GPU microbenchmark harness, plus the kernel comparison and the classic pitfalls.

    python t10_bench.py            # kernels table + pitfalls (about 1-2 minutes on a laptop GPU)

Rules it follows:
  * warm up first (JIT compile, autotuning, allocator growth, clock ramp-up are not your kernel)
  * time on the GPU with CUDA events, one pair per call; never time an async launch with a CPU clock
  * flush L2 before every timed call (write a buffer >= 2x L2) so inputs come from HBM, like in training
  * keep the GPU fed: if one call is shorter than the host's launch cost, events time the CPU, not the
    kernel. lead_ms stalls the GPU (torch.cuda._sleep) while the CPU queues every timed call
  * many repeats; report the median and the p10-p90 spread, not the mean of a few runs
  * convert to GB/s or TFLOP/s and compare with a roofline (here: measured copy bandwidth of this GPU)
"""
import time
from dataclasses import dataclass, field
from typing import Callable, List, Optional, Sequence

import torch


@dataclass
class Stats:
    times_ms: List[float] = field(repr=False)

    def _q(self, p):
        t = sorted(self.times_ms)
        return t[min(len(t) - 1, max(0, round(p * (len(t) - 1))))]

    @property
    def median(self): return self._q(0.5)
    @property
    def p10(self): return self._q(0.1)
    @property
    def p90(self): return self._q(0.9)
    @property
    def mean(self): return sum(self.times_ms) / len(self.times_ms)
    @property
    def min(self): return min(self.times_ms)
    @property
    def max(self): return max(self.times_ms)
    @property
    def n(self): return len(self.times_ms)

    def gbps(self, nbytes):                 # achieved bandwidth at the median
        return nbytes / (self.median * 1e-3) / 1e9

    def tflops(self, flops):
        return flops / (self.median * 1e-3) / 1e12


def l2_flush_buffer(device=None, factor: int = 2, min_bytes: int = 256 * 2**20) -> torch.Tensor:
    """A buffer at least `factor` x the L2 size (and >= 256 MiB, like triton.testing.do_bench)."""
    l2 = torch.cuda.get_device_properties(device or torch.cuda.current_device()).L2_cache_size
    return torch.empty(max(min_bytes, factor * l2), dtype=torch.int8, device=device or "cuda")


def bench(fn: Callable[[], object], *, warmup: int = 10, iters: int = 100, flush: bool = True,
          grad_to_none: Optional[Sequence[torch.Tensor]] = None, lead_ms: float = 0.0) -> Stats:
    """GPU time of fn() per call, measured with CUDA events, L2 flushed before each call (by default).
    lead_ms > 0: stall the GPU that long first, so the CPU can enqueue all timed calls ahead of it."""
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    buf = l2_flush_buffer() if flush else None
    start = [torch.cuda.Event(enable_timing=True) for _ in range(iters)]
    end = [torch.cuda.Event(enable_timing=True) for _ in range(iters)]
    if lead_ms > 0:
        clock_khz = torch.cuda.get_device_properties(torch.cuda.current_device()).clock_rate
        torch.cuda._sleep(int(lead_ms * clock_khz))          # cycles = ms * kHz; a GPU-side spin
    for i in range(iters):
        if grad_to_none:
            for t in grad_to_none:
                t.grad = None
        if buf is not None:
            buf.zero_()                      # evicts the inputs; NOT inside the timed region
        start[i].record()
        fn()
        end[i].record()
    torch.cuda.synchronize()                 # one sync at the end; events were recorded on the stream
    return Stats([s.elapsed_time(e) for s, e in zip(start, end)])


def copy_bandwidth(nbytes: int = 256 * 2**20) -> float:
    """Practical HBM/GDDR roofline: GB/s of a large device-to-device copy (read + write)."""
    src = torch.empty(nbytes, dtype=torch.uint8, device="cuda")
    dst = torch.empty_like(src)
    st = bench(lambda: dst.copy_(src), warmup=5, iters=30)
    return st.gbps(2 * nbytes)


def cpu_time_no_sync(fn, iters=20) -> float:
    """WRONG on purpose: a CPU clock around an async launch measures the launch, not the kernel (ms)."""
    fn(); torch.cuda.synchronize()
    out = []
    for _ in range(iters):
        t0 = time.perf_counter(); fn(); t1 = time.perf_counter()
        out.append((t1 - t0) * 1e3)
        torch.cuda.synchronize()
    return sorted(out)[len(out) // 2]


def cpu_time_with_sync(fn, iters=20) -> float:
    """Better: sync before and after. Still includes launch and sync overhead (ms)."""
    fn(); torch.cuda.synchronize()
    out = []
    for _ in range(iters):
        torch.cuda.synchronize(); t0 = time.perf_counter(); fn(); torch.cuda.synchronize()
        out.append((time.perf_counter() - t0) * 1e3)
    return sorted(out)[len(out) // 2]


# ----------------------------------------------------------------------------- the comparison table
def _row(name, st: Stats, nbytes, roof):
    gb = st.gbps(nbytes)
    print(f"  {name:34s} median {st.median * 1e3:8.1f} us  (p10 {st.p10 * 1e3:7.1f}, p90 {st.p90 * 1e3:7.1f})"
          f"  {gb:6.0f} GB/s  {100 * gb / roof:4.0f}% of copy BW")


def main():
    from t10_mxfp8 import mxfp8_quantize, mxfp8_quantize_ref
    from t10_rmsnorm import add_rmsnorm, rmsnorm_eager_hf
    from t10_softmax import softmax_online, softmax_rowblock
    from t10_swiglu import swiglu, swiglu_ref

    torch.manual_seed(0)
    dev = "cuda"
    name = torch.cuda.get_device_name()
    roof = copy_bandwidth()
    print(f"{name}: measured copy bandwidth {roof:.0f} GB/s (the practical roofline for memory-bound kernels)")

    # 1) residual + RMSNorm, forward + backward, Kolibri width d = 2560
    M, N = 16384, 2560
    x = torch.randn(M, N, device=dev, dtype=torch.bfloat16, requires_grad=True)
    r = torch.randn_like(x, requires_grad=True)
    w = torch.ones(N, device=dev, dtype=torch.bfloat16, requires_grad=True)
    dy, dho = torch.randn_like(x), torch.randn_like(x)

    def eager_block(x, r, w):
        h = x + r
        return rmsnorm_eager_hf(h, w), h
    comp_block = torch.compile(eager_block)

    def run(f):
        def go():
            y, h = f(x, r, w)[:2]
            torch.autograd.backward((y, h), (dy, dho))
        return go
    ideal = (4 + 4) * M * N * 2           # fwd: read x,r write h,y ; bwd: read dy,dho,h write dx
    print(f"\nresidual add + RMSNorm fwd+bwd, {M}x{N} bf16 (ideal traffic {ideal / 1e6:.0f} MB)")
    for nm, f in [("eager (add + 6-kernel RMSNorm)", eager_block), ("torch.compile(eager)", comp_block),
                  ("Triton custom op", lambda a, b, c: add_rmsnorm(a, b, c, 1e-6))]:
        _row(nm, bench(run(f), grad_to_none=[x, r, w], iters=50), ideal, roof)

    # 2) softmax: a normal row and a 128k-vocabulary row
    for (Ms, Ns) in [(4096, 8192), (256, 128000)]:
        xs = torch.randn(Ms, Ns, device=dev, dtype=torch.bfloat16)
        print(f"\nsoftmax fwd, {Ms}x{Ns} bf16 (ideal traffic {2 * Ms * Ns * 2 / 1e6:.0f} MB)")
        cands = [("torch.softmax", lambda: torch.softmax(xs, -1)),
                 ("Triton row-in-registers", lambda: softmax_rowblock(xs)),
                 ("Triton online (2 reads, 1 write)", lambda: softmax_online(xs))]
        for nm, f in cands:
            _row(nm, bench(f, iters=50), 2 * Ms * Ns * 2, roof)

    # 3) SwiGLU fwd+bwd at an expert-like shape (width 512)
    g = torch.randn(131072, 512, device=dev, dtype=torch.bfloat16, requires_grad=True)
    u = torch.randn_like(g, requires_grad=True)
    dh = torch.randn_like(g)
    comp_swiglu = torch.compile(swiglu_ref)
    ideal = (3 + 5) * g.numel() * 2
    print(f"\nSwiGLU fwd+bwd, {tuple(g.shape)} bf16 (ideal traffic {ideal / 1e6:.0f} MB)")
    for nm, f in [("eager F.silu(g) * u", swiglu_ref), ("torch.compile", comp_swiglu), ("Triton triton_op", swiglu)]:
        _row(nm, bench(lambda: f(g, u).backward(dh), grad_to_none=[g, u], iters=50), ideal, roof)

    # 4) MXFP8 quantisation (row-wise 1x32), 3.03 bytes per element
    xq = torch.randn(16384, 2560, device=dev, dtype=torch.bfloat16)
    ideal = xq.numel() * (2 + 1) + xq.numel() // 32
    print(f"\nMXFP8 quantise, {tuple(xq.shape)} bf16 -> e4m3 + e8m0 (ideal traffic {ideal / 1e6:.0f} MB)")
    _row("PyTorch reference (eager)", bench(lambda: mxfp8_quantize_ref(xq), iters=30), ideal, roof)
    _row("Triton kernel", bench(lambda: mxfp8_quantize(xq), iters=50), ideal, roof)

    # 5) pitfalls
    print("\nPITFALLS (same op: residual + RMSNorm forward, 16384x2560 bf16)")
    xf, rf = x.detach(), r.detach()
    fwd = lambda: add_rmsnorm(xf, rf, w.detach(), 1e-6)
    ev = bench(fwd).median
    print(f"  CUDA events, L2 flushed, median    {ev * 1e3:8.1f} us   <- the number to report")
    print(f"  CPU clock, no synchronize          {cpu_time_no_sync(fwd) * 1e3:8.1f} us   <- only the launch")
    print(f"  CPU clock, synchronize both ends   {cpu_time_with_sync(fwd) * 1e3:8.1f} us   <- adds launch+sync overhead")
    xs_, rs_ = xf[:1024].clone(), rf[:1024].clone()        # 5 MB inputs: the working set fits in L2
    small = lambda: add_rmsnorm(xs_, rs_, w.detach(), 1e-6)
    nb = 4 * xs_.numel() * 2
    launch = cpu_time_no_sync(small)
    cold, warm = bench(small), bench(small, flush=False)
    fed = bench(small, flush=False, lead_ms=100)
    print(f"  small input: host launch cost       {launch * 1e3:8.1f} us   <- Python + op dispatch + launcher")
    print(f"  small input, L2 flushed            {cold.median * 1e3:8.1f} us = {cold.gbps(nb):5.0f} GB/s"
          f"   <- the flush also gives the CPU time to run ahead")
    print(f"  small input, no flush, GPU starved {warm.median * 1e3:8.1f} us = {warm.gbps(nb):5.0f} GB/s"
          f"   <- times the CPU launch, not the kernel")
    print(f"  small input, no flush, queue fed   {fed.median * 1e3:8.1f} us = {fed.gbps(nb):5.0f} GB/s"
          f"   <- above DRAM speed? it is L2")
    xo, ro = torch.randn(4096, 2561, device=dev, dtype=torch.bfloat16), torch.randn(4096, 2561, device=dev, dtype=torch.bfloat16)
    wo = torch.ones(2561, device=dev, dtype=torch.bfloat16)
    torch.cuda.synchronize(); t0 = time.perf_counter(); add_rmsnorm(xo, ro, wo, 1e-6); torch.cuda.synchronize()
    first = (time.perf_counter() - t0) * 1e3
    steady = bench(lambda: add_rmsnorm(xo, ro, wo, 1e-6)).median
    print(f"  first call of a new shape (JIT)    {first:8.1f} ms   vs steady state {steady * 1e3:.1f} us")


if __name__ == "__main__":
    main()
