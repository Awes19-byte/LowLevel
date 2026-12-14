"""Kernel launch overhead (Lesson 06): the same 40 tiny elementwise steps run as
  (1) 40 eager PyTorch kernels (one Python call + dispatcher + driver launch each),
  (2) one CUDA graph replay of those 40 kernels (CPU cost paid once; GPU still runs 40 kernels),
  (3) one fused Triton kernel that keeps the value in registers for all 40 steps (one launch, one DRAM pass).
Times are GPU-timeline microseconds from CUDA events, so CPU-side gaps between eager kernels are included.
CPU-bound numbers (eager, Python launches) swing with host load; the graph numbers are stable.
Run:  python launch_overhead.py
"""
import torch
import triton
import triton.language as tl

STEPS, A, B = 40, 0.999, 0.01


def eager(x):
    for _ in range(STEPS):
        x.mul_(A).add_(B)          # 2 kernels per step -> 80 launches
    return x


@triton.jit
def fused_kernel(x_ptr, n, STEPS: tl.constexpr, A: tl.constexpr, B: tl.constexpr, BLOCK: tl.constexpr):
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n
    v = tl.load(x_ptr + offs, mask=mask)
    for _ in tl.static_range(STEPS):
        v = v * A + B              # the whole chain stays in registers
    tl.store(x_ptr + offs, v, mask=mask)


def fused(x):
    fused_kernel[(triton.cdiv(x.numel(), 1024),)](x, x.numel(), STEPS=STEPS, A=A, B=B, BLOCK=1024)
    return x


def gpu_us(fn, iters=30):
    """Median GPU-timeline time of fn() in microseconds."""
    for _ in range(3):
        fn()
    torch.cuda.synchronize()
    ev = [(torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)) for _ in range(iters)]
    for s, e in ev:
        s.record(); fn(); e.record()
    torch.cuda.synchronize()
    return sorted(s.elapsed_time(e) for s, e in ev)[iters // 2] * 1e3


def measure(n=4096):
    x = torch.ones(n, device="cuda")
    g = torch.cuda.CUDAGraph()
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):          # warm up on a side stream before capture (PyTorch's recommended pattern)
        eager(x)
    torch.cuda.current_stream().wait_stream(s)
    with torch.cuda.graph(g):
        eager(x)
    fused(x)                            # compile + warm up the Triton kernel before capturing it
    gf = torch.cuda.CUDAGraph()
    with torch.cuda.graph(gf):          # 20 back-to-back fused launches: GPU time per launch, no CPU in the way
        for _ in range(20):
            fused(x)
    return {"eager_80_kernels": gpu_us(lambda: eager(x)),
            "graph_80_kernels": gpu_us(g.replay),
            "fused_1_kernel_python": gpu_us(lambda: fused(x)),   # one launch through Triton's Python launcher
            "fused_1_kernel_in_graph": gpu_us(gf.replay) / 20}


if __name__ == "__main__":
    for k, v in measure().items():
        print(f"{k:22s} {v:8.1f} us   ({v / (80 if '80' in k else 1):.2f} us per kernel)")
