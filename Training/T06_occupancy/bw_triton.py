"""Triton bandwidth benchmark for Lesson 06: elements (bytes) per thread, grid size, and a fused SwiGLU activation.

In Triton you don't write float4: each program handles BLOCK elements with 32*num_warps threads, so every thread owns
BLOCK / (32*num_warps) contiguous elements, and the compiler emits 128-bit loads when it can prove 16-byte alignment.
Run:  python bw_triton.py
"""
import torch
import triton
import triton.language as tl


@triton.jit
def copy_kernel(x_ptr, y_ptr, n, BLOCK: tl.constexpr):
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n
    tl.store(y_ptr + offs, tl.load(x_ptr + offs, mask=mask), mask=mask)


@triton.jit
def copy_persistent(x_ptr, y_ptr, n, BLOCK: tl.constexpr, NUM_PROGS: tl.constexpr):
    for start in range(tl.program_id(0) * BLOCK, n, NUM_PROGS * BLOCK):   # grid-stride loop over tiles
        offs = start + tl.arange(0, BLOCK)
        mask = offs < n
        tl.store(y_ptr + offs, tl.load(x_ptr + offs, mask=mask), mask=mask)


@triton.jit
def swiglu_kernel(g_ptr, u_ptr, y_ptr, n, BLOCK: tl.constexpr):
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n
    g = tl.load(g_ptr + offs, mask=mask).to(tl.float32)
    u = tl.load(u_ptr + offs, mask=mask).to(tl.float32)
    silu = g / (1.0 + tl.exp2(-1.4426950408889634 * g))       # exp(-g) = exp2(-g*log2 e)
    tl.store(y_ptr + offs, (silu * u).to(tl.bfloat16), mask=mask)


def copy(x, y, block=1024, num_warps=4, persistent_progs=None):
    n = x.numel()
    if persistent_progs:
        copy_persistent[(persistent_progs,)](x, y, n, BLOCK=block, NUM_PROGS=persistent_progs, num_warps=num_warps)
    else:
        copy_kernel[(triton.cdiv(n, block),)](x, y, n, BLOCK=block, num_warps=num_warps)
    return y


def swiglu(g, u, block=2048, num_warps=4):
    y = torch.empty_like(g)
    swiglu_kernel[(triton.cdiv(g.numel(), block),)](g, u, y, g.numel(), BLOCK=block, num_warps=num_warps)
    return y


def gbps(fn, nbytes, iters=20):
    """Median effective bandwidth (GB/s) measured with CUDA events after a warm-up."""
    fn(); torch.cuda.synchronize()
    ev = [(torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)) for _ in range(iters)]
    for s, e in ev:
        s.record(); fn(); e.record()
    torch.cuda.synchronize()
    ms = sorted(s.elapsed_time(e) for s, e in ev)[iters // 2]
    return nbytes / (ms * 1e-3) / 1e9


def sweep(n=1 << 25, peak=432e9):
    """Rows of (label, bytes per thread, GB/s, fraction of peak) for the lesson table."""
    x = torch.randn(n, device="cuda"); y = torch.empty_like(x)
    sms = torch.cuda.get_device_properties(0).multi_processor_count
    rows = []
    for block, warps in [(128, 4), (256, 4), (512, 4), (1024, 4), (4096, 4)]:
        bpt = block // (32 * warps) * 4
        bw = gbps(lambda: copy(x, y, block, warps), 2 * x.numel() * 4)
        rows.append((f"copy BLOCK={block} warps={warps}", bpt, bw, bw * 1e9 / peak))
    for progs, block in [(sms // 2, 128), (sms // 2, 1024), (sms, 1024), (4 * sms, 1024)]:   # few programs: Little's law
        bw = gbps(lambda: copy(x, y, block, 4, persistent_progs=progs), 2 * x.numel() * 4)
        rows.append((f"persistent copy, {progs} programs, BLOCK={block}", block // 128 * 4, bw, bw * 1e9 / peak))
    g = torch.randn(n, device="cuda", dtype=torch.bfloat16); u = torch.randn_like(g)
    for block, warps in [(256, 8), (2048, 4)]:
        bw = gbps(lambda: swiglu(g, u, block, warps), 3 * n * 2)
        rows.append((f"swiglu bf16 BLOCK={block} warps={warps}", block // (32 * warps) * 2, bw, bw * 1e9 / peak))
    return rows


if __name__ == "__main__":
    for label, bpt, bw, frac in sweep():
        print(f"{label:38s} {bpt:3d} B/thread  {bw:6.1f} GB/s  {frac:5.1%} of 432 GB/s")
