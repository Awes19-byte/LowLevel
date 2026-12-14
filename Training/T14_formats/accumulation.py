"""Accumulation precision.
1. A toy accumulator that keeps only `bits` significant bits (truncating or rounding), with and without
   'promotion' of the partial sum to a wide accumulator every N_C products (DeepSeek-V3's Hopper fix).
2. A real measurement: cuBLAS FP8 GEMM error with and without fast accumulation (use_fast_accum). cuBLAS
   documents that this flag only has an effect on Ada and Hopper, so an RTX 40xx shows the Hopper behaviour.

Run:  python accumulation.py
"""
import numpy as np
import torch
import torch.nn.functional as F


def round_sig(x, bits, mode):
    """Keep `bits` significant bits of x: 'rne' (nearest-even) or 'rz' (truncate toward zero)."""
    m, e = np.frexp(x)                         # x = m * 2^e with 0.5 <= |m| < 1
    s = m * 2.0 ** bits
    s = np.round(s) if mode == 'rne' else np.trunc(s)
    return np.ldexp(s, e - bits)


def toy_accumulate(K=4096, bits=14, mode='rz', promote_every=None, trials=30, seed=0):
    """Mean relative error of summing K positive E4M3 products in a `bits`-bit accumulator."""
    rng = np.random.default_rng(seed)
    from formats import FORMATS, quantize
    e4m3 = FORMATS['e4m3']
    a = quantize(rng.random((trials, K)), e4m3)
    b = quantize(rng.random((trials, K)), e4m3)
    prod = a * b                                   # exact in float64
    exact = prod.sum(axis=1)
    total = np.zeros(trials)
    part = np.zeros(trials)
    for k in range(K):
        part = round_sig(part + prod[:, k], bits, mode)
        if promote_every and (k + 1) % promote_every == 0:
            total += part                          # wide (FP32-or-better) accumulation
            part[:] = 0.0
    total += part
    return float(np.mean(np.abs(total - exact) / exact))


def fp8_gemm_error(K, fast_accum, M=256, N=256, seed=0):
    """Signed mean relative error of an FP8 (E4M3) GEMM vs the exact FP64 sum of the same FP8 products.
    Inputs are positive (no cancellation), the worst case for accumulation."""
    g = torch.Generator(device='cuda').manual_seed(seed)
    a = torch.rand(M, K, device='cuda', generator=g).to(torch.float8_e4m3fn)
    b = torch.rand(K, N, device='cuda', generator=g).to(torch.float8_e4m3fn)
    ref = a.double() @ b.double()
    one = torch.ones((), device='cuda')
    y = F.scaled_mm(a, b.t().contiguous().t(), one, F.ScalingType.TensorWise, one, F.ScalingType.TensorWise,
                    output_dtype=torch.float32, use_fast_accum=fast_accum)
    return ((y.double() - ref) / ref).mean().item()


if __name__ == '__main__':
    for mode in ['rne', 'rz']:
        print(f'toy 14-bit accumulator ({mode}), K=4096: no promotion {toy_accumulate(mode=mode):.2e}, '
              f'promote every 128: {toy_accumulate(mode=mode, promote_every=128):.2e}')
    if torch.cuda.is_available() and torch.cuda.get_device_capability() >= (8, 9):
        print(f'\nFP8 GEMM on {torch.cuda.get_device_name()} (M=N=256, positive inputs), mean relative error:')
        print(f"{'K':>7} {'default':>10} {'fast accum':>11}")
        for K in [256, 1024, 4096, 16384, 65536]:
            print(f'{K:>7} {fp8_gemm_error(K, False):>10.2e} {fp8_gemm_error(K, True):>11.2e}')
    else:
        print('No FP8-capable GPU (needs sm_89+): skipping the cuBLAS measurement.')
