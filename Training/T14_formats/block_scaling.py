"""Block-scaled formats, emulated in float64: per-tensor FP8, MXFP8 / MXFP6 / MXFP4 (OCP MX v1.0) and NVFP4.

Run:  python block_scaling.py

The same algorithms and the same seeded generator (mulberry32 + a 4-uniform Irwin-Hall "Gaussian", which uses
only additions so JavaScript and Python produce bit-identical inputs) drive the block-scaling widget in Lesson 14.
"""
import math

import numpy as np

from formats import FORMATS, floor_log2, quantize

E4M3, E2M1, E3M2 = FORMATS['e4m3'], FORMATS['e2m1'], FORMATS['e3m2']

# bits stored per element, including the shared scales (NVFP4 also has one FP32 per tensor)
STORAGE_BITS = {'mxfp8': 8 + 8 / 32, 'mxfp6': 6 + 8 / 32, 'mxfp4': 4 + 8 / 32, 'nvfp4': 4 + 8 / 16}


def ceil_log2(y):
    k = floor_log2(y)
    return np.where(np.exp2(k) < y, k + 1, k)


def per_tensor_fp8(x):
    """One FP32 scale for the whole tensor ('current scaling'): amax maps to 448."""
    s = E4M3.max / np.max(np.abs(x))
    return quantize(x * s, E4M3) / s


def e8m0_scale(amax, elem, rounding):
    """Power-of-two block scale X (an E8M0 value)."""
    if rounding == 'floor':      # OCP MX v1.0 suggestion: X = 2^(floor(log2 amax) - emax_elem)
        k = floor_log2(amax) - elem.emax
    else:                        # 'ceil' (RCEIL): smallest 2^k with amax / 2^k <= element max
        k = ceil_log2(amax / elem.max)
    return np.exp2(np.clip(k, -127, 127))


def mx(x, elem, block=32, rounding='ceil'):
    """OCP microscaling: blocks of 32 consecutive values share one E8M0 scale."""
    xb = x.reshape(-1, block)
    amax = np.abs(xb).max(axis=1, keepdims=True)
    X = np.where(amax > 0, e8m0_scale(np.where(amax > 0, amax, 1.0), elem, rounding), 1.0)
    return (quantize(xb / X, elem) * X).reshape(x.shape)


def nvfp4(x, block=16):
    """NVFP4: E2M1 values, one E4M3 scale per 16 values, plus one FP32 scale per tensor."""
    s_enc = E2M1.max * E4M3.max / np.max(np.abs(x))    # tensor scale: the largest block scale lands on 448
    xb = x.reshape(-1, block)
    amax_b = np.abs(xb).max(axis=1, keepdims=True)
    sb = quantize(amax_b / E2M1.max * s_enc, E4M3)     # block scale, stored as E4M3 (3 mantissa bits)
    S = sb / s_enc                                      # effective decode scale of each block
    q = quantize(np.divide(xb, S, out=np.zeros_like(xb), where=S > 0), E2M1)
    return (q * S).reshape(x.shape)


SCHEMES = {
    'per-tensor FP8 (E4M3)': per_tensor_fp8,
    'MXFP8 (E4M3, 32, E8M0)': lambda x, r='ceil': mx(x, E4M3, 32, r),
    'MXFP6 (E3M2, 32, E8M0)': lambda x, r='ceil': mx(x, E3M2, 32, r),
    'MXFP4 (E2M1, 32, E8M0)': lambda x, r='ceil': mx(x, E2M1, 32, r),
    'NVFP4 (E2M1, 16, E4M3 + FP32)': nvfp4,
}


def mulberry32(seed):
    """Tiny 32-bit PRNG, identical to the JavaScript version used by the lesson widget."""
    a = seed & 0xFFFFFFFF

    def imul(x, y):
        return (x * y) & 0xFFFFFFFF

    def nxt():
        nonlocal a
        a = (a + 0x6D2B79F5) & 0xFFFFFFFF
        t = imul(a ^ (a >> 15), 1 | a)
        t = ((t + imul(t ^ (t >> 7), 61 | t)) & 0xFFFFFFFF) ^ t
        return ((t ^ (t >> 14)) & 0xFFFFFFFF) / 4294967296
    return nxt


def demo_values(seed=7, n=64, outlier=100.0, pos=21):
    """64 unit-variance values with one positive outlier at index 21 (block 0 for MX, block 1 for NVFP4)."""
    rnd = mulberry32(seed)
    x = np.array([(rnd() + rnd() + rnd() + rnd() - 2.0) * math.sqrt(3) for _ in range(n)])
    x[pos] = outlier
    return x


def errors(x, xq, pos=21):
    """RMS error of the ordinary values (relative to their RMS), the outlier's relative error, flushed zeros."""
    m = np.ones(x.size, bool)
    m[pos] = False
    rms = math.sqrt(np.mean((xq[m] - x[m]) ** 2) / np.mean(x[m] ** 2))
    return {'rms_ordinary': rms, 'outlier_err': abs(xq[pos] - x[pos]) / abs(x[pos]),
            'zeros': int(np.sum((xq[m] == 0) & (x[m] != 0)))}


def compare(outlier=100.0, seed=7, rounding='ceil'):
    x = demo_values(seed, outlier=outlier)
    out = {}
    for name, fn in SCHEMES.items():
        xq = fn(x, rounding) if name.startswith('MX') else fn(x)
        out[name] = errors(x, xq)
    return out


if __name__ == '__main__':
    for out in [1.0, 10.0, 100.0, 1e4]:
        print(f'\noutlier = {out:g} x sigma')
        for name, r in compare(out).items():
            print(f"  {name:31} ordinary RMS err {r['rms_ordinary']:7.2%}   outlier err {r['outlier_err']:7.2%}"
                  f"   flushed to 0: {r['zeros']:2d}/63")
    print('\nOCP floor vs round-up scale, MXFP8, block amax 500 (E4M3 max 448):')
    blk = np.full(32, 1.0)
    blk[0] = 500.0
    for r in ['floor', 'ceil']:
        print(f'  {r:5}: 500 -> {mx(blk, E4M3, 32, r)[0]:g}')
    print('storage bits/element:', STORAGE_BITS)
