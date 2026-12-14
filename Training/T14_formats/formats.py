"""Number formats from FP32 to FP4: bit layouts, limits and round-to-nearest-even for ANY (exponent, mantissa) split.

Run:  python Training/T14_formats/formats.py      (prints the property table and a 'same value, every format' table)

The generic rounder works in float64 (exact for every format here: at most 24 significant bits) and mirrors
PyTorch 2.13 casts, including the overflow rules, which differ by format:
  * IEEE-style formats (FP16, BF16, FP8 E5M2) overflow to +-inf;
  * OCP FP8 E4M3 "fn" has no inf: torch saturates to +-448, even for an inf input (ml_dtypes gives NaN instead);
  * FP6/FP4 element types have neither inf nor NaN: they saturate to their max (6 for E2M1).
The tests check it bit-for-bit against torch for fp32->{bf16, fp16, e4m3fn, e5m2}.
"""
import math
from dataclasses import dataclass

import numpy as np
import torch


@dataclass(frozen=True)
class Fmt:
    name: str
    e: int            # exponent bits
    m: int            # mantissa (fraction) bits
    bias: int
    max: float        # largest finite value
    overflow: str     # 'inf' (IEEE-like) or 'sat' (saturate to max)

    @property
    def bits(self):                 # sign + exponent + mantissa
        return 1 + self.e + self.m

    @property
    def emin(self):                 # exponent of the smallest normal number
        return 1 - self.bias

    @property
    def emax(self):                 # exponent of the largest finite number
        return math.floor(math.log2(self.max))

    @property
    def min_normal(self):
        return 2.0 ** self.emin

    @property
    def min_subnormal(self):
        return 2.0 ** (self.emin - self.m)

    @property
    def eps(self):                  # gap between 1.0 and the next representable number
        return 2.0 ** -self.m

    @property
    def binades(self):              # dynamic range of the normal numbers, in powers of two
        return math.log2(self.max / self.min_normal)


FORMATS = {
    'fp32':  Fmt('FP32', 8, 23, 127, float(torch.finfo(torch.float32).max), 'inf'),
    'tf32':  Fmt('TF32', 8, 10, 127, (2 - 2 ** -10) * 2.0 ** 127, 'inf'),   # tensor-core input mode, 19 bits used
    'bf16':  Fmt('BF16', 8, 7, 127, (2 - 2 ** -7) * 2.0 ** 127, 'inf'),
    'fp16':  Fmt('FP16', 5, 10, 15, 65504.0, 'inf'),
    'e4m3':  Fmt('FP8 E4M3', 4, 3, 7, 448.0, 'sat'),       # OCP "fn": S.1111.111 is the only NaN, no inf
    'e5m2':  Fmt('FP8 E5M2', 5, 2, 15, 57344.0, 'inf'),
    'e3m2':  Fmt('FP6 E3M2', 3, 2, 3, 28.0, 'sat'),
    'e2m3':  Fmt('FP6 E2M3', 2, 3, 1, 7.5, 'sat'),
    'e2m1':  Fmt('FP4 E2M1', 2, 1, 1, 6.0, 'sat'),
}

TORCH_DTYPES = {'fp32': torch.float32, 'bf16': torch.bfloat16, 'fp16': torch.float16,
                'e4m3': torch.float8_e4m3fn, 'e5m2': torch.float8_e5m2}

E2M1_GRID = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)   # all non-negative FP4 values


def _fmt(f):
    return FORMATS[f] if isinstance(f, str) else f


def floor_log2(y):
    """Exact floor(log2(y)) for positive float64 y (np.frexp: y = m * 2^e with 0.5 <= m < 1)."""
    _, e = np.frexp(np.asarray(y, dtype=np.float64))
    return (e - 1).astype(np.float64)


def quantize(x, fmt, mode='rne'):
    """Round float64 array x to format `fmt` (a Fmt or a FORMATS key); returns float64 values.
    mode='rne': round to nearest, ties to even (the default everywhere); mode='rz': truncate toward zero."""
    f = _fmt(fmt)
    x = np.asarray(x, dtype=np.float64)
    a = np.abs(x)
    fin = np.isfinite(a) & (a > 0)
    e = np.maximum(floor_log2(np.where(fin, a, 1.0)), f.emin)   # below min normal: fixed (subnormal) spacing
    step = np.exp2(e - f.m)                                      # ULP of the binade
    q = a / step                                                 # exact: step is a power of two
    if mode == 'rne':
        r = np.rint(q)                                           # numpy rint = round half to even
    elif mode == 'rz':
        r = np.floor(q)
    else:
        raise ValueError(mode)
    v = np.where(fin, r * step, a)                               # 0 stays 0, inf stays inf (for now)
    if f.overflow == 'inf':
        v = np.where(v > f.max, np.inf, v)
    else:
        v = np.minimum(v, f.max)                                 # saturate (also maps inf -> max, like torch)
    return np.copysign(v, x)


def round_to(x: torch.Tensor, fmt: str, mode: str = 'rne') -> torch.Tensor:
    """Torch wrapper around quantize(); returns float64."""
    return torch.from_numpy(quantize(x.double().cpu().numpy(), fmt, mode))


def ulp(x: float, fmt) -> float:
    """Spacing of representable numbers around |x| (for |x| in the normal or subnormal range)."""
    f = _fmt(fmt)
    a = abs(x)
    e = max(math.floor(math.log2(a)) if a > 0 else f.emin, f.emin)
    return 2.0 ** (e - f.m)


def to_bits(v: float, fmt) -> str:
    """Bit string 'S|EEEE|MMM' of a value that is already representable in `fmt`."""
    f = _fmt(fmt)
    s = '1' if math.copysign(1.0, v) < 0 else '0'
    a = abs(v)
    if math.isinf(a):
        ef, mf = (1 << f.e) - 1, 0
    elif a == 0:
        ef, mf = 0, 0
    elif a < f.min_normal:                                       # subnormal: exponent field 0, no hidden 1
        ef, mf = 0, int(round(a / f.min_subnormal))
    else:
        k = math.floor(math.log2(a))
        if 2.0 ** k > a:
            k -= 1
        ef, mf = k + f.bias, int(round((a / 2.0 ** k - 1) * 2 ** f.m))
    return f'{s}|{ef:0{f.e}b}|{mf:0{f.m}b}' if f.m else f'{s}|{ef:0{f.e}b}|'


def property_rows():
    rows = []
    for k, f in FORMATS.items():
        rows.append((f.name, f'1/{f.e}/{f.m}', f.bias, f.max, f.min_normal, f.min_subnormal, f.eps,
                     f.binades, (f.m + 1) * math.log10(2)))
    return rows


def same_value_table(values=(math.pi, 0.1, 1 / 3, 1000.7, 70000.0, 1e-5, 3e-8),
                     fmts=('fp32', 'tf32', 'fp16', 'bf16', 'e4m3', 'e5m2', 'e2m1')):
    x = np.array(values, dtype=np.float64)
    return {k: quantize(x, k).tolist() for k in fmts}


if __name__ == '__main__':
    print(f"{'format':10s} {'S/E/M':7s} {'bias':>4s} {'max':>10s} {'min normal':>11s} {'min subn.':>10s} "
          f"{'eps':>9s} {'binades':>7s} {'digits':>6s}")
    for r in property_rows():
        print(f"{r[0]:10s} {r[1]:7s} {r[2]:4d} {r[3]:10.4g} {r[4]:11.4g} {r[5]:10.4g} {r[6]:9.3g} {r[7]:7.1f} {r[8]:6.1f}")
    print('\nsame value, every format (RNE):')
    t = same_value_table()
    vals = (math.pi, 0.1, 1 / 3, 1000.7, 70000.0, 1e-5, 3e-8)
    print('value      ' + ' '.join(f'{k:>11s}' for k in t))
    for i, v in enumerate(vals):
        print(f'{v:<10.6g} ' + ' '.join(f'{t[k][i]:11.6g}' for k in t))
    print('\nbit patterns of 0.1:')
    for k in ('fp32', 'bf16', 'fp16', 'e4m3', 'e5m2', 'e2m1'):
        q = float(quantize(np.array([0.1]), k)[0])
        print(f'  {k:5s} {to_bits(q, k):>36s} = {q:.6g}')
    print('\ntorch casts of [500, -1e5, 1e-3, inf]:')
    x = torch.tensor([500.0, -1e5, 1e-3, float('inf')])
    for k in ('bf16', 'fp16', 'e4m3', 'e5m2'):
        print(f'  {k:5s}', x.to(TORCH_DTYPES[k]).float().tolist())
