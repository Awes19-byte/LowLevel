"""Lesson 15 demo: print the numbers the lesson quotes.

usage:  python demo.py            (CPU; ~10 s)
        python demo.py --gpu      (also runs a real FP8 tensor-core GEMM if the GPU has FP8, sm_89+)
"""
import math
import sys

import torch

from mxfp8 import (DelayedScaler, e2m1_round, fp8_per_tensor_roundtrip, heavy_tailed, mx_matmul,
                   mx_roundtrip, mx_scale_exponent, mxfp4_roundtrip, nvfp4_roundtrip,
                   random_hadamard, rel_err, requantize_row_to_col, rht_blocks)


def main(gpu: bool = False):
    g = torch.Generator().manual_seed(0)

    print("1) Scale rounding for one block whose max is 500 (E4M3 max = 448)")
    x = torch.linspace(-3, 3, 32)
    x[0] = 500.0
    for r in ("floor", "rceil"):
        y = mx_roundtrip(x, rounding=r)
        print(f"   {r:5s}: 500 -> {float(y[0]):6.1f}  ({100 * (float(y[0]) - 500) / 500:+.1f}%)")
    xb = torch.randn(100_000, 32, generator=g) * torch.exp2(torch.rand(100_000, 1, generator=g) * 20 - 10)
    amax = xb.abs().amax(-1, keepdim=True)
    clip = float((amax / torch.exp2(mx_scale_exponent(amax, 448.0, "floor")) > 448).float().mean())
    print(f"   floor clips the max of {100 * clip:.1f}% of blocks (theory log2(2/1.75) = {100 * math.log2(2 / 1.75):.1f}%)")

    print("2) Gradient-like tensor (rows spread over many binades): which FP8 element type?")
    gr = torch.randn(4096, 1024, generator=g) * torch.exp(torch.randn(4096, 1, generator=g) * 2) * 1e-6
    for name, el in (("E4M3", torch.float8_e4m3fn), ("E5M2", torch.float8_e5m2)):
        mx = mx_roundtrip(gr, elem=el)
        pt = fp8_per_tensor_roundtrip(gr, elem=el)
        z = float(((pt == 0) & (gr != 0)).float().mean())
        print(f"   {name}: MX rel err {rel_err(mx, gr):.4f} | per-tensor rel err {rel_err(pt, gr):.4f}, "
              f"flushed to zero {100 * z:.1f}%")

    print("3) Y = X W^T with outlier channels and tokens of very different size: error per token")
    X = heavy_tailed((2048, 2048), seed=11)
    W = torch.randn(1024, 2048, generator=g) * 0.02
    ref = X.double() @ W.double().T

    def per_row(Y):
        e = (Y.double() - ref).norm(dim=1) / ref.norm(dim=1)
        return float(e.median()), float(e.max())
    rows = {"BF16": X.bfloat16().float() @ W.bfloat16().float().T,
            "FP8 per-tensor": fp8_per_tensor_roundtrip(X) @ fp8_per_tensor_roundtrip(W).T,
            "MXFP8 (1x32)": mx_matmul(X, W)}
    for k, Y in rows.items():
        med, worst = per_row(Y)
        print(f"   {k:15s} median {med:.2e}   worst token {worst:.2e}")

    print("4) Transposes: re-quantize column-wise from BF16 vs from the row-wise FP8 copy")
    for name, T in (("Gaussian", torch.randn(1024, 1024, generator=g)), ("heavy-tailed", heavy_tailed((1024, 1024), seed=5))):
        direct, via = mx_roundtrip(T, axis=0), requantize_row_to_col(T)
        print(f"   E4M3 {name:12s}: direct {rel_err(direct, T):.4e}  via row copy {rel_err(via, T):.4e}  "
              f"elements that differ {100 * float((direct != via).float().mean()):.2f}%")
    T = torch.randn(1024, 1024, generator=g)
    d = mxfp4_roundtrip(T.T.contiguous()).T
    v = mxfp4_roundtrip(mxfp4_roundtrip(T).T.contiguous()).T
    print(f"   FP4  Gaussian    : direct {rel_err(d, T):.4e}  via row copy {rel_err(v, T):.4e}  "
          f"elements that differ {100 * float((d != v).float().mean()):.1f}%")

    print("5) 16-value blocks with one 9.0 outlier: MXFP4 vs NVFP4 vs NVFP4 + random Hadamard")
    B = torch.randn(4096, 16, generator=g)
    B[:, 3] = 9.0
    B = B.reshape(1, -1)
    R = random_hadamard(16, seed=0)
    Br = rht_blocks(B, R)
    out = {"MXFP4 (E8M0 scale)": mxfp4_roundtrip(B, block=16),
           "NVFP4 (E4M3 scale)": nvfp4_roundtrip(B),
           "NVFP4 + RHT": rht_blocks(nvfp4_roundtrip(Br), R.T)}
    zeros = {"MXFP4 (E8M0 scale)": out["MXFP4 (E8M0 scale)"], "NVFP4 (E4M3 scale)": out["NVFP4 (E4M3 scale)"],
             "NVFP4 + RHT": nvfp4_roundtrip(Br)}
    ref_z = {"NVFP4 + RHT": Br}
    for k, y in out.items():
        q, base = zeros[k], ref_z.get(k, B)
        print(f"   {k:19s} rel err {rel_err(y, B):.4f}   values flushed to zero "
              f"{100 * float(((q == 0) & (base != 0)).float().mean()):.0f}%")
    s = e2m1_round(torch.full((200_000,), 0.2), stochastic=True, generator=torch.Generator().manual_seed(0))
    print(f"   rounding 0.2 onto E2M1: nearest -> {float(e2m1_round(torch.tensor([0.2]))):.1f} always; "
          f"stochastic -> mean {float(s.mean()):.4f}")

    print("6) Delayed scaling (history 16) vs current scaling on a 40x outlier at step 150")
    ds = DelayedScaler(history=16)
    for t in range(200):
        xt = torch.randn(4096, generator=torch.Generator().manual_seed(t))
        if t == 150:
            xt[17] = 40.0
        _, clipped, used = ds.cast(xt)
        if t in (149, 150, 151, 166, 167):
            print(f"   step {t}: amax used {used:6.2f}, tensor amax {float(xt.abs().max()):6.2f}, clipped {clipped}")

    if gpu and torch.cuda.is_available() and torch.cuda.get_device_capability() >= (8, 9):
        import torch.nn.functional as F
        a = torch.randn(2048, 2048, device="cuda")
        b = torch.randn(2048, 2048, device="cuda")
        sa, sb = a.abs().amax() / 448, b.abs().amax() / 448                     # decode scales
        a8 = (a / sa).to(torch.float8_e4m3fn)
        b8 = (b / sb).to(torch.float8_e4m3fn).t().contiguous().t()                # column-major B
        y = F.scaled_mm(a8, b8, sa, F.ScalingType.TensorWise, sb, F.ScalingType.TensorWise,
                        output_dtype=torch.float32)
        emu = (a8.float() * sa) @ (b8.float() * sb)
        print(f"7) Real FP8 GEMM on {torch.cuda.get_device_name()}: |tensor core - emulation| / |emulation| = "
              f"{rel_err(y, emu):.2e}")


if __name__ == "__main__":
    main(gpu="--gpu" in sys.argv)
