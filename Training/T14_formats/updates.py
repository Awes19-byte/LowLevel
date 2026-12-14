"""Updates that vanish: bf16 weights, stochastic rounding, Kahan summation, fp32 master weights - and Muon.

Run:  python Training/T14_formats/updates.py

1. race(): w = 1.0 receives +1e-3 one thousand times (exact answer 2.0) under four storage schemes
   (fp32 master, bf16 round-to-nearest, bf16 + stochastic rounding, bf16 + Kahan compensation).
2. muon_relative_update() / muon_step_in_bf16(): Kolibri-1's Muon step (spectral convention, LR 1e-3) and its
   independent weight decay W <- W*(1 - 2^-12), applied to a matrix STORED in bf16. Shapes and init std
   (1/sqrt(d_in)) follow Kolibri-1's tech report; the orthogonal update is a random stand-in.
3. drift(): many Muon steps in a consistent direction: bf16 RNE vs SR vs Kahan, measured against an fp32 master.
"""
import math

import torch


def stochastic_round_to_bf16(x32: torch.Tensor, generator: torch.Generator | None = None) -> torch.Tensor:
    """FP32 -> BF16 with stochastic rounding: add 16 random bits below the bf16 mantissa, then truncate.
    P(round up) = (distance to the lower neighbour) / ULP, so E[result] = x. Same idea as PTX cvt.rs.
    Works for negative numbers too (sign-magnitude bit patterns)."""
    assert x32.dtype == torch.float32
    bits = x32.contiguous().view(torch.int32)
    noise = torch.randint(0, 1 << 16, x32.shape, dtype=torch.int32, device=x32.device, generator=generator)
    return ((bits + noise) & -65536).view(torch.float32).to(torch.bfloat16)   # exact: low 16 bits are zero


sr_to_bf16 = stochastic_round_to_bf16


def kahan_add_(w: torch.Tensor, comp: torch.Tensor, delta: torch.Tensor) -> None:
    """w += delta for a bf16 weight w with a bf16 compensation buffer comp (Kahan summation), in place.
    comp remembers what rounding threw away and feeds it back next time. Arithmetic in fp32 (as in a fused
    optimizer kernel); storage stays bf16, so the cost is one extra bf16 tensor (2 bytes/param)."""
    y = delta.float() + comp.float()                 # what we want to add, including the debt from earlier steps
    t = (w.float() + y).to(torch.bfloat16)           # the rounded new weight
    comp.copy_((y - (t.float() - w.float())).to(torch.bfloat16))   # what got lost this time
    w.copy_(t)


def race(delta=1e-3, steps=1000, w0=1.0, n=1, seed=0, every=10):
    """Add `delta` to a weight `steps` times with four storage schemes. Returns trajectories (every `every`
    steps) and the final values. With n > 1 the SR result is also averaged over n independent weights."""
    g = torch.Generator().manual_seed(seed)
    master = torch.full((n,), w0, dtype=torch.float32)
    rne = master.to(torch.bfloat16)
    sr = master.to(torch.bfloat16)
    kw, kc = master.to(torch.bfloat16), torch.zeros(n, dtype=torch.bfloat16)
    d = torch.full((n,), delta, dtype=torch.float32)
    traj = {'fp32 master': [], 'bf16 RNE': [], 'bf16 SR': [], 'bf16 Kahan': []}
    for i in range(steps):
        master += d
        rne = (rne.float() + d).to(torch.bfloat16)
        sr = stochastic_round_to_bf16(sr.float() + d, g)
        kahan_add_(kw, kc, d)
        if (i + 1) % every == 0:
            for k, v in zip(traj, (master, rne, sr, kw)):
                traj[k].append(v[0].item())
    final = {'exact': w0 + steps * delta, 'fp32 master': master[0].item(), 'bf16 RNE': rne[0].item(),
             'bf16 SR': sr[0].item(), 'bf16 SR mean': sr.float().mean().item(),
             'bf16 SR std': sr.float().std().item() if n > 1 else 0.0, 'bf16 Kahan': kw[0].item()}
    return traj, final


def muon_relative_update(d_out, d_in, lr=1e-3):
    """Per-element RMS of Kolibri's spectral Muon update (singular values 1, times sqrt(d_out/d_in), times lr)
    divided by the RMS of a weight initialised with std 1/sqrt(d_in)."""
    upd_rms = lr * (d_out / d_in) ** 0.5 / max(d_out, d_in) ** 0.5   # an orthogonal [d_out, d_in] has RMS 1/sqrt(max)
    return upd_rms / d_in ** -0.5


def muon_step_in_bf16(d_out, d_in, lr=1e-3, wd=2 ** -12, seed=0):
    """Apply one Kolibri-sized Muon step (decay + orthogonal update) to a matrix STORED in bf16 (RNE).
    Returns the fraction of elements that change and how much of the intended update actually lands."""
    g = torch.Generator().manual_seed(seed)
    W = (torch.randn(d_out, d_in, generator=g) * d_in ** -0.5).to(torch.bfloat16)
    Q, _ = torch.linalg.qr(torch.randn(max(d_out, d_in), min(d_out, d_in), generator=g))
    O = (Q if d_out >= d_in else Q.T) * (d_out / d_in) ** 0.5
    intended = -wd * W.float() - lr * O
    decay_only = (W.float() * (1 - wd)).to(torch.bfloat16)
    W_new = (W.float() + intended).to(torch.bfloat16)
    applied = W_new.float() - W.float()
    cos = torch.nn.functional.cosine_similarity(applied.flatten(), intended.flatten(), dim=0).item()
    return {'changed': (W_new != W).float().mean().item(), 'decay_changed': (decay_only != W).float().mean().item(),
            'norm_ratio': (applied.norm() / intended.norm()).item(), 'cosine': cos}


def drift(steps=100, d_out=512, d_in=2560, lr=1e-3, wd=2 ** -12, seed=0):
    """`steps` Muon steps in ONE fixed direction (momentum 0.95 makes consecutive updates highly correlated),
    plus independent decay, on a Kolibri expert gate/up-shaped matrix. Returns, for each storage scheme, the
    error against the fp32 master divided by how far the master moved (0 = perfect, 1 = as bad as not moving)."""
    g = torch.Generator().manual_seed(seed)
    W0 = (torch.randn(d_out, d_in, generator=g) * d_in ** -0.5).to(torch.bfloat16)
    Q, _ = torch.linalg.qr(torch.randn(max(d_out, d_in), min(d_out, d_in), generator=g))
    upd = -lr * (Q if d_out >= d_in else Q.T) * (d_out / d_in) ** 0.5       # spectral Muon update, fixed
    master, rne, sr = W0.float(), W0.clone(), W0.clone()
    kw, kc = W0.clone(), torch.zeros_like(W0)
    gs = torch.Generator().manual_seed(seed + 1)
    for _ in range(steps):
        master = master * (1 - wd) + upd
        rne = (rne.float() * (1 - wd) + upd).to(torch.bfloat16)
        sr = stochastic_round_to_bf16(sr.float() * (1 - wd) + upd, gs)
        kahan_add_(kw, kc, kw.float() * -wd + upd)
    moved = (master - W0.float()).norm()
    return {k: ((v.float() - master).norm() / moved).item() for k, v in
            (('bf16 RNE', rne), ('bf16 + SR', sr), ('bf16 + Kahan', kw))}


if __name__ == '__main__':
    torch.set_num_threads(4)
    _, f = race(n=1000)
    print('w = 1.0, +1e-3 x 1000 (exact 2.0):')
    for k, v in f.items():
        print(f'  {k:14s} {v:.5f}')
    print(f'\nbf16 half-ULP at 1.0 = 2^-8 = {2 ** -8:.3g}; smallest relative half-ULP 2^-9 = {2 ** -9:.3g}')
    print('\nKolibri-1 shapes, one Muon step (LR 1e-3, spectral) + decay 2^-12, weights stored in bf16:')
    for name, (o, i) in {'expert gate/up 512x2560': (512, 2560), 'expert down 2560x512': (2560, 512),
                         'attention Q 6144x2560': (6144, 2560)}.items():
        s = muon_step_in_bf16(o, i)
        print(f'  {name:24s} relative update {muon_relative_update(o, i):.3g}; elements changed {s["changed"]:.1%}'
              f' (decay alone {s["decay_changed"]:.1%}); cosine(applied, intended) {s["cosine"]:.2f}, '
              f'|applied|/|intended| {s["norm_ratio"]:.2f}')
    print('\nerror vs fp32 master / distance the master moved, expert gate/up, consistent Muon direction:')
    for n in (10, 100, 1000):
        print(f'  after {n:4d} steps: ' + ', '.join(f'{k} {v:.3f}' for k, v in drift(n).items()))
