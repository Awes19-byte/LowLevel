"""
Rung 7a — the economics of speculative decoding, on paper.

Speculation is not a compression trick or a smarter sampler. It is an
arbitrage on the gap between arithmetic intensity and the ridge point. Decode
at batch 1 runs at roughly 1 FLOP per byte against a ridge point near 200, so
the target model can score dozens of tokens for very nearly the price of one.
Speculation spends that surplus. When the surplus is gone — long draft, large
batch, long context — so is the win, and no amount of draft-model quality
brings it back.

Everything below is closed form. Fill the TODOs, then run --check, which
verifies your functions against limits you can reason about without a GPU.

    python spec_model.py --check
    python spec_model.py --sweep --alpha 0.7 --cost-ratio 0.06
"""

import argparse
import math


# --- the acceptance model --------------------------------------------------

def expected_tokens(alpha: float, gamma: int) -> float:
    """Expected tokens emitted per target forward pass.

    Draft proposes `gamma` tokens autoregressively. The target scores all of
    them plus one more position in a single pass, then accepts a prefix under
    modified rejection sampling. Assume acceptance of each draft token is
    independent with probability `alpha`.

    Derive it. Two lines: write P(at least k accepted), sum for the
    expectation, then add the token the target contributes regardless of
    whether the prefix was fully accepted or was cut short.

    Sanity conditions your formula must satisfy, and which --check will test:
      gamma = 0          -> exactly 1
      alpha = 1          -> exactly gamma + 1
      alpha -> 0         -> 1
      monotone increasing in both arguments
    """
    # TODO
    raise NotImplementedError


def accept_pmf(alpha: float, gamma: int):
    """P(exactly k draft tokens accepted), k = 0..gamma.

    You will need this to compare against a measured histogram, and the
    comparison is more informative than comparing means. Must sum to 1.
    """
    # TODO
    raise NotImplementedError


# --- the cost model --------------------------------------------------------

def draft_cost_ratio(draft_params, target_params, draft_kv_bpt, target_kv_bpt,
                     kv_len, batch, dtype_bytes=2):
    """Cost of one draft decode step as a fraction of one target decode step.

    Both are memory bound at small batch, so this is a ratio of bytes, not of
    parameters. People quote it as the parameter ratio and are wrong at long
    context, because the two models' KV caches do not scale together.
    """
    # TODO
    raise NotImplementedError


def verify_cost(gamma, batch, kv_len, params, kv_bpt, peak_bw, peak_flops,
                dtype_bytes=2):
    """Cost of the target's verification pass, in units of one plain target
    decode step at the same batch and context.

    The verification pass processes batch * (gamma + 1) tokens. Its bytes are
    unchanged — the same weights, the same KV. Its FLOPs are multiplied by
    (gamma + 1).

    So this returns 1.0 while the pass stays memory bound, and grows linearly
    once it does not. Finding where that transition happens is the whole point
    of the rung.
    """
    # TODO
    raise NotImplementedError


def speedup(alpha, gamma, cost_ratio, verify=1.0):
    """Latency speedup versus plain autoregressive decode.

    Numerator: tokens per iteration. Denominator: cost of one iteration in
    units of a plain decode step — gamma draft steps plus the verification.

    Note what is missing and decide whether it should be: rollback of rejected
    KV entries, the draft model's own KV growth, and the cost of running the
    draft's sampling. Add them if you think they matter, but say so.
    """
    # TODO
    raise NotImplementedError


def best_gamma(alpha, cost_ratio, verify_fn=None, gmax=16):
    """The gamma that maximises speedup. No closed form; search it.

    Predict the qualitative shape first: as alpha rises, does optimal gamma go
    up or down? As cost_ratio rises? One of those answers is obvious and one
    is worth thinking about.
    """
    # TODO
    raise NotImplementedError


def breakeven_alpha(gamma, cost_ratio, verify=1.0):
    """Acceptance rate below which speculation is a net loss at this gamma."""
    # TODO
    raise NotImplementedError


def batch_where_speculation_dies(alpha, gamma, params, kv_bpt, kv_len,
                                 peak_bw, peak_flops, dtype_bytes=2):
    """Smallest batch at which speculation stops paying.

    Derive the condition symbolically. The verification pass is free while
        batch * (gamma + 1) * 2 * params / peak_flops  <  bytes / peak_bw
    and `bytes` itself depends on batch. Solve for batch. You will get a
    closed form, and its structure — in particular what happens as kv_len
    grows — is the answer to a question rung 6 left open.
    """
    # TODO
    raise NotImplementedError


# --- self-checks -----------------------------------------------------------

def check():
    ok = True

    def t(name, cond):
        nonlocal ok
        ok &= cond
        print(f"  [{'PASS' if cond else 'FAIL'}] {name}")

    try:
        t("gamma=0 emits exactly 1", abs(expected_tokens(0.7, 0) - 1) < 1e-9)
        t("alpha=1 emits gamma+1", abs(expected_tokens(1.0, 5) - 6) < 1e-6)
        t("alpha->0 emits 1", abs(expected_tokens(1e-9, 5) - 1) < 1e-6)
        t("monotone in alpha",
          all(expected_tokens(a, 4) < expected_tokens(a + .05, 4)
              for a in [.1, .3, .5, .7, .85]))
        t("monotone in gamma",
          all(expected_tokens(.8, g) < expected_tokens(.8, g + 1)
              for g in range(0, 8)))
        t("bounded by gamma+1", expected_tokens(.9, 6) <= 7 + 1e-9)
    except NotImplementedError:
        print("  expected_tokens not implemented")
        return

    try:
        for a in (0.2, 0.6, 0.95):
            p = accept_pmf(a, 5)
            t(f"pmf sums to 1 (alpha={a})", abs(sum(p) - 1) < 1e-9)
            t(f"pmf mean matches expected_tokens (alpha={a})",
              abs(sum(k * pk for k, pk in enumerate(p)) + 1
                  - expected_tokens(a, 5)) < 1e-6)
    except NotImplementedError:
        print("  accept_pmf not implemented")

    try:
        t("speedup = 1 at gamma=0", abs(speedup(.7, 0, .05) - 1) < 1e-6)
        t("free draft, perfect accept -> gamma+1",
          abs(speedup(1.0, 4, 0.0) - 5) < 1e-6)
        t("expensive draft is a loss", speedup(.5, 4, 0.5) < 1.0)
        be = breakeven_alpha(4, .05)
        t("breakeven is a genuine crossing",
          speedup(be - .02, 4, .05) < 1.0 < speedup(be + .02, 4, .05))
    except NotImplementedError:
        print("  speedup / breakeven not implemented")

    print("\n" + ("all self-checks passed" if ok else "not yet"))


def sweep(alpha, cost_ratio):
    print(f"alpha={alpha}  cost_ratio={cost_ratio}\n")
    print(f"{'gamma':>6}{'E[tokens]':>12}{'speedup':>10}")
    for g in range(0, 13):
        print(f"{g:>6}{expected_tokens(alpha, g):>12.3f}"
              f"{speedup(alpha, g, cost_ratio):>10.3f}")
    print(f"\nbest gamma: {best_gamma(alpha, cost_ratio)}")
    print(f"\n{'alpha':>7}{'best g':>8}{'speedup':>10}{'breakeven a':>13}")
    for a in [.3, .4, .5, .6, .7, .8, .9, .95]:
        g = best_gamma(a, cost_ratio)
        print(f"{a:>7.2f}{g:>8}{speedup(a, g, cost_ratio):>10.3f}"
              f"{breakeven_alpha(g, cost_ratio):>13.3f}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--sweep", action="store_true")
    ap.add_argument("--alpha", type=float, default=0.7)
    ap.add_argument("--cost-ratio", type=float, default=0.06)
    a = ap.parse_args()
    if a.check:
        check()
    elif a.sweep:
        sweep(a.alpha, a.cost_ratio)
    else:
        print(__doc__)
