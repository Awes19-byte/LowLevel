"""
Rung 6c — the driver.

A discrete-event loop over the scheduler, with step time supplied by your
rung 1 cost model and rung 2 hardware constants. The simulator IS the
prediction; `--validate` is the measurement.

    python run_sim.py --policy static --rate 4 --n 200
    python run_sim.py --sweep
    python run_sim.py --validate            # needs a GPU and rung 3

Rung 1 gave you bytes and flops. Rung 2 gave you achieved bandwidth and peak
compute. Rung 3 gave you the fixed overhead per step. This file is where those
three numbers stop being trivia and start predicting a serving system.
"""

import argparse
import json
import random
import statistics
import sys

sys.path.insert(0, "../Lesson_1")

from paged_kv import PagePool, PoolExhausted
from scheduler import POLICIES, Request, Batch


# --- the cost model hookup. YOUR WORK. -------------------------------------

class StepCost:
    """Seconds for one forward pass containing this batch.

    Do not fit this to measurements. Derive it, then check it.

      bytes  = weights (once, regardless of batch)
             + KV read for every token every sequence attends over
             + activations
      flops  = 2 * active_params * n_tokens + attention terms
      time   = max(bytes / peak_bw, flops / peak_flops) + fixed_overhead

    The `max` is the roofline. The fixed overhead is rung 3's host gap plus
    intra-module gap, and it is not negligible at small batch — leaving it out
    is the most common way to build a simulator that predicts a knee in the
    wrong place.
    """

    def __init__(self, cfg, peak_bw, peak_flops, overhead_s, dtype="bf16"):
        self.cfg = cfg
        self.peak_bw = peak_bw
        self.peak_flops = peak_flops
        self.overhead = overhead_s
        self.dtype = dtype

    def bytes_for(self, b: Batch) -> float:
        # TODO
        raise NotImplementedError

    def flops_for(self, b: Batch) -> float:
        # TODO
        raise NotImplementedError

    def __call__(self, b: Batch) -> float:
        # TODO
        raise NotImplementedError


# --- workload --------------------------------------------------------------

def poisson_workload(n, rate, seed=0, prompt=(64, 2048), out=(16, 512),
                     long_tail=0.05):
    """Poisson arrivals, lognormal-ish lengths, plus a few very long prompts.

    The long tail is not decoration. A workload with uniform lengths hides
    exactly the pathologies this rung is about.
    """
    rng = random.Random(seed)
    t, reqs = 0.0, []
    for i in range(n):
        t += rng.expovariate(rate)
        if rng.random() < long_tail:
            p = rng.randint(4096, 16384)
        else:
            p = int(min(prompt[1], max(prompt[0],
                        rng.lognormvariate(6.0, 0.9))))
        o = int(min(out[1], max(out[0], rng.lognormvariate(4.5, 0.8))))
        reqs.append(Request(i, t, p, o))
    return reqs


# --- the loop --------------------------------------------------------------

def simulate(reqs, policy_cls, cost, pool_kw, max_seqs, max_batched_tokens,
             max_steps=2_000_000, **pkw):
    pool = PagePool(**pool_kw)
    pol = policy_cls(pool, max_seqs=max_seqs,
                     max_batched_tokens=max_batched_tokens, **pkw)
    pending = sorted(reqs, key=lambda r: r.arrival)
    now, i, steps = 0.0, 0, 0
    util = []

    while (i < len(pending)) or not pol.idle:
        while i < len(pending) and pending[i].arrival <= now:
            pol.arrive(pending[i])
            i += 1
        b = pol.build(now)
        if b.empty:
            if i < len(pending):
                now = max(now, pending[i].arrival)
                continue
            break
        dt = cost(b)
        now += dt
        pol.commit(b, now)
        pol.retire(now)
        util.append(pool.used_pages / pool.n_pages)
        steps += 1
        if steps > max_steps:
            break

    done = [r for r in reqs if r.finish is not None]
    if not done:
        return None
    ttft = sorted(r.ttft - r.arrival for r in done if r.ttft)
    e2e = sorted(r.finish - r.arrival for r in done)
    gen = sum(r.generated for r in done)
    itl = [(r.finish - r.ttft) / max(r.generated - 1, 1)
           for r in done if r.ttft and r.generated > 1]

    def pct(xs, q):
        return xs[min(len(xs) - 1, int(q * len(xs)))] if xs else float("nan")

    return dict(
        n_done=len(done), steps=steps, wall=now,
        throughput=gen / now,
        ttft_p50=pct(ttft, .5), ttft_p99=pct(ttft, .99),
        itl_mean=statistics.mean(itl) if itl else float("nan"),
        itl_p99=pct(sorted(itl), .99),
        e2e_p50=pct(e2e, .5), e2e_p99=pct(e2e, .99),
        util_mean=statistics.mean(util) if util else 0.0,
        peak_pages=pool.peak_used,
        preemptions=sum(r.preemptions for r in reqs),
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--policy", default="static", choices=list(POLICIES))
    ap.add_argument("--rate", type=float, default=4.0)
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--max-seqs", type=int, default=256)
    ap.add_argument("--max-batched-tokens", type=int, default=8192)
    ap.add_argument("--page-size", type=int, default=16)
    ap.add_argument("--kv-gb", type=float, default=12.0,
                    help="HBM left for KV after weights and activations")
    ap.add_argument("--peak-bw", type=float, required=False,
                    help="bytes/sec, from rung 2")
    ap.add_argument("--peak-flops", type=float, required=False)
    ap.add_argument("--overhead-us", type=float, default=300.0,
                    help="fixed per-step overhead, from rung 3")
    ap.add_argument("--sweep", action="store_true")
    args = ap.parse_args()

    import cost_model as cm
    cfg = cm.LLAMA_3_2_1B
    bpt = cm.kv_bytes_per_token(cfg)
    n_pages = int(args.kv_gb * 1e9 / (args.page_size * bpt))
    pool_kw = dict(n_pages=n_pages, page_size=args.page_size,
                   bytes_per_token=bpt)
    cost = StepCost(cfg, args.peak_bw, args.peak_flops,
                    args.overhead_us / 1e6)

    print(f"kv bytes/token {bpt:,}   pages {n_pages:,}   "
          f"token capacity {n_pages*args.page_size:,}")

    if args.sweep:
        print(f"\n{'policy':<12}{'rate':>7}{'tok/s':>10}{'TTFT p50':>10}"
              f"{'TTFT p99':>10}{'ITL':>9}{'util':>7}")
        for name in POLICIES:
            for rate in [1, 2, 4, 8, 16, 32, 64]:
                reqs = poisson_workload(args.n, rate)
                try:
                    r = simulate(reqs, POLICIES[name], cost, pool_kw,
                                 args.max_seqs, args.max_batched_tokens)
                except NotImplementedError:
                    print(f"{name:<12}  not implemented")
                    break
                if not r:
                    continue
                print(f"{name:<12}{rate:>7}{r['throughput']:>10.1f}"
                      f"{r['ttft_p50']*1e3:>9.0f}m{r['ttft_p99']*1e3:>9.0f}m"
                      f"{r['itl_mean']*1e3:>8.1f}m{r['util_mean']:>7.2f}")
        return

    reqs = poisson_workload(args.n, args.rate)
    r = simulate(reqs, POLICIES[args.policy], cost, pool_kw,
                 args.max_seqs, args.max_batched_tokens)
    print(json.dumps(r, indent=2))


if __name__ == "__main__":
    main()
