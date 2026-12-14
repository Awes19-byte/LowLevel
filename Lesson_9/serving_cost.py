"""
Rung 9b — dollars per million tokens, subject to a latency SLO.

Throughput is not the objective. Goodput is: tokens delivered inside the SLO.
A configuration that doubles throughput while pushing p99 inter-token latency
past your target has a goodput of zero and an infinite cost per token, and
every serving benchmark that reports tokens per second without a latency
constraint is quietly assuming its SLO is infinite.

    python serving_cost.py --floor
    python serving_cost.py --sweep --itl-ms 40 --ttft-ms 800
    python serving_cost.py --pareto
"""

import argparse
import itertools
import sys

sys.path.insert(0, "../rung6")

import cost_model_v2 as m


# --- the objective. YOUR WORK. --------------------------------------------

def usd_per_million(hourly_usd: float, goodput_tok_s: float) -> float:
    """The number the whole ladder was building toward."""
    # TODO
    raise NotImplementedError


def cost_floor(cfg, hw, dep, kv_len):
    """The lowest achievable cost per million tokens, ignoring the SLO.

    This is a hard bound from bandwidth and memory capacity alone: no kernel,
    scheduler, or sharding strategy beats it. Derive it from rung 6's
    throughput asymptote and rung 6's memory-capacity cap, whichever binds.

    Compute this before anything else in the rung. Everything you do from here
    is measured as a multiple of it.
    """
    # TODO
    raise NotImplementedError


def goodput(sim_result: dict, ttft_slo_s: float, itl_slo_s: float) -> float:
    """Tokens per second delivered by requests that met BOTH targets.

    Not "mean latency was fine". Per request: its TTFT met the target and its
    mean inter-token latency met the target. Tokens from requests that missed
    either do not count.

    Decide explicitly whether a request that misses by 1% counts for nothing
    or is partially credited, and say which you chose. The two give visibly
    different Pareto frontiers.
    """
    # TODO
    raise NotImplementedError


def evaluate(cfg, hw, dep, workload_rate, ttft_slo_s, itl_slo_s):
    """One configuration end to end: simulate under load, score goodput,
    return cost per million tokens with error bars propagated from
    cost_model_v2."""
    # TODO
    raise NotImplementedError


# --- the search space ------------------------------------------------------

GRID = {
    "weight_bits": [16, 8, 4],
    "kv_bits": [16, 8],
    "batch_cap": [1, 8, 32, 128, 512],
    "speculation": [None, {"gamma": 3}, {"gamma": 5}],
    "chunk": [256, 512, 2048],
    "page_size": [16, 64],
}


def configs():
    keys = list(GRID)
    for vals in itertools.product(*(GRID[k] for k in keys)):
        yield dict(zip(keys, vals))


def pareto(points):
    """Non-dominated set over (p99 latency, cost). Lower is better on both."""
    out = []
    for p in sorted(points, key=lambda z: z["latency"]):
        if not out or p["cost"] < out[-1]["cost"]:
            out.append(p)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--floor", action="store_true")
    ap.add_argument("--sweep", action="store_true")
    ap.add_argument("--pareto", action="store_true")
    ap.add_argument("--itl-ms", type=float, default=40.0)
    ap.add_argument("--ttft-ms", type=float, default=800.0)
    ap.add_argument("--kv-len", type=int, default=2048)
    ap.add_argument("--hourly", type=float, default=2.00,
                    help="your dated cloud quote for this hardware")
    ap.parse_args()
    print(__doc__)
    print("Fill the TODOs in cost_model_v2.py and this file, then wire in "
          "your Hardware and Deployment from rungs 2, 3, 5, 6, 7 and 8.")


if __name__ == "__main__":
    main()
