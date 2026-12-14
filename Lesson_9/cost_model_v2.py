"""
Rung 9a — one model, composed from the eight below it, carrying error bars.

Every previous rung produced a number and an error. This file is where those
errors have to compose, and composition is the part nobody does. A model that
predicts 4.1 ms is untestable. A model that predicts 4.1 ms +/- 0.6 ms is a
claim you can be wrong about, which is the only kind worth making.

The parameters below are not free. Every one of them has a rung it came from,
and if you find yourself tuning one to make a prediction fit, you have stopped
modelling and started curve-fitting. Note it in the log if you do it anyway.

    python cost_model_v2.py --show-provenance
    python cost_model_v2.py --predict --batch 32 --kv-len 4096
"""

import argparse
import math
import sys
from dataclasses import dataclass, field
from typing import Optional, Tuple

sys.path.insert(0, "../rung1")
sys.path.insert(0, "../rung7")
sys.path.insert(0, "../rung8")


@dataclass
class Estimate:
    """A value with a relative uncertainty. Keep them together or you will
    quietly report false precision in the capstone."""
    value: float
    rel_err: float = 0.0

    @property
    def lo(self):
        return self.value * (1 - self.rel_err)

    @property
    def hi(self):
        return self.value * (1 + self.rel_err)

    def __repr__(self):
        return f"{self.value:.4g} +/- {self.rel_err*100:.0f}%"


def combine(*est: Estimate, correlated: bool = False) -> Estimate:
    """Combine uncertainties for a sum of terms.

    Two rules, and choosing between them is a modelling decision you must
    justify, not a detail. Bandwidth error and overhead error come from
    different rungs and different measurements; the KV term and the weight
    term share a bandwidth estimate and therefore do not.

    Implement both branches and say, in your write-up, which you used where.
    """
    # TODO
    raise NotImplementedError


def scale(e: Estimate, k: float) -> Estimate:
    return Estimate(e.value * k, e.rel_err)


# ---------------------------------------------------------------------------

@dataclass
class Hardware:
    name: str
    peak_bw: Estimate            # rung 2
    peak_flops: Estimate         # rung 2
    hbm_bytes: int
    step_overhead_s: Estimate    # rung 3
    hourly_usd: float            # your cloud quote, dated
    n_devices: int = 1
    link_bw: float = 0.0         # rung 8, if n_devices > 1
    link_latency_s: float = 0.0


@dataclass
class Deployment:
    weight_bits: int = 16
    kv_bits: int = 16
    kernel_efficiency: Estimate = field(
        default_factory=lambda: Estimate(1.0, 0.0))   # rung 5
    speculation: Optional[dict] = None                # rung 7
    shard: str = "none"                               # rung 8: none|tp|ep
    page_size: int = 16                               # rung 6
    chunk: int = 512                                  # rung 6


PROVENANCE = {
    "peak_bw": "rung 2, measured read+write bandwidth at >1 GB working set",
    "peak_flops": "rung 2, measured at 8192^3 bf16",
    "step_overhead_s": "rung 3, host gap plus intra-module gap at batch 1",
    "kernel_efficiency": "rung 5, achieved bandwidth of your attention kernel "
                         "as a fraction of peak",
    "kv_bytes_per_token": "rung 1, derived",
    "active_params": "rung 1, derived; rung 8 for MoE distinct-expert scaling",
    "accept_rate": "rung 7, measured on your workload, not quoted",
    "collective_s": "rung 8, analytic from published link numbers — state "
                    "which interconnect you assumed",
    "usable_kv_bytes": "rung 6, HBM minus weights minus activation headroom",
}


# --- the model. YOUR WORK. -------------------------------------------------

def weight_bytes(cfg, dep: Deployment, n_tokens: int = 1) -> Estimate:
    """Weight bytes read per forward pass.

    Dense: independent of batch. MoE: rung 8's distinct-expert curve, which
    means this is NOT independent of batch and treating it as such is the
    single largest error you can make here.
    """
    # TODO
    raise NotImplementedError


def kv_bytes(cfg, dep: Deployment, batch: int, kv_len: int) -> Estimate:
    """KV bytes read per decode step. Scales with batch; weights do not.
    That asymmetry is the source of every knee in this ladder."""
    # TODO
    raise NotImplementedError


def step_time(cfg, hw: Hardware, dep: Deployment, batch: int, kv_len: int,
              prefill_tokens: int = 0) -> Estimate:
    """Seconds for one forward pass, with error bars.

    Terms, each with its provenance:
      max(bytes / bw, flops / flops_peak)   rungs 1 and 2
      / kernel_efficiency                   rung 5
      + fixed overhead                      rung 3
      + collective time                     rung 8, zero if n_devices == 1

    The `max` is where correlated and uncorrelated errors meet, and it is not
    obvious what the error bar on a max should be. Decide, and justify.
    """
    # TODO
    raise NotImplementedError


def decode_throughput(cfg, hw, dep, batch, kv_len) -> Estimate:
    """Tokens per second at this operating point, including speculation if
    configured. Rung 7 gives expected tokens per iteration; do not forget that
    the draft's own steps and KV are real costs."""
    # TODO
    raise NotImplementedError


def max_batch(cfg, hw, dep, kv_len) -> int:
    """Largest batch whose weights, activations and KV fit. Rung 6."""
    # TODO
    raise NotImplementedError


def show_provenance():
    print("Every parameter, and the rung that produced it:\n")
    for k, v in PROVENANCE.items():
        print(f"  {k:<22} {v}")
    print("\nIf a parameter is not on this list, it does not belong in the "
          "model. If one on this list has no measurement behind it yet, the "
          "capstone is not ready to be validated.")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--show-provenance", action="store_true")
    a = ap.parse_args()
    if a.show_provenance:
        show_provenance()
    else:
        print(__doc__)
