"""
Rung 8b — sharding semantics on a fake mesh, collective cost on paper.

You have one GPU, so you cannot measure multi-device performance. You can do
the two things that actually matter:

  1. Get the sharding SEMANTICS right and find out exactly which collectives
     XLA inserts, and at what message sizes. That is checkable on a fake
     8-device CPU mesh and it is not an approximation — the collective
     inventory is the same program you would run on real hardware.

  2. Cost those collectives analytically, using published link bandwidths, and
     fold the result into rung 1's model.

What you cannot get this way is contention, overlap with compute, and the ugly
tail of real interconnects. Say so in your write-up rather than pretending the
numbers are measurements.

Run with a forced device count:

    XLA_FLAGS=--xla_force_host_platform_device_count=8 python sharding.py --tp
    XLA_FLAGS=--xla_force_host_platform_device_count=8 python sharding.py --ep
    python sharding.py --cost
"""

import argparse
import collections
import os
import re

import jax
import jax.numpy as jnp
from jax.sharding import NamedSharding, PartitionSpec as P

import moe


# --- collective inventory --------------------------------------------------

COLL = re.compile(r"=\s*(\S+)\s+(all-reduce|all-gather|all-to-all|"
                  r"reduce-scatter|collective-permute)(?:-start|-done)?\(")


def inventory(compiled_text):
    """Every collective XLA inserted, with the shape it operates on."""
    out = collections.Counter()
    for line in compiled_text.splitlines():
        m = COLL.search(line)
        if m:
            out[(m.group(2), m.group(1))] += 1
    return out


def show(label, fn, args, in_sh, out_sh):
    f = jax.jit(fn, in_shardings=in_sh, out_shardings=out_sh)
    txt = f.lower(*args).compile().as_text()
    inv = inventory(txt)
    print(f"\n=== {label} ===")
    if not inv:
        print("  no collectives")
    for (op, shape), n in sorted(inv.items()):
        print(f"  {op:<20} x{n:<3} {shape}")
    return inv, txt


# --- the analytical model. YOUR WORK. -------------------------------------

def allreduce_bytes(msg_bytes: float, n_devices: int) -> float:
    """Bytes each device sends in a ring all-reduce of a msg_bytes buffer.

    A ring all-reduce is a reduce-scatter followed by an all-gather. Work out
    how many chunks each phase moves and you get a factor that is NOT 1 and
    NOT n_devices. Getting this factor wrong is the standard way to
    under-predict tensor-parallel cost by 2x.
    """
    # TODO
    raise NotImplementedError


def alltoall_bytes(msg_bytes: float, n_devices: int) -> float:
    """Bytes each device sends in an all-to-all where it holds msg_bytes
    destined for all devices including itself."""
    # TODO
    raise NotImplementedError


def collective_time(payload_bytes, n_devices, link_bw, latency_s):
    """Seconds. Two terms: a per-hop latency term that scales with the number
    of steps in the algorithm, and a bandwidth term.

    At decode batch sizes the messages are tiny — a single all-reduce of
    (batch, d_model) in bf16 at batch 1 is a few kilobytes — so the latency
    term dominates and the bandwidth term is nearly irrelevant. Predict which
    regime you are in before you compute anything.
    """
    # TODO
    raise NotImplementedError


def tp_decode_cost(cfg, batch, n_devices, link_bw, latency_s, dtype_bytes=2):
    """Total collective seconds per decode step under tensor parallelism.

    Count the all-reduces per layer first, and be specific about where they
    sit. Then multiply."""
    # TODO
    raise NotImplementedError


def ep_decode_cost(cfg, batch, n_devices, link_bw, latency_s, top_k,
                   dtype_bytes=2):
    """Total collective seconds per decode step under expert parallelism.

    Two all-to-alls per MoE layer: dispatch and combine. Work out the payload
    each device sends, remembering that top_k multiplies the token count and
    that capacity padding may inflate it further."""
    # TODO
    raise NotImplementedError


def per_device_weight_bytes(total_params, n_devices, strategy, cfg=None,
                            dtype_bytes=2):
    """Memory per device under 'tp' or 'ep'.

    These differ more than people expect, because expert parallelism shards
    only the experts and replicates everything else. For a model that is mostly
    experts that is nearly the same; for one that is not, it is not."""
    # TODO
    raise NotImplementedError


# --- fake-mesh experiments -------------------------------------------------

def tp_experiment(d=512, F=2048, T=8, n=8):
    mesh = jax.make_mesh((n,), ("x",))
    rep = NamedSharding(mesh, P(None, None))
    col = NamedSharding(mesh, P(None, "x"))
    row = NamedSharding(mesh, P("x", None))

    x = jnp.ones((T, d))
    w1 = jnp.ones((d, F))
    w2 = jnp.ones((F, d))

    show("TP MLP (column then row shard)",
         lambda a, b, c: (jax.nn.silu(a @ b) * (a @ b)) @ c,
         (x, w1, w2), (rep, col, row), rep)

    wq = jnp.ones((d, d))
    wo = jnp.ones((d, d))
    show("TP attention projections",
         lambda a, q, o: (a @ q) @ o, (x, wq, wo), (rep, col, row), rep)

    print("\nPredict, then read off above: how many all-reduces per "
          "transformer layer, and what is the payload shape of each? "
          "Multiply by n_layers for the per-step total.")


def ep_experiment(d=256, F=512, n_e=8, T=64, top_k=2, n=8):
    mesh = jax.make_mesh((n,), ("x",))
    rep = NamedSharding(mesh, P(None, None))
    exp3 = NamedSharding(mesh, P("x", None, None))

    key = jax.random.PRNGKey(0)
    cfg = moe.MoEConfig(d_model=d, d_ff=F, n_experts=n_e, top_k=top_k)
    wg, W1, W2 = moe.init(cfg, key)
    x = jax.random.normal(key, (T, d))
    cap = max(1, int(1.25 * T * top_k / n_e))

    show("EP MoE layer (experts sharded over devices)",
         lambda a, g, u, v: moe.moe_dispatched(a, g, u, v, top_k, cap),
         (x, wg, W1, W2), (rep, rep, exp3, exp3), rep)

    print("\nPredict which collective appears and why. The dispatch has to "
          "move each token to whichever device owns its expert, and that is "
          "a data-dependent permutation across devices. Note whether XLA "
          "expressed it as an all-to-all or fell back to something more "
          "expensive — the difference is large and it is why real MoE "
          "implementations write the dispatch by hand.")


def cost_demo():
    print("Fill the analytical functions, then compare TP and EP for a "
          "Mixtral-class model at several batch sizes.\n")
    print("Suggested constants to reason with, all published, none measured "
          "by you:")
    print("  NVLink 4 per-GPU bidirectional : 900 GB/s")
    print("  PCIe 5 x16                      : 64 GB/s")
    print("  small-message latency, NVLink   : 3-10 us")
    print("  small-message latency, IB       : 5-15 us")
    print("\nState which you assumed. Your conclusions will differ by an "
          "order of magnitude between the first two, which is itself the "
          "finding.")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--tp", action="store_true")
    ap.add_argument("--ep", action="store_true")
    ap.add_argument("--cost", action="store_true")
    a = ap.parse_args()
    if a.tp:
        print(f"devices: {len(jax.devices())}")
        tp_experiment()
    elif a.ep:
        print(f"devices: {len(jax.devices())}")
        ep_experiment()
    else:
        cost_demo()
