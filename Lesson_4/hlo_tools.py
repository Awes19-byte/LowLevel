"""
Rung 4 — tools for reading what XLA actually emitted.

Two things to know before you start.

First, there are two HLO texts and they are very different:

    jit(f).lower(*args).as_text()             # before optimization
    jit(f).lower(*args).compile().as_text()   # after every XLA pass

The first is a transcription of your Python. The second is the program that
runs. Only the second one can tell you anything, and reading the first by
mistake is the most common way to spend an afternoon concluding that XLA did
nothing.

Second, raw text diffing is useless. XLA numbers instructions arbitrarily, so
two identical programs produce different text. `signature()` below strips names
and keeps structure, which is what you actually want to compare.

    python hlo_tools.py --demo
"""

import collections
import re

import jax
import jax.numpy as jnp


INSTR = re.compile(r"^\s*(?:ROOT\s+)?%?[\w.\-]+\s*=\s*\S+\s+([a-z][\w-]*)\(")
BLOCK = re.compile(r"^(ENTRY\s+)?%?([\w.\-]+)\s*\(.*\{\s*$")


def optimized_hlo(fn, *args, **kw) -> str:
    return jax.jit(fn, **kw).lower(*args).compile().as_text()


def parse(hlo: str):
    """Split HLO into computations -> list of opcodes, in order."""
    comps = collections.OrderedDict()
    cur = None
    for line in hlo.splitlines():
        m = BLOCK.match(line)
        if m:
            cur = ("ENTRY:" if m.group(1) else "") + m.group(2)
            comps[cur] = []
            continue
        if line.strip() == "}":
            cur = None
            continue
        if cur:
            mi = INSTR.match(line)
            if mi:
                comps[cur].append(mi.group(1))
    return comps


def entry(comps):
    for k in comps:
        if k.startswith("ENTRY:"):
            return comps[k]
    return []


def histogram(hlo: str, entry_only=True):
    comps = parse(hlo)
    ops = entry(comps) if entry_only else [o for v in comps.values() for o in v]
    return collections.Counter(ops)


def signature(hlo: str) -> str:
    """Name-independent structural fingerprint of the entry computation.

    Two programs with the same signature compiled to the same shape of thing.
    Two with different signatures did not, and the diff tells you where.
    """
    comps = parse(hlo)
    e = entry(comps)
    h = collections.Counter(e)
    return "|".join(f"{k}:{v}" for k, v in sorted(h.items()))


def fusions(hlo: str):
    """Every fusion in the entry computation, with the ops it swallowed."""
    comps = parse(hlo)
    out = []
    for line in hlo.splitlines():
        if " fusion(" in line and "calls=" in line:
            kind = re.search(r"kind=(\w+)", line)
            called = re.search(r"calls=%?([\w.\-]+)", line)
            body = comps.get(called.group(1), []) if called else []
            out.append({"kind": kind.group(1) if kind else "?",
                        "size": len(body),
                        "ops": collections.Counter(body)})
    return out


def custom_calls(hlo: str):
    return collections.Counter(
        re.findall(r'custom_call_target="([^"]+)"', hlo))


def aliased_inputs(hlo: str):
    """Which donated arguments XLA actually aliased. Empty means donation did
    not take, whatever you passed to donate_argnums."""
    m = re.search(r"input_output_alias=\{(.*?)\}\s*$", hlo, re.M | re.S)
    if not m:
        return []
    return re.findall(r"\(\s*(\d+)", m.group(1))


def analyze(fn, *args, label="", dump=None, **kw):
    c = jax.jit(fn, **kw).lower(*args).compile()
    hlo = c.as_text()

    try:
        cost = c.cost_analysis()
        if isinstance(cost, (list, tuple)):
            cost = cost[0]
    except Exception:
        cost = {}
    try:
        mem = c.memory_analysis()
    except Exception:
        mem = None

    h = histogram(hlo)
    fus = fusions(hlo)

    print(f"\n=== {label or fn.__name__} ===")
    print(f"  entry instructions : {sum(h.values())}")
    print(f"  fusions            : {len(fus)} "
          f"(mean {sum(f['size'] for f in fus)/max(len(fus),1):.1f} ops each)")
    cc = custom_calls(hlo)
    if cc:
        print(f"  custom calls       : "
              + ", ".join(f"{k.split('$')[-1]}x{v}" for k, v in cc.most_common(6)))
    print(f"  aliased inputs     : {aliased_inputs(hlo) or 'NONE'}")
    if cost:
        print(f"  XLA flops          : {cost.get('flops', 0):,.0f}")
        print(f"  XLA bytes accessed : {cost.get('bytes accessed', 0):,.0f}")
    if mem:
        print(f"  argument bytes     : {mem.argument_size_in_bytes:,}")
        print(f"  temp bytes         : {mem.temp_size_in_bytes:,}")
        print(f"  output bytes       : {mem.output_size_in_bytes:,}")
        print(f"  alias bytes        : {mem.alias_size_in_bytes:,}")
    print("  top opcodes        : "
          + ", ".join(f"{k}x{v}" for k, v in h.most_common(8)))

    if dump:
        open(dump, "w").write(hlo)
        print(f"  dumped -> {dump}")

    return {"hlo": hlo, "hist": h, "sig": signature(hlo), "cost": cost,
            "mem": mem, "fusions": fus, "alias": aliased_inputs(hlo)}


def compare(results):
    """results: list of (label, analyze_output). Prints a signature diff."""
    print("\n--- structural comparison ---")
    sigs = {lab: r["sig"] for lab, r in results}
    uniq = collections.Counter(sigs.values())
    for lab, s in sigs.items():
        same = [l for l, s2 in sigs.items() if s2 == s and l != lab]
        print(f"  {lab:<28} {'IDENTICAL to ' + ', '.join(same) if same else 'unique'}")

    base_lab, base = results[0]
    for lab, r in results[1:]:
        if r["sig"] == base["sig"]:
            continue
        d = collections.Counter(r["hist"])
        d.subtract(base["hist"])
        delta = {k: v for k, v in d.items() if v}
        print(f"\n  {lab} vs {base_lab}: " +
              ", ".join(f"{k}{v:+d}" for k, v in sorted(delta.items())))

    print("\n  " + f"{'variant':<28}{'flops':>16}{'bytes':>16}{'temp':>14}")
    for lab, r in results:
        f = r["cost"].get("flops", 0) if r["cost"] else 0
        b = r["cost"].get("bytes accessed", 0) if r["cost"] else 0
        t = r["mem"].temp_size_in_bytes if r["mem"] else 0
        print(f"  {lab:<28}{f:>16,.0f}{b:>16,.0f}{t:>14,}")
    return len(uniq)


if __name__ == "__main__":
    x = jnp.ones((8, 512), jnp.bfloat16)
    w = jnp.ones((512, 512), jnp.bfloat16)
    r = analyze(lambda a, b: jax.nn.silu(a @ b) + 1.0, x, w, label="demo")
    print("\nsignature:", r["sig"][:200])
