"""
Rung 4 — inventory the real decode step from rung 3.

    python inspect_decode.py --kv-len 8192 --cache-mode donated --dump decode.hlo
    python inspect_decode.py --compare-modes

Needs rung 3's decode_step.py on the path.
"""

import argparse
import sys

import jax
import jax.numpy as jnp

sys.path.insert(0, "../Lesson_3")
import decode_step as ds
from hlo_tools import (analyze, compare, histogram, fusions, custom_calls,
                       aliased_inputs, parse, entry)


def build(cfg, batch, kv_len, mode):
    key = jax.random.PRNGKey(0)
    params = ds.init_params(cfg, key)
    cfg_key = tuple(sorted(cfg.items()))
    tok = jnp.zeros((batch,), jnp.int32)
    pos = jnp.full((batch,), kv_len - 1, jnp.int32)
    if mode == "concat":
        cache = ds.init_cache(cfg, batch, kv_len - 1)
        fn = lambda p, t, c, po: ds.step_concat.__wrapped__(p, t, c, po, cfg_key)
        kw = {}
    else:
        cache = ds.init_cache(cfg, batch, kv_len)
        fn = lambda p, t, c, po: ds._run(p, t, c, po, dict(cfg_key), kv_len)
        kw = {"donate_argnums": (2,)} if mode == "donated" else {}
    return fn, (params, tok, cache, pos), kw


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--batch", type=int, default=1)
    ap.add_argument("--kv-len", type=int, default=8192)
    ap.add_argument("--cache-mode", default="donated")
    ap.add_argument("--dump", default=None)
    ap.add_argument("--compare-modes", action="store_true")
    ap.add_argument("--tiny", action="store_true")
    args = ap.parse_args()

    cfg = dict(ds.CFG)
    if args.tiny:
        cfg.update(d_model=256, n_layers=2, n_heads=4, n_kv_heads=2,
                   d_head=64, d_ff=512, vocab=1024)

    if args.compare_modes:
        res = []
        for m in ["concat", "scatter", "donated"]:
            fn, fargs, kw = build(cfg, args.batch, args.kv_len, m)
            res.append((m, analyze(fn, *fargs, label=m, **kw)))
        compare(res)
        return

    fn, fargs, kw = build(cfg, args.batch, args.kv_len, args.cache_mode)
    r = analyze(fn, *fargs, label=f"decode {args.cache_mode}",
                dump=args.dump, **kw)

    hlo = r["hlo"]
    h = r["hist"]
    fus = fusions(hlo)
    L = cfg["n_layers"]

    print(f"\n--- per-layer breakdown (n_layers={L}) ---")
    print(f"  entry instructions per layer : {sum(h.values())/L:.1f}")
    print(f"  fusions per layer            : {len(fus)/L:.1f}")
    cc = custom_calls(hlo)
    if cc:
        print(f"  gemm-ish custom calls/layer  : "
              f"{sum(v for k, v in cc.items() if 'gemm' in k.lower() or 'blas' in k.lower())/L:.1f}")
    print(f"  dots per layer               : {h.get('dot',0)/L:.1f}")
    print(f"  copies per layer             : {h.get('copy',0)/L:.1f}")
    print(f"  transposes per layer         : {h.get('transpose',0)/L:.1f}")

    print("\n--- fusion size distribution ---")
    sizes = sorted(f["size"] for f in fus)
    if sizes:
        print(f"  min {sizes[0]}  median {sizes[len(sizes)//2]}  max {sizes[-1]}")
        print(f"  fusions swallowing 1 op only: "
              f"{sum(1 for s in sizes if s <= 1)} "
              f"(these are the ones that did not fuse with anything)")

    if r["cost"]:
        print("\n--- reconcile against rung 1 ---")
        print(f"  XLA flops          : {r['cost'].get('flops',0):,.0f}")
        print(f"  XLA bytes accessed : {r['cost'].get('bytes accessed',0):,.0f}")
        print("  Compare to cost_model.decode_flops and decode_bytes_moved.")
        print("  They will NOT match exactly. 'bytes accessed' is summed per "
              "instruction and counts intermediates that never leave cache, so "
              "it is an upper bound on HBM traffic, not an estimate of it. "
              "Work out the sign and rough size of the discrepancy before you "
              "look at the number.")


if __name__ == "__main__":
    main()
