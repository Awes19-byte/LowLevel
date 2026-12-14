"""gc_demo.py - why a Python GC pause matters in a 768-rank job, and the manual-GC fix.

A full collection (generation 2) visits every tracked container object. Long-lived setup objects
(module trees, configs, dataset indices) make every full collection slow, and the automatic collector
fires at different moments on different ranks; the slowest rank holds up every collective.
The torchtitan fix: gc.disable() during training, gc.freeze() after setup (moves the setup objects to a
permanent generation that collections skip), and gc.collect(1) every gc_freq=50 steps on all ranks at once.

pause_ms(n) builds n long-lived objects and times a full collection with and without freeze.
p_any_rank(p, N) = 1 - (1 - p)^N: the chance that at least one of N ranks pauses in a step.

Usage:  python gc_demo.py
"""
from __future__ import annotations

import gc
import time


def make_setup_objects(n):
    return [{"name": f"param{i}", "shape": [i, i + 1], "meta": {"layer": i % 50}} for i in range(n)]


def pause_ms(n=1_000_000, freeze=False):
    gc.collect()
    gc.disable()
    keep = make_setup_objects(n)
    if freeze:
        gc.freeze()
    tracked = len(gc.get_objects())
    t0 = time.perf_counter()
    gc.collect(2)
    ms = (time.perf_counter() - t0) * 1e3
    frozen = gc.get_freeze_count()
    gc.unfreeze()
    gc.enable()
    del keep
    gc.collect()
    return dict(ms=ms, tracked=tracked, frozen=frozen)


def p_any_rank(p, n):
    return 1 - (1 - p) ** n


def main():
    for f in (False, True):
        r = pause_ms(freeze=f)
        print(f"freeze={f!s:5s} full collection {r['ms']:7.1f} ms, objects scanned ~{r['tracked']:,}, frozen {r['frozen']:,}")
    for p in (0.001, 0.01):
        print(f"per-rank pause probability {p:.1%} -> some rank pauses in {p_any_rank(p, 768):.2%} of steps (768 ranks)")


if __name__ == "__main__":
    main()
