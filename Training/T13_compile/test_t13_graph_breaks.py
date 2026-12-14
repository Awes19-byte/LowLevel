"""Graph breaks and recompiles (CPU, counting backend: fast and deterministic).
Run:  python -m pytest Training/T13_compile -q
"""
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(__file__))
import t13_graph_breaks as gb  # noqa: E402


def test_item_breaks_the_graph_and_where_fixes_it():
    x, w = torch.randn(64, 32), torch.randn(32, 16) * 3      # large enough that the clip branch is taken
    g_bad, b_bad, reasons = gb.graphs_and_breaks(gb.clip_bad, x, w)
    g_good, b_good, _ = gb.graphs_and_breaks(gb.clip_good, x, w)
    assert (g_bad, b_bad) == (2, 1)
    assert "item()" in reasons[0]
    assert (g_good, b_good) == (1, 0)
    torch.testing.assert_close(gb.clip_bad(x, w), gb.clip_good(x, w))


def test_recompile_triggers_and_fixes():
    assert gb.lr_schedule() == 2                    # constant guard, then automatic-dynamic float
    assert gb.lr_schedule(as_tensor=True) == 1      # a tensor is just an input
    assert gb.int_attribute((1, 2, 3, 4)) == 4      # int attributes on modules are specialised per value
    assert gb.shapes() == 2                         # static first, dynamic after the first wobble
    assert gb.shapes(mark=True) == 1                # mark_dynamic up front: one graph


def test_fail_on_recompile_stance():
    assert gb.fail_on_recompile_raises()
