"""Tests for the pipeline-schedule simulator: closed-form bubbles, peak activations, PyTorch's orders."""
import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pp_sim as S  # noqa: E402


@pytest.mark.parametrize("name", ["gpipe", "1f1b"])
@pytest.mark.parametrize("p,m", [(2, 1), (2, 4), (4, 4), (4, 8), (8, 32), (6, 7)])
def test_t22_gpipe_1f1b_bubble_is_p_minus_1_over_m(name, p, m):
    r = S.simulate(S.BUILDERS[name](p, m, 1), tF=1.0, tB=2.0)
    assert r.bubble_ideal == pytest.approx((p - 1) / m)
    assert r.bubble_total == pytest.approx((p - 1) / (m + p - 1))
    assert r.makespan == pytest.approx((m + p - 1) * 3.0)


@pytest.mark.parametrize("name", ["interleaved", "bfs"])
@pytest.mark.parametrize("p,m,v", [(4, 8, 2), (4, 8, 4), (8, 32, 4), (8, 16, 2), (2, 6, 3)])
def test_t22_interleaved_bubble_is_divided_by_v(name, p, m, v):
    r = S.simulate(S.BUILDERS[name](p, m, v), tF=1.0, tB=2.0)
    assert r.bubble_ideal == pytest.approx((p - 1) / (v * m))


def test_t22_a14_numbers():
    """A14: p=8, m=32, v=4 -> 7/32 = 21.9% for 1F1B and 7/128 = 5.5% interleaved."""
    one = S.simulate(S.one_f_one_b(8, 32))
    inter = S.simulate(S.interleaved(8, 32, 4))
    assert round(one.bubble_ideal, 4) == 0.2188 and round(inter.bubble_ideal, 4) == 0.0547
    assert round(one.bubble_total, 4) == 0.1795     # 7/39 of the wall-clock step


def test_t22_peak_activations():
    p, m, v = 8, 32, 4
    assert S.simulate(S.gpipe(p, m)).peak == [m] * p                       # GPipe keeps everything
    assert S.simulate(S.one_f_one_b(p, m)).peak == [p - d for d in range(p)]
    inter = S.simulate(S.interleaved(p, m, v)).peak
    assert inter[0] == pytest.approx(p + (p - 1) / v)                      # p * (1 + (p-1)/(v p))
    assert S.simulate(S.one_f_one_b(8, 3)).peak[0] == 3                    # m < p: capped by m
    assert max(S.simulate(S.zb_h1(p, m)).peak) == p                        # ZB-H1: 1F1B memory
    assert max(S.simulate(S.zbv(p, m)).peak) == p                          # ZB-V: 1F1B memory
    assert max(S.simulate(S.dualpipev(p, m)).peak) == pytest.approx(p + 0.5)   # README: PP+1 chunks


@pytest.mark.parametrize("tF,tB,tW", [(1, 2, 1), (1, 2, 0.8), (1, 2.2, 1.0), (1, 2, 0.5)])
def test_t22_zbh1_matches_paper_formula(tF, tB, tW):
    """ZB-H1 bubble = (p-1)(T_F + T_B - T_W) with T_B = input-grad time (ZB paper notation)."""
    p, m = 4, 12
    r = S.simulate(S.zb_h1(p, m), tF=tF, tB=tB, tW=tW)
    tI = tB - tW
    assert r.makespan - r.busy[0] == pytest.approx((p - 1) * (tF + tI - tW))


def test_t22_zbv_is_a_parallelogram():
    """ZB-V leaves no idle time inside any GPU's run; the only gap is the start-up skew (p-1)*tF/2,
    which disappears when the optimizer step does not force all GPUs to synchronise."""
    p, m = 4, 8
    r = S.simulate(S.zbv(p, m), tF=1, tB=2, tW=1)
    for d in range(p):
        ev = [(s, e) for dd, s, e, _ in r.events if dd == d]
        span = max(e for _, e in ev) - min(s for s, _ in ev)
        assert span == pytest.approx(r.busy[d])
    assert r.makespan - r.busy[0] == pytest.approx((p - 1) * 0.5)


@pytest.mark.parametrize("p,m", [(4, 8), (4, 12), (8, 16), (8, 32)])
def test_t22_dualpipev_matches_readme_formula(p, m):
    """DualPipe README: bubble (PP/2 - 1)(F&B + B - 3W); here PP/2 = p GPUs, chunk times halve."""
    r = S.simulate(S.dualpipev(p, m), tF=1, tB=2, tW=1)
    f, b, w = 0.5, 1.0, 0.5
    assert r.makespan - r.busy[0] == pytest.approx((p - 1) * ((f + b) + b - 3 * w))


def test_t22_comm_latency_adds_two_hops_per_stage():
    p, m, c = 4, 8, 0.25
    r = S.simulate(S.gpipe(p, m), comm=c)
    assert r.makespan == pytest.approx((m + p - 1) * 3.0 + 2 * (p - 1) * c)


def test_t22_bad_order_is_reported_as_deadlock():
    s = S.one_f_one_b(2, 2)
    s.orders[1] = [S.Op("B", 1, 0), S.Op("F", 1, 0), S.Op("F", 1, 1), S.Op("B", 1, 1)]   # B before its F
    with pytest.raises(S.Deadlock):
        S.simulate(s)


def _torch_orders(name, p, m, v):
    pytest.importorskip("torch")
    vis = pytest.importorskip("torch.distributed.pipelining._schedule_visualizer")
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        ops = vis.get_schedule_ops(name, p, m, v)
    return [[str(a) for a in row if a is not None and "REDUCE" not in str(a)] for row in ops]


@pytest.mark.parametrize("ours,theirs,p,m,v", [
    ("gpipe", "GPipe", 4, 8, None), ("interleaved", "Interleaved1F1B", 4, 8, 2),
    ("interleaved", "Interleaved1F1B", 4, 12, 3), ("bfs", "LoopedBFS", 4, 8, 2),
    ("zbv", "ZBVZeroBubble", 4, 8, 2), ("zbv", "ZBVZeroBubble", 4, 5, 2),
    ("dualpipev", "DualPipeV", 4, 8, 2), ("dualpipev", "DualPipeV", 3, 10, 2)])
def test_t22_orders_match_torch_pipelining(ours, theirs, p, m, v):
    """Our builders reproduce torch.distributed.pipelining's per-rank action lists exactly."""
    mine = S.BUILDERS[ours](p, m, v or 1)
    theirs_ops = _torch_orders(theirs, p, m, v)
    fmt = {"B": "B", "I": "I", "W": "W", "F": "F"}
    for d in range(p):
        row = []
        for o in mine.orders[d]:
            if o.kind == "FB":
                f, b = o.sub
                row.append(f"({f.stage}F{f.mb};{b.stage}B{b.mb})OVERLAP_F_B")
            else:
                row.append(f"{o.stage}{fmt[o.kind]}{o.mb}")
        assert row == theirs_ops[d], f"rank {d}"


def test_t22_bw_split_equals_full_backward():
    import torch
    from bw_split import demo
    got, manual = demo()
    for a, b in zip(got, manual):
        assert torch.allclose(a, b, atol=1e-6)


def test_t22_dualpipev_hides_moe_all_to_all():
    """Dense model: ZB-V has the smallest bubble. MoE with all-to-all ~ compute (DeepSeek's ~1:1):
    only DualPipeV's overlapped F&B pairs hide the communication, so it wins."""
    names = ("1f1b", "zbv", "dualpipev")
    dense = {n: S.simulate(S.BUILDERS[n](4, 16, 2)).overhead for n in names}
    moe = {n: S.simulate(S.BUILDERS[n](4, 16, 2), a2a=1.0).overhead for n in names}
    assert dense["zbv"] < dense["dualpipev"] < dense["1f1b"]
    assert moe["dualpipev"] < moe["zbv"] < moe["1f1b"]


@pytest.mark.parametrize("p,m", [(2, 1), (4, 8), (8, 32), (6, 7), (3, 2)])
def test_t22_r12_minimal_matches_full_simulator(p, m):
    from r12_minimal import one_f_one_b, simulate
    assert simulate(one_f_one_b(p, m)) == pytest.approx((p - 1) / m)
    assert simulate(one_f_one_b(p, m), 1.0, 1.5) == pytest.approx(S.simulate(S.one_f_one_b(p, m), 1.0, 1.5).bubble_ideal)
