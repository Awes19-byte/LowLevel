"""Pipeline-parallel schedule simulator (Lesson 22, interview drill R12).

It builds the per-GPU op order of seven schedules and times it with an event-driven executor:
every GPU runs its ops strictly in order, and an op starts only when the GPU is free AND its inputs
exist (the previous stage's forward, the next stage's backward, plus an optional P2P latency).
That is exactly how a real pipeline runtime behaves: a rank executes its list and blocks on recv.

Schedules: gpipe, 1f1b, interleaved (v chunks per GPU), bfs (looped breadth-first), zbh1 (zero
bubble, backward split into I = input-grad and W = weight-grad), zbv (zero-bubble V) and dualpipev.
The interleaved, zbh1, zbv and dualpipev orders are ports of torch.distributed.pipelining (2.13).

    python pp_sim.py --sched 1f1b --p 4 --m 8
    python pp_sim.py --sched interleaved --p 8 --m 32 --v 4
    python pp_sim.py --compare --p 4 --m 8
"""
from __future__ import annotations

import argparse
from collections import defaultdict, deque
from dataclasses import dataclass, field

F, B, I, W, FB = "F", "B", "I", "W", "FB"   # B = full backward (I + W); FB = overlapped F and B pair


@dataclass(frozen=True)
class Op:
    kind: str                 # F, B, I, W or FB
    stage: int = -1           # virtual stage index 0 .. S-1 (unused for FB)
    mb: int = -1              # micro-batch index
    sub: tuple = ()           # FB only: (Op F, Op B) executed together

    def __str__(self):
        if self.kind == FB:
            return f"({self.sub[0]};{self.sub[1]})"
        return f"{self.stage}{self.kind}{self.mb}"


@dataclass
class Schedule:
    name: str
    p: int                    # GPUs (pipeline ranks)
    S: int                    # virtual stages (model chunks in total)
    orders: list              # orders[d] = list of Op for GPU d, in execution order
    dev: list                 # dev[s] = GPU that owns virtual stage s
    m: int = 0


# ----------------------------------------------------------------------------- schedule builders
def gpipe(p, m):
    """All forwards, then all backwards (flush). Each GPU keeps all m micro-batches alive."""
    orders = [[Op(F, d, i) for i in range(m)] + [Op(B, d, i) for i in range(m)] for d in range(p)]
    return Schedule("GPipe", p, p, orders, list(range(p)), m)


def one_f_one_b(p, m):
    """PipeDream-Flush / Megatron 1F1B: p-d-1 warm-up forwards, then alternate F and B, then drain."""
    orders = []
    for d in range(p):
        warm = min(p - d - 1, m)
        ops = [Op(F, d, i) for i in range(warm)]
        f, b = warm, 0
        while f < m:
            ops += [Op(F, d, f), Op(B, d, b)]
            f, b = f + 1, b + 1
        ops += [Op(B, d, j) for j in range(b, m)]
        orders.append(ops)
    return Schedule("1F1B", p, p, orders, list(range(p)), m)


def _rank_ops_1f1b(warm, total_mb_ops, d, fstage, bstage, zero_bubble=False, w_delay=0):
    """Port of torch.distributed.pipelining.schedules._get_1f1b_rank_ops (without the None padding)."""
    fcnt, bcnt, wcnt = defaultdict(int), defaultdict(int), defaultdict(int)
    ops, pending = [], deque()
    bkind = I if zero_bubble else B
    for k in range(total_mb_ops + warm):
        if k < total_mb_ops:                              # warm-up forward, or the F of a 1F1B pair
            s = fstage(k)
            ops.append(Op(F, s, fcnt[s])); fcnt[s] += 1
        if k >= warm:                                     # the B of a pair, or a cool-down backward
            s = bstage(k)
            ops.append(Op(bkind, s, bcnt[s])); bcnt[s] += 1
            if zero_bubble:
                pending.append(s)
                if k - warm >= w_delay:                   # W lags its I by w_delay micro-batches
                    s2 = pending.popleft()
                    ops.append(Op(W, s2, wcnt[s2])); wcnt[s2] += 1
    while pending:
        s2 = pending.popleft()
        ops.append(Op(W, s2, wcnt[s2])); wcnt[s2] += 1
    return ops


def interleaved(p, m, v):
    """Megatron interleaved 1F1B with v chunks per GPU (GPU d owns stages d, d+p, d+2p, ...).
    Uses PyTorch's 'flex' rule: rounds = max(1, m // p) must divide m."""
    if v < 2:
        raise ValueError("interleaved needs v >= 2 (v = 1 is plain 1F1B)")
    rounds = max(1, m // p)
    per = m // rounds
    if m % rounds:
        raise ValueError(f"m={m} must be a multiple of the number of rounds ({rounds})")
    orders = []
    for d in range(p):
        warm = min((v - 1) * per + 2 * (p - 1 - d), m * v)
        fstage = lambda k, d=d: ((k // per) % v) * p + d
        bstage = lambda k, d=d, warm=warm: (v - 1 - ((k - warm) // per) % v) * p + d
        orders.append(_rank_ops_1f1b(warm, m * v, d, fstage, bstage))
    return Schedule(f"Interleaved 1F1B (v={v})", p, v * p, orders, [s % p for s in range(v * p)], m)


def looped_bfs(p, m, v):
    """Breadth-first looping (Lamy-Poirier 2022): run every micro-batch through one local chunk
    before moving to the next chunk. Same bubble as interleaved, GPipe-like memory."""
    orders = []
    for d in range(p):
        mine = [d + k * p for k in range(v)]
        ops = [Op(F, s, i) for s in mine for i in range(m)]
        ops += [Op(B, s, i) for s in reversed(mine) for i in reversed(range(m))]
        orders.append(ops)
    return Schedule(f"Looped BFS (v={v})", p, v * p, orders, [s % p for s in range(v * p)], m)


def zb_h1(p, m):
    """Zero Bubble ZB-H1 (Qi et al. 2023): 1F1B with the backward split into I and W; GPU d delays
    its W passes by d micro-batches so the I passes race back up the pipeline. Same memory as 1F1B."""
    orders = []
    for d in range(p):
        warm = min(p - 1 - d, m)
        orders.append(_rank_ops_1f1b(warm, m, d, lambda k, d=d: d, lambda k, d=d: d,
                                     zero_bubble=True, w_delay=d))
    return Schedule("ZB-H1", p, p, orders, list(range(p)), m)


def _v_dev(p):
    return [s if s < p else 2 * p - 1 - s for s in range(2 * p)]


def zbv(p, m):
    """ZB-V: two chunks per GPU placed in a V (GPU d owns stages d and 2p-1-d).
    Port of ScheduleZBVZeroBubble._calculate_single_rank_operations (torch 2.13)."""
    n = max(2 * p - 1, m)
    orders = []
    for d in range(p):
        c0, c1 = d, 2 * p - 1 - d
        ops = []
        f0 = f1 = b0 = b1 = 0
        for _ in range(2 * (p - d) - 1):
            ops.append(Op(F, c0, f0)); f0 += 1
        for _ in range(d):
            ops.append(Op(F, c1, f1)); f1 += 1
            ops.append(Op(F, c0, f0)); f0 += 1
        for _ in range(p - d):
            ops.append(Op(F, c1, f1)); f1 += 1
            ops += [Op(I, c1, b1), Op(W, c1, b1)]; b1 += 1
        while f1 < f0 or f0 < n:
            if f0 < n:
                ops.append(Op(F, c0, f0)); f0 += 1
            ops += [Op(I, c0, b0), Op(W, c0, b0)]; b0 += 1
            ops.append(Op(F, c1, f1)); f1 += 1
            ops += [Op(I, c1, b1), Op(W, c1, b1)]; b1 += 1
        w0, w1 = b0, b1
        for _ in range(d):
            ops.append(Op(I, c0, b0)); b0 += 1
            ops.append(Op(I, c1, b1)); b1 += 1
        for _ in range(p - d):
            ops.append(Op(I, c0, b0)); b0 += 1
            ops.append(Op(W, c0, w0)); w0 += 1
        while w1 < b1:
            ops.append(Op(W, c1, w1)); w1 += 1
        while w0 < b0:
            ops.append(Op(W, c0, w0)); w0 += 1
        orders.append([o for o in ops if o.mb < m])       # drop padding micro-batches when m < 2p-1
    return Schedule("ZB-V", p, 2 * p, orders, _v_dev(p), m)


def dualpipev(p, m):
    """DualPipeV (DeepSeek DualPipe 'cut in half'): V placement, and in the steady state every GPU
    runs a forward chunk and a backward chunk as one overlapped pair (FB).
    Port of ScheduleDualPipeV._calculate_single_rank_operations (torch 2.13). Needs m >= 2p."""
    if m < 2 * p:
        raise ValueError("DualPipeV needs at least as many micro-batches as stages (m >= 2p)")
    orders = []
    for d in range(p):
        s0, s1 = d, 2 * p - 1 - d
        cnt, wq, ops = defaultdict(int), deque(), []

        def bump_bw(s):
            cnt[(s, I)] += 1
            cnt[(s, W)] += 1

        def act(s, kind):
            key = (s, I) if kind == B else (s, kind)
            mb = cnt[key]
            ops.append(Op(kind, s, mb))
            if kind == B:
                bump_bw(s)
            else:
                if kind == I:
                    wq.append((s, mb))
                cnt[key] = mb + 1

        def overlap(fs, bs):
            fmb, bmb = cnt[(fs, F)], cnt[(bs, I)]
            ops.append(Op(FB, sub=(Op(F, fs, fmb), Op(B, bs, bmb))))
            cnt[(fs, F)] = fmb + 1
            bump_bw(bs)

        def weight():
            if wq:
                s, mb = wq.popleft()
                ops.append(Op(W, s, mb))
                cnt[(s, W)] += 1

        for _ in range((p - d - 1) * 2):
            act(s0, F)
        for _ in range(d + 1):
            act(s0, F); act(s1, F)
        for _ in range(p - d - 1):
            act(s1, I); weight(); act(s1, F)
        for i in range(m - 2 * p + d + 1):
            if i == 0 and d == p - 1:
                act(s0, F); act(s1, B)                    # not overlapped, to shave the bubble
            else:
                overlap(s0, s1)
            overlap(s1, s0)
        for _ in range(p - d - 1):
            act(s1, B); overlap(s1, s0)
        zb = False
        for i in range(d + 1):
            if i == (d + 1) // 2 and d % 2 == 1:
                zb = True
            act(s1, I if zb else B)
            if i == (d + 1) // 2 and d % 2 == 0:
                zb = True
            act(s0, I if zb else B)
        for _ in range(p - d - 1):
            weight(); act(s0, I if zb else B)
        for _ in range(d + 1):
            weight()
        orders.append(ops)
    return Schedule("DualPipeV", p, 2 * p, orders, _v_dev(p), m)


BUILDERS = {
    "gpipe": lambda p, m, v: gpipe(p, m),
    "1f1b": lambda p, m, v: one_f_one_b(p, m),
    "interleaved": lambda p, m, v: interleaved(p, m, v),
    "bfs": lambda p, m, v: looped_bfs(p, m, v),
    "zbh1": lambda p, m, v: zb_h1(p, m),
    "zbv": lambda p, m, v: zbv(p, m),
    "dualpipev": lambda p, m, v: dualpipev(p, m),
}


# ----------------------------------------------------------------------------- the simulator
@dataclass
class Result:
    sched: Schedule
    events: list = field(default_factory=list)   # (device, start, end, Op)
    makespan: float = 0.0
    busy: list = field(default_factory=list)
    peak: list = field(default_factory=list)     # peak activations per GPU, in stage-equivalents
    ideal: float = 0.0                           # pure compute per GPU: m * (tF + tB)

    @property
    def overhead(self):                           # step time lost to bubble AND exposed all-to-all
        return self.makespan / self.ideal - 1

    @property
    def bubble_total(self):                       # idle share of all GPU-time in the step
        return 1 - sum(self.busy) / (self.sched.p * self.makespan)

    @property
    def bubble_ideal(self):                       # idle time relative to pure compute (Narayanan)
        return self.sched.p * self.makespan / sum(self.busy) - 1


class Deadlock(RuntimeError):
    pass


def simulate(sched, tF=1.0, tB=2.0, tW=None, comm=0.0, a2a=0.0):
    """Time a schedule. tF / tB are forward / full-backward times of ONE micro-batch on L/p layers
    (a 1F1B stage); a virtual stage with fewer layers is scaled by p/S. tW is the weight-gradient part
    of tB (default tB/2), so the input-gradient part is tI = tB - tW. comm = P2P latency per hop.
    a2a = MoE all-to-all time per chunk, as a fraction of tF, paid by every forward and every
    input-gradient pass (W has none). A plain op waits for it (exposed); an overlapped F&B pair hides
    both halves behind the other half's compute (DualPipe's idea): max(compute, communication)."""
    tW = tB / 2 if tW is None else tW
    p, S, dev = sched.p, sched.S, sched.dev
    sc = p / S
    x = a2a * tF
    dur = {F: (tF + x) * sc, B: (tB + x) * sc, I: (tB - tW + x) * sc, W: tW * sc,
           FB: max(tF + tB, 2 * x) * sc}
    done = {}                                     # (kind, stage, mb) -> end time ('X' = I or B)

    def ready(op, d):
        """Earliest start allowed by data dependencies, or None if an input is not computed yet."""
        if op.kind == FB:
            r = [ready(o, d) for o in op.sub]
            return None if None in r else max(r)
        s, i, t = op.stage, op.mb, 0.0
        if op.kind == F:
            if s > 0:
                e = done.get((F, s - 1, i))
                if e is None:
                    return None
                t = e + (comm if dev[s - 1] != dev[s] else 0.0)
        elif op.kind in (B, I):
            e = done.get((F, s, i))
            if e is None:
                return None
            t = e
            if s < S - 1:
                e = done.get(("X", s + 1, i))
                if e is None:
                    return None
                t = max(t, e + (comm if dev[s + 1] != dev[s] else 0.0))
        elif op.kind == W:
            e = done.get(("X", s, i))
            if e is None:
                return None
            t = e
        return t

    def record(op, end):
        for o in (op.sub if op.kind == FB else (op,)):
            done[("X" if o.kind in (B, I) else o.kind, o.stage, o.mb)] = end

    ptr, free, events = [0] * p, [0.0] * p, []
    n_ops = sum(len(o) for o in sched.orders)
    while len(events) < n_ops:
        progress = False
        for d in range(p):
            while ptr[d] < len(sched.orders[d]):
                op = sched.orders[d][ptr[d]]
                r = ready(op, d)
                if r is None:
                    break
                start = max(free[d], r)
                length = dur[op.kind]
                end = start + length
                record(op, end)
                events.append((d, start, end, op))
                free[d], ptr[d], progress = end, ptr[d] + 1, True
        if not progress:
            stuck = {d: str(sched.orders[d][ptr[d]]) for d in range(p) if ptr[d] < len(sched.orders[d])}
            raise Deadlock(f"{sched.name}: every GPU waits on an input that is never produced: {stuck}")

    res = Result(sched, events, max(e for _, _, e, _ in events), ideal=sched.m * (tF + tB))
    res.busy = [sum(e - s for dd, s, e, _ in events if dd == d) for d in range(p)]
    res.peak = peak_activations(sched, events, tW > 0)
    return res


def peak_activations(sched, events, split_w=True):
    """Peak activation memory per GPU in 'stage-equivalents' (one micro-batch through L/p layers).
    A chunk's activations live from its forward start until its LAST backward piece ends (W when the
    backward is split, because W still needs the saved layer inputs and output gradients)."""
    sc = sched.p / sched.S
    deltas = defaultdict(list)
    for d, s, e, op in events:
        for o in (op.sub if op.kind == FB else (op,)):
            if o.kind == F:
                deltas[d].append((s, +sc))
            elif o.kind == B or (o.kind == W):
                deltas[d].append((e, -sc))
    peaks = []
    for d in range(sched.p):
        cur = best = 0.0
        for _, x in sorted(deltas[d], key=lambda t: (t[0], t[1])):   # frees before allocs at a tie
            cur += x
            best = max(best, cur)
        peaks.append(round(best, 6))
    return peaks


def closed_form(name, p, m, v=1, tF=1.0, tB=2.0, tW=None):
    """Textbook bubble, as a fraction of ideal compute time (None where no simple formula exists)."""
    tW = tB / 2 if tW is None else tW
    tI = tB - tW
    if name in ("gpipe", "1f1b"):
        return (p - 1) / m
    if name in ("interleaved", "bfs"):
        return (p - 1) / (v * m)
    if name == "zbh1":                                   # (p-1)(T_F + T_B - T_W), ZB paper notation
        return (p - 1) * (tF + tI - tW) / (m * (tF + tB))
    return None


# ----------------------------------------------------------------------------- printing
def gantt(res, cell=0.5):
    """ASCII chart: one row per GPU. Forward cells show the micro-batch digit, backward-type cells a
    letter (B full, I input-grad, W weight-grad, X overlapped F+B); '.' is idle (the bubble)."""
    sym = {B: "B", I: "I", W: "W", FB: "X"}
    n = int(round(res.makespan / cell))
    rows = []
    for d in range(res.sched.p):
        row = ["."] * n
        for dd, s, e, op in res.events:
            if dd != d:
                continue
            a, b = int(round(s / cell)), int(round(e / cell))
            mb = (op.sub[0].mb if op.kind == FB else op.mb) % 10
            for c in range(a, b):
                row[c] = str(mb) if op.kind == F else sym[op.kind]
            if op.kind != F and b > a:
                row[a] = str(mb) if b - a > 1 else row[a]
        rows.append(f"GPU{d} |" + "".join(row) + "|")
    return "\n".join(rows)


def report(name, p, m, v=2, tF=1.0, tB=2.0, tW=None, comm=0.0, a2a=0.0, show=True):
    sched = BUILDERS[name](p, m, v)
    res = simulate(sched, tF, tB, tW, comm, a2a)
    cf = closed_form(name, p, m, v, tF, tB, tW)
    if show:
        print(f"{sched.name}: p={p} m={m}" + (f" v={v}" if name in ("interleaved", "bfs") else ""))
        print(gantt(res))
        print(f"  makespan {res.makespan:.2f}  bubble/ideal {res.bubble_ideal:.2%}"
              f"  bubble/total {res.bubble_total:.2%}" + (f"  closed form {cf:.2%}" if cf is not None else ""))
        print(f"  peak in-flight activations per GPU (stage-equivalents): {res.peak}")
        if a2a:
            print(f"  step time vs pure compute: +{res.overhead:.2%} (bubble + exposed all-to-all)")
    return res


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sched", default="1f1b", choices=sorted(BUILDERS))
    ap.add_argument("--p", type=int, default=4)
    ap.add_argument("--m", type=int, default=8)
    ap.add_argument("--v", type=int, default=2)
    ap.add_argument("--tF", type=float, default=1.0)
    ap.add_argument("--tB", type=float, default=2.0)
    ap.add_argument("--tW", type=float, default=None)
    ap.add_argument("--comm", type=float, default=0.0)
    ap.add_argument("--a2a", type=float, default=0.0, help="MoE all-to-all per chunk, fraction of tF")
    ap.add_argument("--compare", action="store_true", help="table of every schedule at this p, m, v")
    a = ap.parse_args()
    if not a.compare:
        report(a.sched, a.p, a.m, a.v, a.tF, a.tB, a.tW, a.comm, a.a2a)
        return
    print(f"p={a.p} m={a.m} v={a.v} tF={a.tF} tB={a.tB} a2a={a.a2a}")
    print(f"{'schedule':26s} {'bubble/ideal':>12s} {'closed form':>12s} {'peak (GPU 0)':>13s} {'peak (max)':>11s}"
          f" {'step vs compute':>16s}")
    for name in ["gpipe", "1f1b", "interleaved", "bfs", "zbh1", "zbv", "dualpipev"]:
        try:
            r = report(name, a.p, a.m, a.v, a.tF, a.tB, a.tW, a.comm, a.a2a, show=False)
        except ValueError as e:
            print(f"{name:26s} skipped: {e}")
            continue
        cf = closed_form(name, a.p, a.m, a.v, a.tF, a.tB, a.tW)
        print(f"{r.sched.name:26s} {r.bubble_ideal:12.2%} {('%.2f%%' % (100 * cf)) if cf is not None else '-':>12s}"
              f" {r.peak[0]:13.2f} {max(r.peak):11.2f} {'+%.1f%%' % (100 * r.overhead):>16s}")


if __name__ == "__main__":
    main()
