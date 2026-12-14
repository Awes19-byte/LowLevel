"""Tests for analyze_trace.py on synthetic traces with hand-computed answers (CPU only).

The synthetic events copy the field layout PyTorch 2.13 writes (see README): CPU ProfilerStep
annotations, cuda_runtime launches with args.correlation, and GPU kernels with pid=device,
tid=stream and the same correlation. NCCL kernel names follow NCCL's ncclDevKernel_* pattern;
a single local GPU cannot produce real NCCL kernels (a 1-rank all-reduce launches none).
"""
import gzip
import json

import pytest

from analyze_trace import analyze, clip, intersect, load_trace, report, straggler_hint, total, union

AG = "ncclDevKernel_AllGather_RING_LL(ncclDevKernelArgsStorage<4096ul>)"
RS = "ncclDevKernel_ReduceScatter_Sum_f32_RING_LL(ncclDevKernelArgsStorage<4096ul>)"


def make_trace(kernels, steps, syncs=(), rank=0, pid_cpu=100):
    """kernels: [(name, start, end, stream, launch_ts)] in us; steps: [(n, start, dur)]."""
    ev = [{"ph": "X", "cat": "user_annotation", "name": f"ProfilerStep#{n}", "pid": pid_cpu, "tid": 1,
           "ts": s, "dur": d, "args": {}} for n, s, d in steps]
    for corr, (name, s, e, stream, launch) in enumerate(kernels, start=1):
        ev.append({"ph": "X", "cat": "cuda_runtime", "name": "cudaLaunchKernel", "pid": pid_cpu, "tid": 1,
                   "ts": launch, "dur": 3, "args": {"correlation": corr}})
        ev.append({"ph": "X", "cat": "kernel", "name": name, "pid": 0, "tid": stream, "ts": s, "dur": e - s,
                   "args": {"stream": stream, "correlation": corr, "device": 0}})
        ev.append({"ph": "s", "cat": "ac2g", "name": "ac2g", "id": corr, "pid": pid_cpu, "tid": 1, "ts": launch})
    for i, (ts, dur) in enumerate(syncs):
        ev.append({"ph": "X", "cat": "cuda_runtime", "name": "cudaStreamSynchronize", "pid": pid_cpu, "tid": 1,
                   "ts": ts, "dur": dur, "args": {"correlation": 10_000 + i}})
    return {"traceEvents": ev, "distributedInfo": {"rank": rank, "world_size": 2}}


def one_step_trace():
    # step 1 (CPU 0..1000): compute on stream 7, an all-gather on stream 20 overlapping part of it
    k = [("gemmA", 100, 300, 7, 10), ("gemmB", 300, 500, 7, 20), (AG, 450, 700, 20, 25),
         ("rmsnorm", 600, 650, 7, 30), ("gemmA", 700, 900, 7, 40),
         ("launched_before_profiling", 0, 80, 7, -50)]          # launched outside any step: ignored
    return make_trace(k, steps=[(1, 0, 1000)], syncs=[(950, 120)])


def test_interval_helpers():
    assert union([[5, 7], [0, 2], [1, 3], [7, 8]]) == [[0, 3], [5, 8]]
    assert total([[0, 3], [5, 8]]) == 6
    assert intersect([[0, 3], [5, 8]], [[2, 6]]) == [[2, 3], [5, 6]]
    assert clip([[0, 3], [5, 8]], 1, 6) == [[1, 3], [5, 6]]


def test_hand_computed_single_step():
    r = analyze(one_step_trace())
    assert r["steps"] == [1]
    assert r["window_us"] == 800                       # first kernel 100 -> last kernel end 900
    assert r["compute_stream"] == (0, 7)
    assert r["compute_busy_us"] == 650                 # 200 + 200 + 50 + 200
    assert r["compute_idle_us"] == 150                 # [500,600) and [650,700)
    assert r["comm_us"] == 250 and r["comm_pct"] == pytest.approx(31.25)
    assert r["exposed_comm_us"] == 150                 # comm minus its overlap with compute (100)
    assert r["overlap_pct"] == pytest.approx(40.0)
    assert r["gpu_idle_all_streams_us"] == 0           # the all-gather fills the compute gap
    names = [t[0] for t in r["top_kernels"]]
    assert names == ["gemmA", AG, "gemmB", "rmsnorm"]
    assert r["top_kernels"][0][1:3] == (2, 400)
    assert r["host_syncs"] == 1 and r["host_sync_us"] == 120


def test_comm_regex_can_include_custom_dispatch_kernels():
    # e.g. MoE dispatch kernels (DeepEP and friends) do not start with "nccl"
    tr = one_step_trace()
    r_custom = analyze(tr, comm_regex=r"^nccl|rmsnorm")   # pretend rmsnorm were a dispatch kernel
    assert r_custom["comm_us"] == 250                     # [600,650) lies inside the all-gather
    assert r_custom["exposed_comm_us"] == 200             # only [450,500) now overlaps compute
    assert r_custom["compute_busy_us"] == 650             # idle = no kernel at all on the stream


def test_per_step_windows_charge_start_gaps_to_the_step():
    k = [("gemm", 0, 100, 7, 1), ("gemm", 300, 400, 7, 1001)]   # 200 us gap before step 2's kernel
    r = analyze(make_trace(k, steps=[(1, 0, 1000), (2, 1000, 1000)]))
    assert r["per_step"][1] == {"gpu_time_us": 100, "compute_idle_us": 0}
    assert r["per_step"][2] == {"gpu_time_us": 300, "compute_idle_us": 200}
    assert sum(v["gpu_time_us"] for v in r["per_step"].values()) == r["window_us"]
    r_drop = analyze(make_trace(k, steps=[(1, 0, 1000), (2, 1000, 1000)]), drop_last=True)
    assert r_drop["steps"] == [1] and r_drop["window_us"] == 100


def straggler_pair():
    # rank 1 computes 30% longer; both all-reduce together, so rank 0 waits inside its NCCL kernel
    r0 = make_trace([("gemm", 0, 1000, 7, 1), (RS, 1000, 1700, 20, 2)], [(1, 0, 2000)], rank=0)
    r1 = make_trace([("gemm", 0, 1300, 7, 1), (RS, 1300, 1700, 20, 2)], [(1, 0, 2000)], rank=1)
    return r0, r1


def test_straggler_is_the_rank_with_the_shortest_collective(tmp_path, capsys):
    r0, r1 = straggler_pair()
    res = {0: analyze(r0), 1: analyze(r1)}
    assert res[0]["comm_us"] == 700 and res[1]["comm_us"] == 400
    rank, why = straggler_hint(res)
    assert rank == 1 and "longest compute" in why
    # the CLI path, with one plain and one gzipped file
    p0, p1 = tmp_path / "r0.json", tmp_path / "r1.json.gz"
    p0.write_text(json.dumps(r0))
    with gzip.open(p1, "wt") as f:
        json.dump(r1, f)
    assert load_trace(p1)["distributedInfo"]["rank"] == 1
    report([p0, p1])
    assert "straggler hint: rank 1" in capsys.readouterr().out


def test_no_gpu_events_raises():
    with pytest.raises(ValueError):
        analyze(make_trace([], steps=[(1, 0, 10)]))
