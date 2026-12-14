"""GPU tests: real traces, real syncs, real timers (skipped without CUDA). Small shapes, < 1 GB."""
import json

import pytest
import torch

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA GPU")


def test_real_trace_schema_and_analysis(tmp_path):
    from analyze_trace import analyze
    from capture_trace import capture
    files, _ = capture(str(tmp_path / "clean"))
    assert len(files) == 1
    tr = json.load(open(files[0]))
    ev = tr["traceEvents"]
    cats = {e.get("cat") for e in ev}
    # the categories the analyzer relies on, as PyTorch 2.13 writes them
    assert {"cpu_op", "user_annotation", "cuda_runtime", "kernel", "ac2g"} <= cats
    kernels = [e for e in ev if e.get("cat") == "kernel"]
    assert all(k["tid"] == k["args"]["stream"] and "correlation" in k["args"] for k in kernels)
    flows = {e["id"] for e in ev if e.get("cat") == "ac2g" and e.get("ph") == "s"}
    # CPU launch -> kernel flow arrows (a few kernels at the edges were launched before recording)
    linked = sum(k["args"]["correlation"] in flows for k in kernels)
    assert linked >= 0.9 * len(kernels)
    r = analyze(tr)
    assert r["steps"] == [4, 5, 6]                    # skip_first=2, wait=1, warmup=1, active=3
    # Idle % depends on host load: 3% on a quiet host, 62-68% with load average ~30 on 32 cores (the toy loop
    # turns launch-bound). So check invariants instead of a threshold.
    assert 0 <= r["compute_idle_pct"] < 100 and r["compute_busy_us"] > 0
    assert r["compute_busy_us"] + r["compute_idle_us"] == pytest.approx(r["window_us"])
    assert sum(v["gpu_time_us"] for v in r["per_step"].values()) == pytest.approx(r["window_us"])
    assert r["comm_us"] == 0 and r["host_syncs"] == 0
    assert any("gemm" in name for name, *_ in r["top_kernels"][:3])


def test_item_sync_and_data_stall_signatures(tmp_path):
    from analyze_trace import analyze
    from capture_trace import capture
    clean = analyze(json.load(open(capture(str(tmp_path / "c"))[0][0])))
    sync = analyze(json.load(open(capture(str(tmp_path / "s"), sync_every=1)[0][0])))
    stall = analyze(json.load(open(capture(str(tmp_path / "d"), stall_ms=8)[0][0])))
    assert sync["host_syncs"] == 3 and sync["dtoh_copies"] == 3      # one .item() per recorded step
    # an 8 ms CPU stall per step leaves the GPU idle: ~2 gaps of several ms between the 3 steps
    assert stall["compute_idle_us"] > clean["compute_idle_us"] + 5_000
    assert max(v["compute_idle_us"] for v in stall["per_step"].values()) > 2_500


def test_sync_debug_mode_table():
    from sync_hunt import hunt
    found = hunt()
    must_sync = ["loss.item()", "x[bool_mask]", "torch.nonzero(mask)", "MoE splits: counts.tolist()",
                 "MoE counts: torch.bincount(idx, minlength=E)", "repeat_interleave(r, counts)"]
    no_sync = ["torch.where(mask, x, 0.)  (3 arguments)", "x[cuda_index_tensor]",
               "MoE counts: zeros(E).scatter_add_(0, idx, 1)", "repeat_interleave(r, counts, output_size=n)",
               "pinned.to('cuda', non_blocking=True)"]
    assert all(found[n] for n in must_sync)
    assert not any(found[n] for n in no_sync)


def test_rank_timer_never_syncs_and_is_accurate():
    from bench import events, matmul_workload
    from rank_timer import RankTimer
    fn, _ = matmul_workload(n=2048, reps=4)
    ref, _ = events(fn, iters=10)
    timer = RankTimer()
    torch.cuda.synchronize()
    torch.cuda.set_sync_debug_mode("error")          # any host sync inside the loop would raise
    try:
        for _ in range(12):
            with timer.section("work"):
                fn()
            timer.end_step()
    finally:
        torch.cuda.set_sync_debug_mode("default")
    timer.flush()
    med = timer.summary()["work"]
    assert len(timer.times["work"]) + timer.dropped == 12
    assert med == pytest.approx(ref, rel=0.35)


def test_wall_clock_without_sync_measures_only_the_launch():
    from bench import events, matmul_workload, wall_nosync
    fn, _ = matmul_workload(n=4096, reps=8)
    med, _ = events(fn, iters=5)
    torch.cuda.synchronize()
    assert wall_nosync(fn) < 0.3 * med
