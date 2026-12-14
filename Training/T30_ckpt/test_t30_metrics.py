"""AsyncMetrics reports correct interval means, and on a GPU it never forces a host sync."""
import json
import os
import sys

import pytest
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from metrics import AsyncMetrics, event_line   # noqa: E402


def _run(device, steps=40, every=10):
    m = AsyncMetrics(["loss", "gnorm"], device, every=every)
    vals = [(torch.tensor(float(s), device=device), torch.tensor(2.0 * s, device=device)) for s in range(1, steps + 1)]
    got = []
    for step, (a, b) in enumerate(vals, start=1):
        m.update(a, b)
        out = m.poll(step)
        if out:
            got.append(out)
    got.append(m.flush())                        # the last interval is still in flight at the end
    return got


def test_interval_means_cpu():
    got = _run("cpu")
    assert [g["step"] for g in got] == [10, 20, 30, 40]
    assert got[0]["loss"] == pytest.approx(5.5) and got[0]["gnorm"] == pytest.approx(11.0)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
def test_no_host_sync_on_gpu():
    torch.cuda.synchronize()
    torch.cuda.set_sync_debug_mode("error")      # any synchronizing call (e.g. .item()) now raises
    try:
        m = AsyncMetrics(["loss"], "cuda", every=5)
        x = torch.randn(256, 256, device="cuda")
        seen = []
        for step in range(1, 41):
            loss = (x @ x).square().mean()        # stand-in for a training step
            m.update(loss.detach())
            out = m.poll(step)
            if out:
                seen.append(out["step"])
    finally:
        torch.cuda.set_sync_debug_mode(0)
    last = m.flush()                              # a busy GPU may not have landed any copy yet: that is fine
    if last:
        seen.append(last["step"])
    assert seen and all(s % 5 == 0 for s in seen)  # values arrive late, but they arrive


def test_structured_event_is_one_json_line():
    line = event_line("kolibri-pre", 180_000, 17, "ckpt_saved", seconds=1.9)
    d = json.loads(line)
    assert "\n" not in line and d["event"] == "ckpt_saved" and d["rank"] == 17
