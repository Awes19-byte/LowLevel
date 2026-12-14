"""Capture a whole training step (forward + backward + AdamW) in one CUDA graph and replay it.

The recipe follows the "whole network capture" pattern in the PyTorch CUDA-semantics notes:
  1. static input buffers (we copy each batch INTO them; never rebind them);
  2. warm up a few real steps on a side stream, so autograd, cuBLAS workspaces and the optimizer state exist;
  3. zero_grad(set_to_none=True), then capture forward, backward and optimizer.step() (capturable=True);
  4. per step: copy the batch in, g.replay().
Also shows three classic failures: a host sync inside capture, lazy state init captured into the graph, and the
`param.grad` side effect that replay does not repeat.
Run: python t13_cudagraph.py
"""
import subprocess
import sys
import time

import torch
import torch.nn as nn

LOSS = nn.MSELoss()


def make_model(layers=16, d=256, device="cuda", seed=0):
    """Many small layers: the step is ~350 small kernels, i.e. launch-bound on purpose."""
    torch.manual_seed(seed)
    mods = []
    for _ in range(layers):
        mods += [nn.Linear(d, d), nn.LayerNorm(d), nn.GELU()]
    return nn.Sequential(*mods, nn.Linear(d, 1)).to(device)


def make_data(steps, batch=32, d=256, device="cuda", seed=1):
    g = torch.Generator(device="cpu").manual_seed(seed)
    return [(torch.randn(batch, d, generator=g).to(device), torch.randn(batch, 1, generator=g).to(device))
            for _ in range(steps)]


def eager_step(model, opt, x, y):
    opt.zero_grad(set_to_none=True)
    loss = LOSS(model(x), y)
    loss.backward()
    opt.step()
    return loss


class GraphedTrainStep:
    """Forward + backward + optimizer step as one CUDA graph."""

    def __init__(self, model, opt, x_shape, y_shape, warmup_batches):
        dev = next(model.parameters()).device
        self.model, self.opt = model, opt
        self.x = torch.zeros(x_shape, device=dev)            # static inputs: the graph reads THESE addresses
        self.y = torch.zeros(y_shape, device=dev)
        self.warmup_losses = []
        side = torch.cuda.Stream()
        side.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(side):                        # warm-up = real eager steps (creates Adam state)
            for xb, yb in warmup_batches:
                self.x.copy_(xb)
                self.y.copy_(yb)
                self.warmup_losses.append(eager_step(model, opt, self.x, self.y).item())
        torch.cuda.current_stream().wait_stream(side)
        self.graph = torch.cuda.CUDAGraph()
        opt.zero_grad(set_to_none=True)                      # grads get allocated inside the graph's pool
        with torch.cuda.graph(self.graph):
            self.loss = LOSS(model(self.x), self.y)          # static output: overwritten by every replay
            self.loss.backward()
            opt.step()

    def __call__(self, x, y):
        self.x.copy_(x)                                      # copy_, never self.x = x
        self.y.copy_(y)
        self.graph.replay()
        return self.loss


def train_eager(batches, **kw):
    m = make_model(**kw)
    opt = torch.optim.AdamW(m.parameters(), lr=1e-3, capturable=True)
    losses = [eager_step(m, opt, x, y).item() for x, y in batches]
    return m, losses


def train_graphed(batches, warmup=3, **kw):
    m = make_model(**kw)
    opt = torch.optim.AdamW(m.parameters(), lr=1e-3, capturable=True)
    step = GraphedTrainStep(m, opt, batches[0][0].shape, batches[0][1].shape, batches[:warmup])
    losses = step.warmup_losses + [step(x, y).item() for x, y in batches[warmup:]]
    return m, losses


def train_graphed_without_warmup(batches, **kw):
    """BUG on purpose: capture before the optimizer state exists. AdamW's lazy init (zeros for exp_avg, exp_avg_sq,
    step) runs as kernels during capture, so EVERY replay re-zeroes the state: each step is 'step 1' again."""
    m = make_model(**kw)
    opt = torch.optim.AdamW(m.parameters(), lr=1e-3, capturable=True)
    x, y = torch.zeros_like(batches[0][0]), torch.zeros_like(batches[0][1])
    side = torch.cuda.Stream()
    side.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(side):                            # warm up forward/backward only, no optimizer step
        for _ in range(3):
            opt.zero_grad(set_to_none=True)
            LOSS(m(x), y).backward()
    torch.cuda.current_stream().wait_stream(side)
    g = torch.cuda.CUDAGraph()
    opt.zero_grad(set_to_none=True)
    with torch.cuda.graph(g):
        LOSS(m(x), y).backward()
        opt.step()
    for xb, yb in batches:
        x.copy_(xb)
        y.copy_(yb)
        g.replay()
    torch.cuda.synchronize()
    return m, opt


def grads_vanish_demo():
    """Capture forward+backward only (optimizer outside the graph, as many frameworks do). If anything sets
    param.grad = None after capture (zero_grad's default!), replay still writes the gradient memory, but the Python
    attribute is gone, so the optimizer silently skips every parameter. Returns (grads_are_none, params_unchanged)."""
    m = make_model(layers=2)
    opt = torch.optim.SGD(m.parameters(), lr=0.1)
    x, y = torch.randn(32, 256, device="cuda"), torch.randn(32, 1, device="cuda")
    side = torch.cuda.Stream()
    side.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(side):
        for _ in range(3):
            m.zero_grad(set_to_none=True)
            LOSS(m(x), y).backward()
    torch.cuda.current_stream().wait_stream(side)
    g = torch.cuda.CUDAGraph()
    m.zero_grad(set_to_none=True)
    with torch.cuda.graph(g):
        LOSS(m(x), y).backward()
    before = [p.detach().clone() for p in m.parameters()]
    opt.zero_grad()                                          # set_to_none=True by default
    g.replay()
    opt.step()
    torch.cuda.synchronize()
    return (all(p.grad is None for p in m.parameters()),
            all(torch.equal(a, p) for a, p in zip(before, m.parameters())))


SYNC_IN_CAPTURE = r"""
import torch
x = torch.randn(1024, device="cuda")
g = torch.cuda.CUDAGraph()
try:
    with torch.cuda.graph(g):
        y = x * 2
        if y.sum().item() > 0:      # .item() = device-to-host copy + sync: illegal while capturing
            y = y + 1
    print("CAPTURED")
except Exception as e:
    print("FAILED", type(e).__name__)
"""


def sync_in_capture_fails():
    """Run in a fresh process: a failed capture can leave the CUDA context unusable."""
    r = subprocess.run([sys.executable, "-c", SYNC_IN_CAPTURE], capture_output=True, text=True, timeout=120)
    return r.stdout.strip().splitlines()[-1] if r.stdout.strip() else r.stderr[-300:]


def median_ms(fn, iters=40, warmup=5):
    """Wall-clock median per call, synchronising after each call (we want end-to-end step time here)."""
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    ts = []
    for _ in range(iters):
        t0 = time.perf_counter()
        fn()
        torch.cuda.synchronize()
        ts.append((time.perf_counter() - t0) * 1e3)
    return sorted(ts)[len(ts) // 2]


def timing(layers=16):
    batches = make_data(4)
    m = make_model(layers=layers)
    opt = torch.optim.AdamW(m.parameters(), lr=1e-3, capturable=True)
    x, y = batches[0]
    t_eager = median_ms(lambda: eager_step(m, opt, x, y))
    step = GraphedTrainStep(m, opt, x.shape, y.shape, batches[:3])
    t_graph = median_ms(lambda: step(x, y))
    return t_eager, t_graph


def kernels_per_step(layers=16):
    from torch.profiler import ProfilerActivity, profile
    m = make_model(layers=layers)
    opt = torch.optim.AdamW(m.parameters(), lr=1e-3, capturable=True)
    x, y = make_data(1)[0]
    eager_step(m, opt, x, y)
    with profile(activities=[ProfilerActivity.CUDA]) as p:
        eager_step(m, opt, x, y)
        torch.cuda.synchronize()
    return sum(1 for e in p.events() if e.device_type == torch.autograd.DeviceType.CUDA)


if __name__ == "__main__":
    batches = make_data(20)
    me, le = train_eager(batches)
    mg, lg = train_graphed(batches)
    print("bitwise-equal parameters after 20 steps:", all(torch.equal(a, b) for a, b in zip(me.parameters(), mg.parameters())))
    print("final loss eager / graphed:", le[-1], lg[-1])
    mb, _ = train_graphed_without_warmup(batches)
    print("no-warm-up capture, max |param diff| vs eager:",
          max((a - b).abs().max().item() for a, b in zip(me.parameters(), mb.parameters())))
    print("grads vanish (grad is None, params unchanged):", grads_vanish_demo())
    print(".item() inside capture:", sync_in_capture_fails())
    print("kernels in one eager step:", kernels_per_step())
    for L in (4, 16, 64):
        te, tg = timing(L)
        print(f"layers={L:3d}: eager {te:6.2f} ms/step   graph replay {tg:6.2f} ms/step   speed-up {te / tg:4.1f}x")
    print("reserved by the caching allocator (incl. graph pools): %.0f MiB" % (torch.cuda.memory_reserved() / 2**20))
