"""Graph breaks and recompiles: reproduce them, see them in TORCH_LOGS, fix them.

Run (prints the real Dynamo log lines):
    TORCH_LOGS=graph_breaks,recompiles python t13_graph_breaks.py
or just `python t13_graph_breaks.py` (the script turns the same logs on with torch._logging.set_logs).
"""
import torch
from torch._dynamo.testing import CompileCounter


# ---------------------------------------------------------------- 1. a graph break and its fix
def clip_bad(x, w):
    """Scale the activations down if they blow up. `.item()` copies a scalar to the host (a sync), and the
    Python `if` needs that value, so Dynamo must stop the graph here: one graph break, two graphs."""
    y = x @ w
    s = y.abs().amax().item()          # host sync + graph break
    if s > 10.0:                       # Python branch on tensor data
        y = y / s
    return torch.relu(y)


def clip_good(x, w):
    """Same maths, but the decision stays on the GPU: torch.where evaluates both sides and selects.
    No sync, no break, one graph."""
    y = x @ w
    s = y.abs().amax()
    y = torch.where(s > 10.0, y / s, y)
    return torch.relu(y)


def graphs_and_breaks(fn, *args):
    """(number of graphs, number of graph breaks) that Dynamo produces for fn(*args)."""
    torch._dynamo.reset()
    e = torch._dynamo.explain(fn)(*args)
    return e.graph_count, e.graph_break_count, [str(r.reason).splitlines()[0] for r in e.break_reasons]


# ---------------------------------------------------------------- 2. recompiles and their fixes
def sgd_update(p, g, lr):
    return p - lr * g


class Scale(torch.nn.Module):
    """An int attribute that changes (think: a schedule counter stored on the module)."""
    def __init__(self):
        super().__init__()
        self.k = 1

    def forward(self, x):
        return x * self.k


def count_compiles(make_calls):
    """Compile with a counting backend (no codegen, fast) and return how many graphs Dynamo compiled.
    make_calls(compile_fn) must run the calls."""
    torch._dynamo.reset()
    cc = CompileCounter()
    make_calls(lambda f: torch.compile(f, backend=cc))
    return cc.frame_count


def lr_schedule(lrs=(0.1, 0.09, 0.08, 0.07), as_tensor=False):
    """A decaying learning rate passed as a Python float (guarded as a constant, then made dynamic after the
    first change) or as a 0-d tensor (just another input: one graph)."""
    p, g = torch.randn(16), torch.randn(16)
    def run(c):
        f = c(sgd_update)
        for lr in lrs:
            f(p, g, torch.tensor(lr) if as_tensor else lr)
    return count_compiles(run)


def int_attribute(values=(1, 2, 3, 4)):
    m = Scale()
    def run(c):
        cm = c(m)
        for k in values:
            m.k = k
            cm(torch.randn(4))
    return count_compiles(run)


def shapes(lengths=(8, 16, 24, 32), mark=False):
    def run(c):
        f = c(lambda a: (a * 2).sum(0))
        for n in lengths:
            a = torch.randn(n, 4)
            if mark:
                torch._dynamo.mark_dynamic(a, 0)   # tell Dynamo up front: dim 0 varies
            f(a)
    return count_compiles(run)


def fail_on_recompile_raises():
    """In production you want a surprise recompile to be loud, not a silent minute-long stall."""
    torch._dynamo.reset()
    f = torch.compile(lambda a: a + 1, backend="eager")
    f(torch.randn(4))
    torch.compiler.set_stance("fail_on_recompile")
    try:
        f(torch.randn(4, 4))           # new rank -> guard failure -> would recompile
        return False
    except RuntimeError as ex:
        return "fail_on_recompile" in str(ex)
    finally:
        torch.compiler.set_stance("default")


if __name__ == "__main__":
    torch._logging.set_logs(graph_breaks=True, recompiles=True)
    x, w = torch.randn(64, 32), torch.randn(32, 16)
    print("clip_bad :", graphs_and_breaks(clip_bad, x, w)[:2], "(graphs, breaks)")
    print("clip_good:", graphs_and_breaks(clip_good, x, w)[:2])
    print("same result:", torch.allclose(clip_bad(x, w), clip_good(x, w)))
    print("compiles, LR as Python float :", lr_schedule())
    print("compiles, LR as 0-d tensor   :", lr_schedule(as_tensor=True))
    print("compiles, int module attr x4 :", int_attribute())
    print("compiles, 4 shapes (auto)    :", shapes())
    print("compiles, 4 shapes (marked)  :", shapes(mark=True))
    print("fail_on_recompile raises     :", fail_on_recompile_raises())
