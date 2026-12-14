"""Opaque but traceable: wrapping code the compiler cannot (or should not) trace as a torch.library custom op.

The MoE-flavoured example: gather the rows routed to one expert. The number of rows depends on the data (an
"unbacked" size), which is exactly what makes MoE hard for compilers and CUDA graphs.
  * route_rows_untraceable: stands in for a C extension / communication library Dynamo cannot see into
    (we use @torch.compiler.disable to get the same effect): a graph break, and fullgraph=True refuses it.
  * t13::route_rows: the same code registered with torch.library.custom_op + register_fake + register_autograd.
    Dynamo puts ONE node in the graph, AOTAutograd builds the joint graph through it, fullgraph=True works.
    Because its output size is data-dependent, a non-fullgraph compile still breaks there unless
    torch._dynamo.config.capture_dynamic_output_shape_ops is True (fullgraph=True switches it on).
Run: python t13_custom_op.py
"""
import torch
import torch.nn.functional as F
from torch import Tensor


@torch.compiler.disable
def route_rows_untraceable(x: Tensor, mask: Tensor) -> Tensor:
    return x[mask]


@torch.library.custom_op("t13::route_rows", mutates_args=())        # mutates nothing: say so exactly
def route_rows(x: Tensor, mask: Tensor) -> Tensor:
    return x[mask].clone()           # real kernel; a custom op must not return a view of its input


@route_rows.register_fake
def _route_rows_fake(x, mask):
    """Shapes only, no data, no sync. The row count is data-dependent -> a new unbacked SymInt."""
    n = torch.library.get_ctx().new_dynamic_size()
    return x.new_empty(n, x.shape[1])


def _setup_context(ctx, inputs, output):
    x, mask = inputs
    ctx.save_for_backward(mask)
    ctx.n_rows = x.shape[0]


def _backward(ctx, grad_rows):
    (mask,) = ctx.saved_tensors
    grad_x = grad_rows.new_zeros(ctx.n_rows, grad_rows.shape[1]).masked_scatter(mask.unsqueeze(1), grad_rows)
    return grad_x, None              # no gradient for the boolean mask


route_rows.register_autograd(_backward, setup_context=_setup_context)


def expert_ffn(x, mask, w1, w2, gather):
    """norm -> gather the routed rows -> tiny expert MLP -> sum. Compute before AND after the gather."""
    h = F.rms_norm(x, (x.shape[1],))
    rows = gather(h, mask)
    return (F.silu(rows @ w1) @ w2).sum()


def make_inputs(T=64, d=32, f=16, seed=0):
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(T, d, generator=g, requires_grad=True)
    mask = torch.rand(T, generator=g) > 0.5
    w1 = torch.randn(d, f, generator=g, requires_grad=True)
    w2 = torch.randn(f, d, generator=g, requires_grad=True)
    return x, mask, w1, w2


def graphs_and_breaks(gather, capture_dynamic=False):
    """explain() runs Dynamo with fullgraph=False. A data-dependent output shape is a graph break there unless
    capture_dynamic_output_shape_ops is on (fullgraph=True turns it on for you)."""
    torch._dynamo.reset()
    with torch._dynamo.config.patch(capture_dynamic_output_shape_ops=capture_dynamic):
        e = torch._dynamo.explain(expert_ffn)(*make_inputs(), gather)
    return e.graph_count, e.graph_break_count


def fullgraph_ok(gather):
    torch._dynamo.reset()
    try:
        torch.compile(expert_ffn, fullgraph=True, backend="aot_eager")(*make_inputs(), gather)
        return True
    except Exception:  # torch._dynamo.exc.Unsupported for the disabled function
        return False


if __name__ == "__main__":
    print("untraceable gather: (graphs, breaks) =", graphs_and_breaks(route_rows_untraceable),
          " fullgraph ok:", fullgraph_ok(route_rows_untraceable))
    print("custom op gather  : (graphs, breaks) =", graphs_and_breaks(route_rows),
          " <- 'Dynamic shape operator' break: the row count is data-dependent")
    print("custom op + capture_dynamic_output_shape_ops:", graphs_and_breaks(route_rows, capture_dynamic=True),
          " fullgraph ok:", fullgraph_ok(route_rows))
    x, mask, w1, w2 = make_inputs()
    torch.library.opcheck(route_rows, (x.detach().requires_grad_(), mask))
    print("opcheck (schema, fake, autograd registration, aot_dispatch): passed")
