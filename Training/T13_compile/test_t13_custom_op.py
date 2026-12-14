"""torch.library.custom_op: opaque to the compiler, but traceable (fake + autograd) (CPU)."""
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(__file__))
import t13_custom_op as co  # noqa: E402


def test_untraceable_code_breaks_and_fullgraph_refuses_it():
    assert co.graphs_and_breaks(co.route_rows_untraceable) == (2, 1)
    assert not co.fullgraph_ok(co.route_rows_untraceable)


def test_custom_op_is_one_node_in_one_graph():
    assert co.graphs_and_breaks(co.route_rows) == (2, 1)              # data-dependent size, flag off
    assert co.graphs_and_breaks(co.route_rows, capture_dynamic=True) == (1, 0)
    assert co.fullgraph_ok(co.route_rows)                             # fullgraph=True turns the flag on


def test_opcheck_passes():
    x, mask, _, _ = co.make_inputs()
    torch.library.opcheck(co.route_rows, (x.detach().requires_grad_(), mask))


def test_compiled_custom_op_matches_eager_values_and_grads():
    torch._dynamo.reset()
    ref_in, cmp_in = co.make_inputs(), co.make_inputs()
    ref = co.expert_ffn(*ref_in, lambda a, m: a[m])
    ref.backward()
    out = torch.compile(co.expert_ffn, fullgraph=True, backend="aot_eager")(*cmp_in, co.route_rows)
    out.backward()
    torch.testing.assert_close(out, ref)
    for a, b in zip((ref_in[0], ref_in[2], ref_in[3]), (cmp_in[0], cmp_in[2], cmp_in[3])):
        torch.testing.assert_close(b.grad, a.grad)
