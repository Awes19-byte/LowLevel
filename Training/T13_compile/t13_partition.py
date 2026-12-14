"""What does AOTAutograd's partitioner save for backward? A SwiGLU MLP, two partitioners.

default_partition                    = what eager autograd does: keep every intermediate the backward reads.
min_cut_rematerialization_partition  = what torch.compile uses for training: keep the matmul outputs, recompute the
                                       cheap pointwise ops (silu, mul) inside the fused backward kernel.
Run: python t13_partition.py
"""
import torch
import torch.nn.functional as F
from functorch.compile import (aot_function, default_partition, make_boxed_func,
                               min_cut_rematerialization_partition)


def swiglu_mlp(x, w1, w3, w2):
    g = x @ w1               # gate projection  (matmul: never recomputed by min-cut)
    u = x @ w3               # up projection    (matmul)
    h = F.silu(g) * u        # pointwise: cheap to recompute, fusible
    return h @ w2


def saved_for_backward(partition_fn, T=64, d=256, f=128):
    """Return {'saved': [(name, shape, is_view_of_input)], 'bw_ops': set of ATen ops in the backward graph}."""
    info = {}

    def fw_compiler(gm, _):
        out = next(n for n in gm.graph.nodes if n.op == "output").args[0]
        inputs = {n.name for n in gm.graph.nodes if n.op == "placeholder"}
        saved = []
        for n in out[1:]:                                   # out[0] is the real output, the rest are saved
            is_input_view = n.name in inputs or (n.op == "call_function" and "aten.t" in str(n.target)
                                                 and n.args[0].name in inputs)
            saved.append((n.name, tuple(n.meta["val"].shape), is_input_view))
        info["saved"] = saved
        return make_boxed_func(gm.forward)

    def bw_compiler(gm, _):
        info["bw_ops"] = {str(n.target) for n in gm.graph.nodes if n.op == "call_function"}
        return make_boxed_func(gm.forward)

    fn = aot_function(swiglu_mlp, fw_compiler, bw_compiler, partition_fn=partition_fn)
    g = torch.Generator().manual_seed(0)
    args = [torch.randn(T, d, generator=g, requires_grad=True), torch.randn(d, f, generator=g, requires_grad=True),
            torch.randn(d, f, generator=g, requires_grad=True), torch.randn(f, d, generator=g, requires_grad=True)]
    fn(*args).sum().backward()
    return info


def activation_elements(info):
    """Elements of NEW memory kept alive for backward (inputs and transposed views of inputs are free)."""
    total = 0
    for _, shape, is_view in info["saved"]:
        if not is_view:
            n = 1
            for s in shape:
                n *= s
            total += n
    return total


if __name__ == "__main__":
    for name, p in [("default (eager-like)", default_partition), ("min-cut (torch.compile)", min_cut_rematerialization_partition)]:
        i = saved_for_backward(p)
        acts = [s for s in i["saved"] if not s[2]]
        print(f"{name:24s} saves {[a[0] for a in acts]} -> {activation_elements(i)} elements;"
              f" backward recomputes silu: {'aten.silu.default' in i['bw_ops']}")
