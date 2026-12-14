"""Hand-written Megatron tensor parallelism: the R3 coding drill.

Megatron (Shoeybi et al. 2019) needs two conjugate autograd operators:
  f  CopyToTP     identity forward, all-reduce backward   (input of a column-parallel GEMM)
  g  ReduceFromTP all-reduce forward, identity backward   (output of a row-parallel GEMM)
With sequence parallelism (Korthikanti et al. 2022) the same places use
  GatherFromSP    all-gather over tokens forward, reduce-scatter backward
  ScatterToSP     reduce-scatter over tokens forward, all-gather backward
Activations here are [tokens, hidden], so tokens are dim 0. Megatron keeps [s, b, h] for the same reason:
a collective on the leading dim moves contiguous blocks.
"""
import torch
import torch.distributed as dist
import torch.nn.functional as F

CALLS = {"all_reduce": 0, "all_gather": 0, "reduce_scatter": 0}     # per-process counter, read by the tests


def _all_reduce(x, group):
    CALLS["all_reduce"] += 1
    x = x.clone()                          # Megatron reduces in place; the copy keeps this version obviously safe
    dist.all_reduce(x, group=group)
    return x


def _all_gather0(x, group):
    CALLS["all_gather"] += 1
    out = x.new_empty((dist.get_world_size(group) * x.shape[0],) + tuple(x.shape[1:]))
    dist.all_gather_single(out, x.contiguous(), group=group)
    return out


def _reduce_scatter0(x, group):
    CALLS["reduce_scatter"] += 1
    out = x.new_empty((x.shape[0] // dist.get_world_size(group),) + tuple(x.shape[1:]))
    dist.reduce_scatter_single(out, x.contiguous(), group=group)
    return out


class CopyToTP(torch.autograd.Function):            # f: X is replicated, so its partial grads must be summed
    @staticmethod
    def forward(ctx, x, group):
        ctx.group = group
        return x.view_as(x)

    @staticmethod
    def backward(ctx, dx):
        return _all_reduce(dx, ctx.group), None


class ReduceFromTP(torch.autograd.Function):        # g: sum the partial outputs of the row-parallel GEMM
    @staticmethod
    def forward(ctx, z, group):
        return _all_reduce(z, group)

    @staticmethod
    def backward(ctx, dz):
        return dz, None                             # dZ is already identical on every rank


class GatherFromSP(torch.autograd.Function):        # SP form of f
    @staticmethod
    def forward(ctx, x, group):
        ctx.group = group
        return _all_gather0(x, group)

    @staticmethod
    def backward(ctx, dx):
        return _reduce_scatter0(dx, ctx.group), None


class ScatterToSP(torch.autograd.Function):         # SP form of g
    @staticmethod
    def forward(ctx, z, group):
        ctx.group = group
        return _reduce_scatter0(z, group)

    @staticmethod
    def backward(ctx, dz):
        return _all_gather0(dz, ctx.group), None


class GatherLastDim(torch.autograd.Function):       # test helper: reassemble column shards [T, n] -> [T, t*n]
    @staticmethod
    def forward(ctx, y, group):
        ctx.group, ctx.n = group, y.shape[-1]
        parts = [torch.empty_like(y) for _ in range(dist.get_world_size(group))]
        dist.all_gather(parts, y.contiguous(), group=group)
        return torch.cat(parts, dim=-1)

    @staticmethod
    def backward(ctx, dy):
        r = dist.get_rank(ctx.group)
        return dy[..., r * ctx.n:(r + 1) * ctx.n].contiguous(), None


def col_shard(t, group, dim=0):
    """This rank's contiguous 1/tp slice of t along dim (nn.Linear weights are [out, in])."""
    tp, r = dist.get_world_size(group), dist.get_rank(group)
    n = t.shape[dim] // tp
    return t.detach().narrow(dim, r * n, n).clone()


class ColumnParallelLinear(torch.nn.Module):
    """Y_i = X A_i. Keeps output rows [r*n, (r+1)*n) of the nn.Linear weight, i.e. columns of A = W^T."""

    def __init__(self, full, group, sequence_parallel=False, gather_output=False):
        super().__init__()
        self.group, self.sp, self.gather_output = group, sequence_parallel, gather_output
        self.weight = torch.nn.Parameter(col_shard(full.weight, group, 0))
        self.bias = None if full.bias is None else torch.nn.Parameter(col_shard(full.bias, group, 0))

    def forward(self, x):
        x = GatherFromSP.apply(x, self.group) if self.sp else CopyToTP.apply(x, self.group)
        y = F.linear(x, self.weight, self.bias)           # no communication: each rank owns whole columns
        return GatherLastDim.apply(y, self.group) if self.gather_output else y


class RowParallelLinear(torch.nn.Module):
    """Z = sum_i Y_i B_i. Keeps input columns [r*k, (r+1)*k) of the weight, i.e. rows of B = W^T."""

    def __init__(self, full, group, sequence_parallel=False):
        super().__init__()
        self.group, self.sp = group, sequence_parallel
        self.weight = torch.nn.Parameter(col_shard(full.weight, group, 1))
        self.bias = None if full.bias is None else torch.nn.Parameter(full.bias.detach().clone())

    def forward(self, y_shard):
        z = F.linear(y_shard, self.weight)                # full-shape PARTIAL sum
        z = ScatterToSP.apply(z, self.group) if self.sp else ReduceFromTP.apply(z, self.group)
        return z if self.bias is None else z + self.bias  # bias added once, after the reduction


class ParallelSwiGLU(torch.nn.Module):
    """w2(silu(w1 x) * w3 x) with w1, w3 column-parallel and w2 row-parallel.

    One input operator serves both w1 and w3, so the block costs exactly one collective forward and one
    backward (TP), or one all-gather + one reduce-scatter each way (SP). Megatron additionally drops the
    gathered input after forward and re-gathers it in backward (one more all-gather, overlapped).
    """

    def __init__(self, w1, w3, w2, group, sequence_parallel=False):
        super().__init__()
        self.group, self.sp = group, sequence_parallel
        self.w1 = torch.nn.Parameter(col_shard(w1.weight, group, 0))
        self.w3 = torch.nn.Parameter(col_shard(w3.weight, group, 0))
        self.w2 = torch.nn.Parameter(col_shard(w2.weight, group, 1))

    def forward(self, x):
        x = GatherFromSP.apply(x, self.group) if self.sp else CopyToTP.apply(x, self.group)
        y = F.silu(F.linear(x, self.w1)) * F.linear(x, self.w3)       # [T, ffn/tp], purely local
        z = F.linear(y, self.w2)                                       # partial sum [T, h]
        return ScatterToSP.apply(z, self.group) if self.sp else ReduceFromTP.apply(z, self.group)


def allreduce_replicated_grads(params, group):
    """Under SP a replicated parameter used on a token shard (norm weight, row-parallel bias) gets only a
    PARTIAL gradient on each rank. Megatron all-reduces these over the TP group; DTensor does it for you
    because the gradient is a Partial placement."""
    for p in params:
        if p.grad is not None:
            dist.all_reduce(p.grad, group=group)
