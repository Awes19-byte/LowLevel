"""A minimal DistributedDataParallel, built the way PyTorch's C++ Reducer works (Lesson 19).

What it reproduces:
  * rank 0 broadcasts parameters and buffers once, so every replica starts identical;
  * gradients are packed into flat buckets in REVERSE parameter order (about the order backward
    produces them); a bucket closes once it reaches its cap, a tensor is never split, and the
    first bucket can have a smaller cap so communication starts early;
  * one autograd hook per parameter (register_post_accumulate_grad_hook, the Python cousin of
    DDP's C++ post-hook on AccumulateGrad) copies the gradient into its bucket slot;
  * a full bucket launches an ASYNC all-reduce while backward keeps running; buckets launch in
    bucket-index order on every rank, so all ranks issue the same collectives in the same order;
  * a callback queued on the autograd engine waits for all buckets at the end of backward,
    divides by the world size and writes the averages back into .grad;
  * no_sync() (gradient accumulation), gradient_as_bucket_view, find_unused_parameters (graph
    traversal + used-bitmap all-reduce), static_graph (traverse once) and a bf16 compression hook.

It is a teaching model: one dtype, one device, no bucket rebuild, no error recovery.
"""
import contextlib
import time

import torch
import torch.distributed as dist

MiB = 1024 * 1024


def assign_buckets(params, cap_bytes, first_cap_bytes=None):
    """Greedy packing in reverse parameter order. Returns a list of buckets (lists of indices)."""
    buckets, cur, size = [], [], 0
    for i in reversed(range(len(params))):
        cur.append(i)
        size += params[i].numel() * params[i].element_size()
        limit = first_cap_bytes if (first_cap_bytes and not buckets) else cap_bytes
        if size >= limit:                       # close AFTER crossing the cap, like the Reducer
            buckets.append(cur)
            cur, size = [], 0
    if cur:
        buckets.append(cur)
    return buckets


def used_params(outputs):
    """Walk the autograd graph from the outputs; return ids of the leaf tensors it reaches.
    This is the per-iteration cost of find_unused_parameters=True. Also returns the node count."""
    stack = [o.grad_fn for o in outputs if torch.is_tensor(o) and o.grad_fn is not None]
    seen, used = set(), set()
    while stack:
        fn = stack.pop()
        if fn is None or fn in seen:
            continue
        seen.add(fn)
        var = getattr(fn, "variable", None)     # AccumulateGrad nodes hold the leaf
        if var is not None:
            used.add(id(var))
        stack.extend(nxt for nxt, _ in fn.next_functions)
    return used, len(seen)


def _flatten(out):
    if torch.is_tensor(out):
        return [out]
    if isinstance(out, dict):
        out = list(out.values())
    if isinstance(out, (list, tuple)):
        return [t for o in out for t in _flatten(o)]
    return []


class _Bucket:
    def __init__(self, index, param_ids, params):
        self.index, self.param_ids = index, param_ids
        self.offsets, off = {}, 0
        for i in param_ids:
            self.offsets[i] = (off, params[i].numel())
            off += params[i].numel()
        dtype = params[param_ids[0]].dtype
        self.buf = torch.zeros(off, dtype=dtype)
        self.nbytes = off * self.buf.element_size()
        self.reset()

    def reset(self):
        self.pending, self.handle, self.wire = len(self.param_ids), None, None

    def view(self, i, p):
        off, n = self.offsets[i]
        return self.buf[off:off + n].view_as(p)


class MiniDDP(torch.nn.Module):
    def __init__(self, module, bucket_cap_mb=25, first_bucket_mb=1, gradient_as_bucket_view=False,
                 find_unused_parameters=False, static_graph=False, compress=None, group=None):
        super().__init__()
        self.module, self.group = module, group
        self.world = dist.get_world_size(group)
        self.as_view, self.find_unused = gradient_as_bucket_view, find_unused_parameters
        self.static_graph, self.compress = static_graph, compress
        with torch.no_grad():                   # 1) identical replicas
            for t in list(module.parameters()) + list(module.buffers()):
                dist.broadcast(t, src=0, group=group)
        self.params = [p for p in module.parameters() if p.requires_grad]
        first = first_bucket_mb * MiB if first_bucket_mb else None
        ids = assign_buckets(self.params, bucket_cap_mb * MiB, first)
        self.buckets = [_Bucket(k, b, self.params) for k, b in enumerate(ids)]
        self.where = {i: b for b in self.buckets for i in b.param_ids}
        for i, p in enumerate(self.params):     # 2) one hook per parameter
            p.register_post_accumulate_grad_hook(self._make_hook(i))
        self.require_sync, self._sync_now = True, True
        self._cached_unused, self.log, self.traversals, self.nodes_visited = None, [], 0, 0
        self._reset_iteration()

    # ---------- forward: decide whether this iteration syncs; find unused params ----------
    def forward(self, *args, **kwargs):
        out = self.module(*args, **kwargs)
        self._sync_now = self.require_sync and torch.is_grad_enabled()  # read at FORWARD time
        self._unused = []
        if self._sync_now and self.find_unused:
            if self.static_graph and self._cached_unused is not None:
                self._unused = self._cached_unused
            else:
                used, nodes = used_params(_flatten(out))
                self.traversals += 1
                self.nodes_visited += nodes
                self._unused = [i for i, p in enumerate(self.params) if id(p) not in used]
                if self.static_graph:
                    self._cached_unused = self._unused
        return out

    @contextlib.contextmanager
    def no_sync(self):
        """Skip the all-reduce; gradients accumulate locally in .grad. Wrap forward AND backward."""
        old, self.require_sync = self.require_sync, False
        try:
            yield
        finally:
            self.require_sync = old

    # ---------- backward: hooks fill buckets, full buckets launch ----------
    def _make_hook(self, i):
        def hook(p):
            if not self._sync_now:
                return
            if not self._started:               # first hook of this backward
                self._started = True
                torch.autograd.Variable._execution_engine.queue_callback(self._finalize)
                for j in self._unused:          # unused params count as ready (zero gradient)
                    self._mark_ready(j, zero=True)
            self.log.append((time.perf_counter(), "ready", i))
            b = self.where[i]
            view = b.view(i, p)
            if self.as_view:
                if p.grad.data_ptr() != view.data_ptr():
                    view.copy_(p.grad)          # first time (or after zero_grad(set_to_none))
                    p.grad = view               # from now on autograd accumulates INTO the bucket
            else:
                view.copy_(p.grad)
            self._used_local[i] = 1
            self._mark_ready(i)
        return hook

    def _mark_ready(self, i, zero=False):
        b = self.where[i]
        if zero:
            b.view(i, self.params[i]).zero_()
        b.pending -= 1
        while self._next < len(self.buckets) and self.buckets[self._next].pending == 0:
            self._launch(self.buckets[self._next])   # strictly in bucket-index order
            self._next += 1

    def _launch(self, b):
        self.log.append((time.perf_counter(), "launch", b.index))
        b.wire = b.buf.to(torch.bfloat16) if self.compress == "bf16" else b.buf
        b.handle = dist.all_reduce(b.wire, async_op=True, group=self.group)

    def _finalize(self):
        self.log.append((time.perf_counter(), "backward_end", None))
        if self._next != len(self.buckets):
            missing = [i for b in self.buckets[self._next:] for i in b.param_ids
                       if self._used_local[i] == 0]
            for b in self.buckets[:self._next]:
                b.handle.wait()                 # drain what was launched before failing
            self._reset_iteration()
            raise RuntimeError(f"bucket {self._next} never became ready: parameters {missing} got no "
                               "gradient. Pass find_unused_parameters=True (DDP raises a similar error).")
        used = self._used_local
        if self.find_unused:                    # which params did ANY rank use?
            dist.all_reduce(used, group=self.group)
        for b in self.buckets:
            b.handle.wait()
            if b.wire is not b.buf:
                b.buf.copy_(b.wire)
            b.buf.div_(self.world)              # SUM -> MEAN (comm hooks must do this too)
            for i in b.param_ids:
                p = self.params[i]
                if used[i] == 0:
                    continue                    # unused on every rank: leave .grad alone
                if self.as_view:
                    p.grad = b.view(i, p)       # .grad IS the bucket: no second copy
                elif p.grad is None:            # unused here, used elsewhere
                    p.grad = b.view(i, p).clone()
                else:
                    p.grad.copy_(b.view(i, p))
        self.log.append((time.perf_counter(), "synced", None))
        self._reset_iteration()

    def _reset_iteration(self):
        self._started, self._next = False, 0
        self._used_local = torch.zeros(len(self.params), dtype=torch.int32)
        for b in self.buckets:
            b.reset()

    def bucket_summary(self):
        return [(b.index, b.nbytes, list(b.param_ids)) for b in self.buckets]
