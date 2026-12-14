"""Ring all-reduce = ring reduce-scatter + ring all-gather, built from batch_isend_irecv.

Works for any world size and any tensor size: torch.tensor_split makes N chunks whose sizes differ
by at most one element, so odd sizes (e.g. 1001 elements on 3 ranks) are fine.
"""
import torch
import torch.distributed as dist

from ring_common import ring_exchange


def ring_all_reduce_(x):
    """In-place SUM all-reduce: N-1 reduce-scatter steps, then N-1 all-gather steps."""
    n, r = dist.get_world_size(), dist.get_rank()
    if n == 1:
        return 0
    chunks = list(torch.tensor_split(x.view(-1), n))   # sizes differ by <= 1 element
    tmp, sent = torch.empty_like(chunks[0]), 0
    for s in range(n - 1):                              # phase 1: reduce-scatter
        send_i, recv_i = (r - s) % n, (r - s - 1) % n
        buf = tmp[: chunks[recv_i].numel()]
        sent += ring_exchange(chunks[send_i], buf)
        chunks[recv_i].add_(buf)                        # add in x's dtype: bf16 rounds per hop
    for s in range(n - 1):                              # phase 2: all-gather
        send_i, recv_i = (r + 1 - s) % n, (r - s) % n
        sent += ring_exchange(chunks[send_i], chunks[recv_i])   # receive straight into place
    return sent                                         # == 2(N-1)/N * S bytes


def ring_reduce_scatter_(x):
    """Phase 1 alone. Returns (index, chunk): rank r ends up owning chunk (r+1) % N, summed over all ranks.

    This is exactly what FSDP keeps after backward: its 1/N shard of the summed gradient.
    """
    n, r = dist.get_world_size(), dist.get_rank()
    chunks = list(torch.tensor_split(x.view(-1), n))
    tmp = torch.empty_like(chunks[0])
    for s in range(n - 1):
        send_i, recv_i = (r - s) % n, (r - s - 1) % n
        buf = tmp[: chunks[recv_i].numel()]
        ring_exchange(chunks[send_i], buf)
        chunks[recv_i].add_(buf)
    own = (r + 1) % n
    return own, chunks[own]
