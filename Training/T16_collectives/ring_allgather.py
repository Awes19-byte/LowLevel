"""Ring all-gather from point-to-point sends: N-1 steps, each rank forwards the block it got last step."""
import torch
import torch.distributed as dist

from ring_common import ring_exchange


def ring_all_gather_(buf):
    """IN-PLACE ring all-gather: on entry my shard sits in block 'rank' of buf."""
    n, r = dist.get_world_size(), dist.get_rank()
    blocks, sent = buf.view(n, -1), 0                  # needs buf.numel() % n == 0
    for s in range(n - 1):
        send_i = (r - s) % n           # step 0: my block; later: the block I just received
        recv_i = (r - s - 1) % n       # left neighbour forwards block r-1-s
        sent += ring_exchange(blocks[send_i], blocks[recv_i])
    return sent                        # == (N-1)/N * buf bytes


def ring_all_gather(x: torch.Tensor) -> torch.Tensor:
    """OUT-OF-PLACE version: returns a new (N, *x.shape) tensor. Costs one local copy of x first."""
    n, r = dist.get_world_size(), dist.get_rank()
    out = torch.empty((n, *x.shape), dtype=x.dtype, device=x.device)
    out[r].copy_(x)                    # the copy an in-place call avoids
    ring_all_gather_(out.view(-1))
    return out
