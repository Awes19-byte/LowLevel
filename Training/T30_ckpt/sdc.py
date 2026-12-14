"""Cross-replica fingerprints: a cheap silent-data-corruption tripwire (Lesson 30, N5).

Data-parallel replicas receive the same all-reduced gradients and run the same optimizer, so after every
step they must hold bit-identical weights. Hash the local shards, compare the hashes across the
*replicate* dimension of the mesh (e.g. Kolibri's DP6: ranks r, r+128, ..., r+640 hold the same shard),
and the odd one out is the suspect GPU.
"""
import torch
import torch.distributed as dist


@torch.no_grad()
def fingerprint(params):
    """Exact 64-bit fingerprint of the local shards: raw bytes weighted by position (any bit flip shows)."""
    h = torch.zeros((), dtype=torch.int64)
    for i, p in enumerate(params):
        local = p.to_local() if hasattr(p, "to_local") else p
        b = local.detach().contiguous().reshape(-1).view(torch.uint8).to(torch.int64)   # raw bytes, 1-D
        w = torch.arange(b.numel(), dtype=torch.int64) % 65_521 + 1             # position weights in [1, 65521]
        h += (b * w).sum() * (i + 1)                # one flipped bit changes h by +-2^k * w * (i+1) != 0
    return h


def odd_replicas(params, replicate_group):
    """Ranks (in the replicate group) whose fingerprint differs from the majority."""
    h = fingerprint(params).reshape(1)
    allh = [torch.zeros_like(h) for _ in range(dist.get_world_size(replicate_group))]
    dist.all_gather(allh, h, group=replicate_group)
    allh = torch.cat(allh)
    majority = torch.mode(allh).values
    return (allh != majority).nonzero().flatten().tolist()
