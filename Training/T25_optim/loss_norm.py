"""Loss normalisation with packing/masking + gradient accumulation (GA) + data parallelism (DP).

Correct: one optimizer step minimises the mean over EVERY target token in the global batch,
    L = (sum over ranks r, micro-batches k, valid tokens t of loss_t) / N_global.
Each micro-batch back-propagates (sum of its token losses) / N_global, where N_global is one scalar
all-reduced (SUM) over the DP ranks, and the gradient reduction over DP must then SUM, not average.

The bug (the October 2024 Hugging Face Trainer bug): each micro-batch takes its own mean, divides by
GA, and DDP/FSDP averages over ranks -> a mean of means. A token in a micro-batch with n targets gets
weight n_mean / n instead of 1. It vanishes only when every micro-batch has the same target count.

What is here
- token_weights(): the per-token weight each scheme gives, from the target counts alone.
- run_gloo_demo(): DP=2 x GA=2 on CPU (gloo), uneven label masks, vs a one-process reference, for
  three recipes: global-token (correct), mean-of-means (bug), and global-token + AVG (1/DP scale bug).

Run:  python loss_norm.py
"""
import copy
import os
import socket

import torch
import torch.distributed as dist
import torch.multiprocessing as mp
import torch.nn as nn
import torch.nn.functional as F

IGNORE = -100


def token_weights(counts):
    """counts[r][k] = target tokens in micro-batch k on rank r.
    Returns (correct, buggy) weight per token for every micro-batch, relative to 1/N_global."""
    flat = [n for rank in counts for n in rank]
    N, M = sum(flat), len(flat)
    correct = [1.0 for _ in flat]
    buggy = [N / (M * n) if n else 0.0 for n in flat]      # (1/(M*n)) / (1/N)
    return correct, buggy


class TinyLM(nn.Module):
    def __init__(self, vocab=32, d=16):
        super().__init__()
        self.emb = nn.Embedding(vocab, d)
        self.mlp = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Linear(4 * d, d))
        self.head = nn.Linear(d, vocab, bias=False)

    def forward(self, tok):
        return self.head(self.mlp(self.emb(tok)))


def make_batch(seed=42, n_seq=4, seq=8, vocab=32, valid=(8, 1, 5, 2)):
    """Packed-style batch whose sequences have UNEVEN numbers of valid targets (masks, SFT prompts...)."""
    g = torch.Generator().manual_seed(seed)
    tok = torch.randint(0, vocab, (n_seq, seq), generator=g)
    lab = torch.randint(0, vocab, (n_seq, seq), generator=g)
    for i, n in enumerate(valid):
        lab[i, n:] = IGNORE
    return tok, lab


def ce_sum(model, tok, lab):
    return F.cross_entropy(model(tok).flatten(0, 1), lab.flatten(), ignore_index=IGNORE, reduction="sum")


def ce_mean(model, tok, lab):
    return F.cross_entropy(model(tok).flatten(0, 1), lab.flatten(), ignore_index=IGNORE)


def reference_grads(seed=0):
    """One process, the whole global batch, mean over all valid tokens."""
    torch.manual_seed(seed)
    model = TinyLM()
    tok, lab = make_batch()
    ce_mean(model, tok, lab).backward()
    return model, [p.grad.clone() for p in model.parameters()]


def accumulate(model, micro_batches, recipe, world):
    """Run GA over this rank's micro-batches, then the DP gradient reduction for `recipe`."""
    if recipe in ("global_tokens", "global_tokens_avg"):
        n = torch.tensor(float(sum(int((lab != IGNORE).sum()) for _, lab in micro_batches)))
        dist.all_reduce(n)                               # ONE scalar: the global target count
        for tok, lab in micro_batches:
            (ce_sum(model, tok, lab) / n).backward()
    elif recipe == "mean_of_means":
        for tok, lab in micro_batches:
            (ce_mean(model, tok, lab) / len(micro_batches)).backward()
    else:
        raise ValueError(recipe)
    for p in model.parameters():
        dist.all_reduce(p.grad)                          # SUM over DP
        if recipe in ("mean_of_means", "global_tokens_avg"):
            p.grad /= world                              # DDP/FSDP-style average


def _free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _worker(rank, world, port, recipe, q):
    os.environ["MASTER_ADDR"], os.environ["MASTER_PORT"] = "127.0.0.1", str(port)
    torch.set_num_threads(1)
    dist.init_process_group("gloo", rank=rank, world_size=world)
    try:
        ref_model, ref_grads = reference_grads()
        model = copy.deepcopy(ref_model)
        model.zero_grad(set_to_none=True)
        tok, lab = make_batch()
        ga = tok.shape[0] // world
        mbs = [(tok[k * world + rank:k * world + rank + 1], lab[k * world + rank:k * world + rank + 1])
               for k in range(ga)]                       # rank r gets sequences r, r+world, ...
        accumulate(model, mbs, recipe, world)
        grads = [p.grad for p in model.parameters()]
        rel = max(float((a - b).norm() / b.norm()) for a, b in zip(grads, ref_grads))
        norm_ratio = float(torch.nn.utils.get_total_norm(grads) / torch.nn.utils.get_total_norm(ref_grads))
        # AdamW sees the same update for g and g/2 (scale invariance) as long as |g| >> eps
        upd = []
        for scale in (1.0, 1.0 / world):
            m = copy.deepcopy(ref_model)
            for p, g in zip(m.parameters(), ref_grads):
                p.grad = g * scale
            before = [p.detach().clone() for p in m.parameters()]
            torch.optim.AdamW(m.parameters(), lr=1e-3, eps=1e-15, weight_decay=0.0).step()
            upd.append(torch.cat([(p.detach() - b).flatten() for p, b in zip(m.parameters(), before)]))
        adam_rel = float((upd[0] - upd[1]).norm() / upd[0].norm())
        if rank == 0:
            q.put({"rel_err": rel, "norm_ratio": norm_ratio, "adam_update_rel_diff": adam_rel})
    finally:
        dist.destroy_process_group()


def run_gloo_demo(recipe, world=2):
    ctx = mp.get_context("spawn")
    q = ctx.Queue()
    port = _free_port()
    procs = [ctx.Process(target=_worker, args=(r, world, port, recipe, q)) for r in range(world)]
    for p in procs:
        p.start()
    out = q.get(timeout=120)
    for p in procs:
        p.join(timeout=120)
        if p.exitcode != 0:
            raise RuntimeError(f"worker exited with {p.exitcode}")
    return out


if __name__ == "__main__":
    for recipe in ("global_tokens", "mean_of_means", "global_tokens_avg"):
        r = run_gloo_demo(recipe)
        print(f"{recipe:18s} max rel. grad error vs reference {r['rel_err']:.2e}   "
              f"grad-norm ratio {r['norm_ratio']:.3f}   (AdamW update for g vs g/DP differs by "
              f"{r['adam_update_rel_diff']:.1e})")
    c, b = token_weights([[49152, 45000], [49152, 49152]])
    print("Kolibri-like micro-batches 49,152/45,000 targets -> bug weights:", [round(x, 3) for x in b])
    c, b = token_weights([[50, 2000], [800, 1200]])
    print("SFT-like micro-batches 50/2000/800/1200 targets -> bug weights:", [round(x, 2) for x in b])
