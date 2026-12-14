"""T28 spot-the-bug exercise: a DDP + gradient-accumulation loop with TEN planted bugs.

Read it and find them (slow / hang / silently wrong). Do NOT launch it on a cluster: one bug
hangs the job at the first logging step. The answers are marked FIX 1..10 in fixed_train_loop.py,
and test_t28_bugs.py turns each bug into a test that fails on the buggy pattern.
"""
import time

import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, DistributedSampler


def pad_to_longest(batch):                      # batch: list of (tokens, labels), varying length
    L = max(len(t) for t, _ in batch)
    tok = torch.stack([F.pad(t, (0, L - len(t))) for t, _ in batch])
    lab = torch.stack([F.pad(l, (0, L - len(l)), value=-100) for _, l in batch])
    return tok, lab


def train(model_fn, dataset, epochs=2, ga=4, log_every=50):
    dist.init_process_group("nccl")
    rank = dist.get_rank()
    device = torch.device("cuda")
    model = DDP(model_fn().to(device))
    model = torch.compile(model, dynamic=False)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-4, fused=True)
    sampler = DistributedSampler(dataset, shuffle=True)
    loader = DataLoader(dataset, batch_size=8, sampler=sampler, collate_fn=pad_to_longest)
    step = 0
    for epoch in range(epochs):
        for i, (tok, lab) in enumerate(loader):
            t0 = time.time()
            tok, lab = tok.to(device), lab.to(device)
            logits = model(tok)
            loss = F.cross_entropy(logits.flatten(0, 1), lab.flatten(), ignore_index=-100)
            (loss / ga).backward()
            print(f"rank {rank} micro-step loss {loss.item():.4f}")
            if (i + 1) % ga == 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                opt.zero_grad(set_to_none=True)
                step += 1
                if rank == 0 and step % log_every == 0:
                    dist.all_reduce(loss)
                    print(f"step {step}: {(time.time() - t0) * 1e3:.1f} ms")
    dist.destroy_process_group()
