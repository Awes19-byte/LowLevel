"""T28: the spot-the-bug loop with all ten bugs fixed (FIX n marks bug n).

Runs on GPUs with NCCL or on CPU with gloo:
    torchrun --nproc_per_node=2 Training/T28_guardrails/fixed_train_loop.py
"""
import contextlib
import itertools
import os

import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, DistributedSampler

IGNORE = -100


def pad_to(seq_len):
    """FIX 10: one static shape per batch -> one compile (pre-training packs to a fixed length)."""
    def collate(batch):
        tok = torch.stack([F.pad(t[:seq_len], (0, seq_len - len(t[:seq_len]))) for t, _ in batch])
        lab = torch.stack([F.pad(l[:seq_len], (0, seq_len - len(l[:seq_len])), value=IGNORE) for _, l in batch])
        return tok, lab
    return collate


def train(model_fn, dataset, epochs=2, ga=4, log_every=50, seq_len=64, batch_size=8,
          num_workers=2, compile_backend="inductor", lr=3e-4):
    on_gpu = torch.cuda.is_available() and os.environ.get("T28_FORCE_CPU") != "1"
    if on_gpu:
        local_rank = int(os.environ.get("LOCAL_RANK", 0))
        torch.cuda.set_device(local_rank)                                   # FIX 2
        device = torch.device("cuda", local_rank)
    else:
        device = torch.device("cpu")
    if not dist.is_initialized():
        dist.init_process_group("nccl" if on_gpu else "gloo")
    rank, world = dist.get_rank(), dist.get_world_size()
    ddp = DDP(model_fn().to(device), device_ids=[device.index] if on_gpu else None)
    model = torch.compile(ddp, backend=compile_backend)                     # FIX 10 (static shapes)
    opt = torch.optim.AdamW(ddp.parameters(), lr=lr, fused=on_gpu)
    sampler = DistributedSampler(dataset, shuffle=True, seed=0)
    loader = DataLoader(dataset, batch_size=batch_size, sampler=sampler, collate_fn=pad_to(seq_len),
                        num_workers=num_workers, pin_memory=on_gpu,         # FIX 7
                        persistent_workers=num_workers > 0, drop_last=True)
    amp = torch.autocast(device.type, dtype=torch.bfloat16)                 # FIX 8
    loss_sum = torch.zeros((), device=device)                               # FIX 1: stays on device
    tok_sum = torch.zeros((), device=device)
    timer = [torch.cuda.Event(enable_timing=True) for _ in range(2)] if on_gpu else None
    step, history = 0, []
    for epoch in range(epochs):
        sampler.set_epoch(epoch)                                            # FIX 3
        it = iter(loader)
        while len(mbs := list(itertools.islice(it, ga))) == ga:
            if timer:
                timer[0].record()                                           # FIX 5: CUDA events
            mbs = [(t.to(device, non_blocking=True), l.to(device, non_blocking=True)) for t, l in mbs]
            n_tok = torch.stack([(l != IGNORE).sum() for _, l in mbs]).sum().float()
            dist.all_reduce(n_tok)                                          # FIX 4: GLOBAL target count
            for k, (tok, lab) in enumerate(mbs):
                last = k == ga - 1
                with contextlib.nullcontext() if last else ddp.no_sync():  # FIX 9: fwd AND bwd inside
                    with amp:
                        logits = model(tok)
                    s = F.cross_entropy(logits.flatten(0, 1).float(), lab.flatten(),
                                        ignore_index=IGNORE, reduction="sum")
                    (s * world / n_tok).backward()                          # DDP averages -> x world
                loss_sum += s.detach()
            tok_sum += n_tok
            torch.nn.utils.clip_grad_norm_(ddp.parameters(), 1.0)
            opt.step()
            opt.zero_grad(set_to_none=True)
            step += 1
            if timer:
                timer[1].record()
            if step % log_every == 0:                                       # FIX 6: EVERY rank joins
                dist.all_reduce(loss_sum)
                mean = (loss_sum / tok_sum).item()                          # one sync per log_every steps
                ms = timer[0].elapsed_time(timer[1]) if timer else float("nan")  # .item() synced already
                history.append(mean)
                if rank == 0:
                    print(f"step {step}: loss {mean:.4f}, last step {ms:.1f} ms")
                loss_sum.zero_()
                tok_sum.zero_()
    return history


class TinyLM(nn.Module):
    def __init__(self, vocab=64, d=64):
        super().__init__()
        self.emb, self.head = nn.Embedding(vocab, d), nn.Linear(d, vocab)
        self.mlp = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Linear(4 * d, d))

    def forward(self, tok):
        return self.head(self.mlp(self.emb(tok)))


def toy_dataset(n=256, vocab=64, seed=0):
    """Variable-length sequences of a learnable pattern (next token = token + 1 mod vocab)."""
    g = torch.Generator().manual_seed(seed)
    data = []
    for _ in range(n):
        L = int(torch.randint(16, 64, (1,), generator=g))
        start = int(torch.randint(0, vocab, (1,), generator=g))
        seq = (start + torch.arange(L + 1)) % vocab
        data.append((seq[:-1], seq[1:]))
    return data


if __name__ == "__main__":
    train(TinyLM, toy_dataset(), epochs=3, ga=2, log_every=4)
    dist.destroy_process_group()
