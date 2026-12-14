"""Regional (per-block) compilation vs whole-model compilation of a small Llama-style transformer.

The pattern TorchTitan used until v0.4: compile each TransformerBlock *before* fully_shard, so FSDP2's hooks run
eagerly between compiled blocks. Here we show the compile-side facts on one GPU:
  * whole-model compile traces all L blocks into one graph (L x the ops, L x the Inductor work);
  * regional compile traces ONE block and reuses the code for the other L-1 (same Python code object; the
    parameters are graph inputs, so no recompile per layer);
  * both give the same numbers as eager.
Run: python t13_regional.py   (prints graph counts and cold compile times with the caches switched off)
"""
import time

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch._dynamo.testing import CompileCounter


class Block(nn.Module):
    def __init__(self, d=256, heads=4, ffn=512):
        super().__init__()
        self.heads = heads
        self.n1, self.n2 = nn.RMSNorm(d), nn.RMSNorm(d)
        self.qkv = nn.Linear(d, 3 * d, bias=False)
        self.o = nn.Linear(d, d, bias=False)
        self.w13 = nn.Linear(d, 2 * ffn, bias=False)       # gate and up projections, fused
        self.w2 = nn.Linear(ffn, d, bias=False)

    def forward(self, x):
        b, t, d = x.shape
        q, k, v = self.qkv(self.n1(x)).view(b, t, 3, self.heads, d // self.heads).permute(2, 0, 3, 1, 4)
        a = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        x = x + self.o(a.transpose(1, 2).reshape(b, t, d))
        g, u = self.w13(self.n2(x)).chunk(2, dim=-1)
        return x + self.w2(F.silu(g) * u)


class TinyLM(nn.Module):
    def __init__(self, layers=8, vocab=512, d=256, **kw):
        super().__init__()
        self.emb = nn.Embedding(vocab, d)
        self.layers = nn.ModuleList(Block(d=d, **kw) for _ in range(layers))
        self.norm, self.head = nn.RMSNorm(d), nn.Linear(d, vocab, bias=False)

    def forward(self, tokens):
        x = self.emb(tokens)                 # requires grad (trainable embedding): every block sees the same guards
        for blk in self.layers:
            x = blk(x)
        return self.head(self.norm(x))


def build(layers=8, device="cpu", seed=0):
    torch.manual_seed(seed)
    return TinyLM(layers=layers).to(device)


def compile_regional(model, **kw):
    """Per-block compile, in place (nn.Module.compile keeps the module object, so state_dict keys and FSDP
    wrapping are unchanged). This is what TorchTitan's classic apply_compile did, with fullgraph=True."""
    for blk in model.layers:
        blk.compile(fullgraph=True, **kw)
    return model


def count_graphs(regional, layers=8, block_input_requires_grad=True):
    """(graphs compiled, total FX ops) with a counting backend: no codegen, so it is fast and deterministic."""
    torch._dynamo.reset()
    cc = CompileCounter()
    m = build(layers)
    if regional:
        compile_regional(m, backend=cc)
        x = torch.randn(2, 64, 256, requires_grad=block_input_requires_grad)
        for blk in m.layers:                 # drive the blocks directly to control requires_grad of block 0
            x = blk(x)
    else:
        torch.compile(m, backend=cc, fullgraph=True)(torch.randint(0, 512, (2, 64)))
    return cc.frame_count, cc.op_count


def cold_compile_seconds(regional, layers=8, device="cuda"):
    """Wall time of the first forward+backward (dominated by compilation) with Inductor caches disabled."""
    import torch._functorch.config as fc
    import torch._inductor.config as ic
    torch._dynamo.reset()
    with ic.patch(fx_graph_cache=False, autotune_local_cache=False), fc.patch(enable_autograd_cache=False):
        m = build(layers, device)
        m = compile_regional(m) if regional else torch.compile(m, fullgraph=True)
        tok = torch.randint(0, 512, (2, 128), device=device)
        t0 = time.perf_counter()
        m(tok).float().pow(2).mean().backward()
        if device == "cuda":
            torch.cuda.synchronize()
        return time.perf_counter() - t0


if __name__ == "__main__":
    print("graphs, ops (whole model) :", count_graphs(False))
    print("graphs, ops (regional)    :", count_graphs(True))
    print("graphs, ops (regional, block-0 input without grad):", count_graphs(True, block_input_requires_grad=False))
    if torch.cuda.is_available():
        cold_compile_seconds(True, layers=1)                       # warm up imports / Triton once
        for L in (4, 8, 16):
            full, reg = cold_compile_seconds(False, L), cold_compile_seconds(True, L)
            print(f"L={L:2d}: cold compile whole-model {full:5.1f} s   regional {reg:5.1f} s   ratio {full / reg:4.1f}x")
