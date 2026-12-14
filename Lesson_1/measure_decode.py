"""
The measurement half of rung 1. Deliberately crude — no profiler, no tracing.
You are checking one number: seconds per decode token at a known kv_len.

Rung 3 is where you find out WHY it differs from your prediction. Resist the
urge to start optimizing here. Write the number in PREDICTIONS.md and move on.

    pip install torch transformers accelerate
    python measure_decode.py Qwen/Qwen2.5-1.5B --kv-len 2048 --batch 1
"""

import argparse
import time

import torch
from transformers import AutoModelForCausalLM, AutoConfig


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model")
    ap.add_argument("--kv-len", type=int, default=2048)
    ap.add_argument("--batch", type=int, default=1)
    ap.add_argument("--steps", type=int, default=64)
    ap.add_argument("--warmup", type=int, default=8)
    args = ap.parse_args()

    dev = "cuda"
    model = AutoModelForCausalLM.from_pretrained(
        args.model, torch_dtype=torch.bfloat16, device_map=dev,
        attn_implementation="sdpa",
    ).eval()

    cfg = AutoConfig.from_pretrained(args.model)
    print(f"config: d_model={cfg.hidden_size} layers={cfg.num_hidden_layers} "
          f"heads={cfg.num_attention_heads} kv_heads={cfg.num_key_value_heads} "
          f"d_ff={cfg.intermediate_size} vocab={cfg.vocab_size}")
    print(f"checkpoint params: {sum(p.numel() for p in model.parameters()):,}")

    ids = torch.randint(0, cfg.vocab_size, (args.batch, args.kv_len), device=dev)

    with torch.no_grad():
        out = model(ids, use_cache=True)
        cache = out.past_key_values
        nxt = out.logits[:, -1:].argmax(-1)

        def step(c, t):
            o = model(t, past_key_values=c, use_cache=True)
            return o.past_key_values, o.logits[:, -1:].argmax(-1)

        for _ in range(args.warmup):
            cache, nxt = step(cache, nxt)

        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(args.steps):
            cache, nxt = step(cache, nxt)
        torch.cuda.synchronize()
        dt = (time.perf_counter() - t0) / args.steps

    print(f"\nkv_len ~{args.kv_len} batch {args.batch}")
    print(f"  {dt*1e3:.3f} ms / decode step")
    print(f"  {args.batch/dt:.1f} tokens/sec aggregate")
    print(f"  peak allocated: {torch.cuda.max_memory_allocated()/1e9:.2f} GB")


if __name__ == "__main__":
    main()
