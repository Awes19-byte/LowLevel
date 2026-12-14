"""
Rung 7b — measure the acceptance rate you actually get.

Your analytical model assumes acceptance is i.i.d. with probability alpha. It
is not. This script measures the real thing so you can find out how wrong that
assumption is and in which direction.

    pip install torch transformers accelerate datasets
    python measure_accept.py --draft Qwen/Qwen2.5-0.5B --target Qwen/Qwen2.5-3B

The two models MUST share a tokenizer. Same-family pairs only.

On a 16 GB card: 0.5B draft with a 3B target fits comfortably in bf16. On 12 GB
or less, use 0.5B with 1.5B and accept that the cost ratio is unrealistically
bad — the shape of the acceptance distribution is what you are after here, not
the headline speedup.
"""

import argparse
import collections
import json
import time

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


PROMPTS = [
    "Write a Python function that merges two sorted lists.",
    "Explain why the sky appears blue, in three sentences.",
    "Summarise the causes of the 1973 oil crisis.",
    "def quicksort(arr):",
    "The capital of Australia is",
    "Translate to French: The weather has been unusually warm this year.",
    "List the first ten prime numbers.",
    "Once upon a time in a village at the edge of a forest,",
    "SELECT customer_id, SUM(amount) FROM orders",
    "The derivative of x^3 * sin(x) with respect to x is",
]


@torch.no_grad()
def draft_propose(draft, ids, cache, gamma, temperature):
    """Autoregressively propose gamma tokens. Returns tokens and their probs."""
    toks, probs = [], []
    cur = ids
    for _ in range(gamma):
        out = draft(cur, past_key_values=cache, use_cache=True)
        cache = out.past_key_values
        logits = out.logits[:, -1]
        p = torch.softmax(logits.float() / max(temperature, 1e-5), -1)
        t = torch.multinomial(p, 1) if temperature > 0 else p.argmax(-1,
                                                                     keepdim=True)
        toks.append(t)
        probs.append(p.gather(-1, t))
        cur = t
    return torch.cat(toks, -1), torch.cat(probs, -1), cache


@torch.no_grad()
def run_pair(draft, target, tok, prompt, gamma, n_iters, temperature, dev):
    ids = tok(prompt, return_tensors="pt").input_ids.to(dev)

    d_out = draft(ids, use_cache=True)
    t_out = target(ids, use_cache=True)
    d_cache, t_cache = d_out.past_key_values, t_out.past_key_values
    cur = t_out.logits[:, -1:].argmax(-1)

    accepted_counts = []
    per_position = collections.Counter()
    per_position_n = collections.Counter()

    for _ in range(n_iters):
        prop, dprob, d_cache = draft_propose(draft, cur, d_cache, gamma,
                                             temperature)
        seq = torch.cat([cur, prop], -1)
        t_out = target(seq, past_key_values=t_cache, use_cache=True)
        t_logits = t_out.logits[0]
        tp = torch.softmax(t_logits.float() / max(temperature, 1e-5), -1)

        n_acc = 0
        for j in range(gamma):
            q = tp[j, prop[0, j]].item()
            p = dprob[0, j].item()
            r = torch.rand(1).item() if temperature > 0 else 0.0
            ok = (q >= p) or (r < q / max(p, 1e-9))
            per_position_n[j] += 1
            if ok:
                per_position[j] += 1
                n_acc += 1
            else:
                break

        accepted_counts.append(n_acc)
        # rewind both caches to the accepted prefix, then emit the target token
        keep = seq.shape[1] - (gamma - n_acc)
        t_cache.crop(t_cache.get_seq_length() - (gamma - n_acc))
        d_cache.crop(d_cache.get_seq_length() - (gamma - n_acc))
        nxt = tp[n_acc].argmax().view(1, 1)
        cur = nxt

    return accepted_counts, per_position, per_position_n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--draft", default="Qwen/Qwen2.5-0.5B")
    ap.add_argument("--target", default="Qwen/Qwen2.5-3B")
    ap.add_argument("--gamma", type=int, default=5)
    ap.add_argument("--iters", type=int, default=30)
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--out", default="accept.json")
    args = ap.parse_args()

    dev = "cuda"
    tk = AutoTokenizer.from_pretrained(args.target)
    tk2 = AutoTokenizer.from_pretrained(args.draft)
    if tk.vocab_size != tk2.vocab_size:
        raise SystemExit("draft and target must share a tokenizer")

    draft = AutoModelForCausalLM.from_pretrained(
        args.draft, torch_dtype=torch.bfloat16, device_map=dev).eval()
    target = AutoModelForCausalLM.from_pretrained(
        args.target, torch_dtype=torch.bfloat16, device_map=dev).eval()

    dp = sum(p.numel() for p in draft.parameters())
    tp_ = sum(p.numel() for p in target.parameters())
    print(f"draft {dp/1e9:.3f}B   target {tp_/1e9:.3f}B   "
          f"param ratio {dp/tp_:.4f}")

    all_counts, pos_ok, pos_n = [], collections.Counter(), collections.Counter()
    for prompt in PROMPTS:
        c, po, pn = run_pair(draft, target, tk, prompt, args.gamma,
                             args.iters, args.temperature, dev)
        all_counts += c
        pos_ok += po
        pos_n += pn

    n = len(all_counts)
    hist = collections.Counter(all_counts)
    mean_acc = sum(all_counts) / n

    print(f"\niterations              : {n}")
    print(f"mean accepted / iter    : {mean_acc:.3f}")
    print(f"mean tokens / iter      : {mean_acc + 1:.3f}")

    print("\naccepted-count histogram (empirical)")
    for k in range(args.gamma + 1):
        f = hist[k] / n
        print(f"  {k}: {f:.4f}  {'#' * int(f * 50)}")

    print("\nacceptance by draft position")
    for j in range(args.gamma):
        if pos_n[j]:
            print(f"  position {j}: {pos_ok[j]/pos_n[j]:.4f} "
                  f"(n={pos_n[j]})")

    print("\nPosition 0's rate is the alpha your i.i.d. model should use. "
          "Compare the later positions to it: if they differ systematically, "
          "acceptance is not i.i.d. and your closed form is biased. Work out "
          "the sign of the bias before you compute it.")

    json.dump({"counts": all_counts, "gamma": args.gamma,
               "mean_accepted": mean_acc,
               "by_position": {str(j): [pos_ok[j], pos_n[j]]
                               for j in range(args.gamma)},
               "draft_params": dp, "target_params": tp_},
              open(args.out, "w"))
    print(f"\nwrote {args.out}")


if __name__ == "__main__":
    main()
