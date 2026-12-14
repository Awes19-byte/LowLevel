"""
Rung 1 checker.

Ground truth is NOT hardcoded here. It is read from the actual safetensors
headers on the Hub, which means:
  - there is no answer key to peek at
  - you also learn what a real checkpoint's tensor layout looks like
  - the check fails honestly if your ModelConfig is wrong, not just your math

Only the header is downloaded (a few KB), not the weights.

    pip install huggingface_hub
    python check_rung1.py

Some repos are gated. If Llama 3.2 asks you to authenticate, run
`huggingface-cli login`, or just run the Qwen check, which is open.
"""

import sys
from collections import defaultdict

import cost_model as cm


def ground_truth(repo_id):
    from huggingface_hub import get_safetensors_metadata
    meta = get_safetensors_metadata(repo_id)

    total = 0
    for dt, n in meta.parameter_count.items():
        total += n

    shapes = {}
    for f in meta.files_metadata.values():
        for name, t in f.tensors.items():
            shapes[name] = tuple(t.shape)
    return total, shapes


def bucket(shapes):
    """Group tensors by role so you can compare your per-part accounting."""
    b = defaultdict(int)
    for name, shape in shapes.items():
        n = 1
        for s in shape:
            n *= s
        low = name.lower()
        if "embed" in low or "lm_head" in low:
            b["embedding"] += n
        elif any(k in low for k in ("q_proj", "k_proj", "v_proj", "o_proj",
                                    "qkv", "attn")):
            b["attention"] += n
        elif any(k in low for k in ("gate_proj", "up_proj", "down_proj", "mlp",
                                    "w1", "w2", "w3", "expert")):
            b["mlp"] += n
        elif "norm" in low:
            b["norm"] += n
        else:
            b["other"] += n
    return dict(b)


def report(label, mine, truth, tol=0.005):
    err = abs(mine - truth) / truth if truth else float("inf")
    ok = err <= tol
    mark = "PASS" if ok else "FAIL"
    print(f"  [{mark}] {label:<28} yours={mine:>15,.0f}  actual={truth:>15,.0f}"
          f"  err={err*100:6.2f}%")
    return ok


def check(cfg, repo_id):
    print(f"\n{cfg.name}")
    try:
        truth_total, shapes = ground_truth(repo_id)
    except Exception as e:
        print(f"  skipped ({type(e).__name__}: {e})")
        return True

    parts = bucket(shapes)
    ok = True

    ok &= report("total_params", cm.total_params(cfg), truth_total)
    ok &= report("attention params (all layers)",
                 cm.attn_params_per_layer(cfg) * cfg.n_layers,
                 parts.get("attention", 0))
    ok &= report("mlp params (all layers)",
                 cm.mlp_params_per_layer(cfg) * cfg.n_layers * cfg.n_experts,
                 parts.get("mlp", 0))

    print(f"  checkpoint buckets: "
          + ", ".join(f"{k}={v:,}" for k, v in sorted(parts.items())))
    return ok


def self_consistency(cfg):
    """Checks that need no external truth — they catch sign and scaling errors."""
    print(f"\n{cfg.name} — self-consistency")
    fails = []

    # decode over kv_len tokens should cost about what one prefill step costs
    # per token, once the quadratic term is accounted for
    p = cm.prefill_flops(cfg, 1, 2048)
    d = sum(cm.decode_flops(cfg, 1, t) for t in range(2048))
    if not 0.9 < d / p < 1.1:
        fails.append(f"sum of 2048 decode steps ({d:.3e}) should approximately "
                     f"equal prefill of 2048 ({p:.3e}); ratio {d/p:.3f}")

    # prefill should be superlinear in seq
    r = cm.prefill_flops(cfg, 1, 4096) / cm.prefill_flops(cfg, 1, 2048)
    if not 2.0 < r < 2.6:
        fails.append(f"doubling seq scaled prefill by {r:.3f}; expected "
                     f"slightly above 2 for this config")

    # batching must raise arithmetic intensity, but sublinearly at long context
    a1 = cm.decode_arithmetic_intensity(cfg, 1, 2048)
    a32 = cm.decode_arithmetic_intensity(cfg, 32, 2048)
    a128 = cm.decode_arithmetic_intensity(cfg, 128, 2048)
    if not a1 < a32 < a128:
        fails.append("arithmetic intensity must increase with batch")
    if (a128 / a32) >= (a32 / a1):
        fails.append("returns to batching must DIMINISH; if they don't, your "
                     "KV term is probably being amortized by batch when it "
                     "shouldn't be")

    # a dense model's active params should be close to its total
    if cfg.n_experts == 1:
        ratio = cm.active_params_per_token(cfg) / cm.total_params(cfg)
        if not 0.75 < ratio < 1.0:
            fails.append(f"dense active/total = {ratio:.3f}, expected near 1")

    for f in fails:
        print(f"  [FAIL] {f}")
    if not fails:
        print("  [PASS] all self-consistency checks")
    return not fails


if __name__ == "__main__":
    ok = True
    ok &= check(cm.QWEN2_5_1_5B, "Qwen/Qwen2.5-1.5B")
    ok &= check(cm.LLAMA_3_2_1B, "meta-llama/Llama-3.2-1B")
    ok &= check(cm.MIXTRAL_8X7B, "mistralai/Mixtral-8x7B-v0.1")
    ok &= self_consistency(cm.LLAMA_3_2_1B)
    ok &= self_consistency(cm.MIXTRAL_8X7B)
    print("\n" + ("RUNG 1 CLEARED (accounting half)" if ok else "not yet"))
    sys.exit(0 if ok else 1)
