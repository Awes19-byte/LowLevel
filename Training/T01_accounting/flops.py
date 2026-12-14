"""Training-FLOP accounting for decoder-only transformers (dense or MoE), with Kolibri-1 as the worked example.

Conventions (say them out loud whenever you quote a number):
  * 2 FLOPs per multiply-accumulate. Training = forward + backward = 3 GEMM passes (fwd, dgrad, wgrad),
    so every weight costs 6 FLOPs per token.  N = weights that take part in a matmul for one token
    (attention projections + ACTIVE experts + router + LM head); the embedding lookup is a gather (0 FLOPs).
  * Attention core (QK^T and PV) per token per layer: forward 4*n_q*d_h*s_eff, training 12*n_q*d_h*s_eff,
    where s_eff = mean number of keys one query attends to.
      causal=True  (course default, Megatron-style): global layers (s+1)/2, sliding-window layers the exact
                   mean of min(i+1, window) over positions i.  Assumes the kernel skips fully-masked tiles.
      causal=False (PaLM App. B / TorchTitan): global layers s, sliding-window layers min(s, window).
  * MFU denominator: dense (no 2:4 sparsity) BF16 peak unless stated (B200: 2.25e15 FLOP/s).

Run `python flops.py` for the Kolibri-1 report.  Sources: Kolibri-1 model card / config.json / tech report
(Oct 2026), PaLM (arXiv 2204.02311), Llama 3 (arXiv 2407.21783), DeepSeek ISCA'25 (arXiv 2505.09343).
"""
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Config:
    name: str
    n_layers: int
    d_model: int
    n_q: int
    n_kv: int
    d_head: int
    vocab: int
    d_ff: int = 0              # dense SwiGLU hidden size (0 for MoE)
    n_experts: int = 0         # routed experts per MoE layer
    top_k: int = 0
    d_expert: int = 0          # expert SwiGLU hidden size
    n_shared: int = 0          # shared experts (always active), same width as a routed expert
    tied: bool = False         # LM head shares the embedding matrix
    window: int = 0            # keys per sliding-window query INCLUDING the current token (HF `sliding_window`)
    swa_per_global: int = 0    # 4 -> pattern [SWA, SWA, SWA, SWA, GLOBAL] repeated
    norms_per_layer: int = 2   # RMSNorm weight vectors of size d_model per layer
    qk_norm: bool = False      # per-head RMSNorm on q and k (two vectors of size d_head)
    router_bias: bool = False  # one bias per expert per layer (selection only)


# Kolibri-1: config.json + TR Table 2. Sandwich norms = 4 RMSNorms per layer; sliding_window = 513
# (512 preceding tokens + the current one); every 5th layer is global (NoPE).
KOLIBRI = Config("Kolibri-1", n_layers=50, d_model=2560, n_q=48, n_kv=4, d_head=128, vocab=128_000,
                 n_experts=384, top_k=6, d_expert=512, n_shared=1, window=513, swa_per_global=4,
                 norms_per_layer=4, qk_norm=True, router_bias=True)
LLAMA3_8B = Config("Llama-3-8B", 32, 4096, 32, 8, 128, 128_256, d_ff=14_336)
LLAMA3_70B = Config("Llama-3-70B", 80, 8192, 64, 8, 128, 128_256, d_ff=28_672)
LLAMA31_405B = Config("Llama-3.1-405B", 126, 16_384, 128, 8, 128, 128_256, d_ff=53_248)

B200_BF16_DENSE = 2.25e15      # FLOP/s, HGX B200 datasheet (36 PF sparse per 8 GPUs -> 2.25 PF dense per GPU)
B200_FP8_DENSE = 4.5e15
H100_BF16_DENSE = 989.5e12     # NVIDIA lists 1,979 TFLOPS "with sparsity"
TPU_V4_BF16 = 275e12


def param_counts(c: Config) -> dict:
    """Parameter counts. `matmul_active` is the N of 6ND (the LM head always runs, tied or not)."""
    attn = c.d_model * c.n_q * c.d_head + 2 * c.d_model * c.n_kv * c.d_head + c.n_q * c.d_head * c.d_model
    if c.n_experts:
        expert = 3 * c.d_model * c.d_expert                       # gate, up, down
        mlp_total = (c.n_experts + c.n_shared) * expert
        mlp_active = (c.top_k + c.n_shared) * expert
        router = c.d_model * c.n_experts
    else:
        mlp_total = mlp_active = 3 * c.d_model * c.d_ff
        router = 0
    small = c.norms_per_layer * c.d_model + (2 * c.d_head if c.qk_norm else 0) + (c.n_experts if c.router_bias else 0)
    L, emb = c.n_layers, c.vocab * c.d_model
    head_params = 0 if c.tied else emb
    total = L * (attn + mlp_total + router + small) + emb + head_params + c.d_model         # + final norm
    # "active" as the Kolibri card counts it: the per-token layers + the V x d head + final norm + the ONE
    # embedding row a token reads (with tied weights that row already lives inside the head matrix)
    row = 0 if c.tied else c.d_model
    active = L * (attn + mlp_active + router + small) + emb + c.d_model + row
    matmul_active = L * (attn + mlp_active + router) + emb                                 # emb == V*d == head GEMM
    return dict(attn=L * attn, mlp_total=L * mlp_total, mlp_active=L * mlp_active, router=L * router,
                embedding=emb, head=head_params, total=total, active=active, matmul_active=matmul_active)


def s_eff_global(s: int, causal: bool = True) -> float:
    """Mean keys per query in a full-attention layer."""
    return (s + 1) / 2 if causal else float(s)


def s_eff_swa(s: int, window: int, causal: bool = True) -> float:
    """Mean keys per query in a sliding-window layer; query i (0-based) sees min(i + 1, window) keys."""
    w = min(window, s)
    if not causal:
        return float(w)                                          # TorchTitan: attended_tokens = min(seq_len, window)
    return (w * (w + 1) / 2 + (s - w) * w) / s


def layer_split(c: Config) -> tuple[int, int]:
    """(global layers, sliding-window layers)."""
    if not c.window:
        return c.n_layers, 0
    n_glob = c.n_layers // (c.swa_per_global + 1)
    return n_glob, c.n_layers - n_glob


def train_flops_per_token(c: Config, s: int, causal: bool = True) -> dict:
    """Model FLOPs per token for one training step (forward + backward, no recompute)."""
    P = param_counts(c)
    linear = 6 * P["matmul_active"]
    head = 6 * c.d_model * c.vocab
    n_glob, n_swa = layer_split(c)
    per_key = 12 * c.n_q * c.d_head                              # training FLOPs per (query, key) pair per layer
    a_glob = per_key * n_glob * s_eff_global(s, causal)
    a_swa = per_key * n_swa * s_eff_swa(s, c.window, causal) if n_swa else 0.0
    return dict(linear=linear, head=head, backbone=linear - head, attn_global=a_glob, attn_swa=a_swa,
                attn=a_glob + a_swa, total=linear + a_glob + a_swa)


def hardware_extra_per_token(c: Config, s: int, recompute_moe_ffn: bool, fa_bwd_recompute: bool) -> float:
    """Executed-but-not-model FLOPs per token (what HFU adds): a re-run forward of the routed experts
    (Kolibri recomputes its MoE FFN in backward) and FlashAttention's backward recompute of QK^T."""
    extra = 0.0
    if recompute_moe_ffn and c.n_experts:
        extra += 2 * c.n_layers * c.top_k * 3 * c.d_model * c.d_expert
    if fa_bwd_recompute:
        extra += train_flops_per_token(c, s, causal=True)["attn"] / 12 * 2   # one of the two forward GEMMs
    return extra


def mfu(tokens_per_s_per_gpu: float, flops_per_token: float, peak: float = B200_BF16_DENSE) -> float:
    return tokens_per_s_per_gpu * flops_per_token / peak


@dataclass(frozen=True)
class Run:
    seqs_per_step: int
    seq_len: int
    steps: int
    grad_accum: int
    gpus: int
    gpu_hours: float
    wall_hours: float
    step_s_running: float      # running median step time
    flops_reported: float = 0.0

    @property
    def tokens_per_step(self) -> int:
        return self.seqs_per_step * self.seq_len

    @property
    def tokens(self) -> int:
        return self.tokens_per_step * self.steps

    @property
    def micro_batch_seqs(self) -> float:
        return self.seqs_per_step / (self.gpus * self.grad_accum)

    @property
    def tok_s_gpu_wall(self) -> float:
        return self.tokens / (self.gpu_hours * 3600)

    @property
    def step_s_wall(self) -> float:
        return self.wall_hours * 3600 / self.steps

    @property
    def tok_s_gpu_running(self) -> float:
        return self.tokens_per_step / (self.step_s_running * self.gpus)


# Model card: 4,608 x 16,384 tokens per step, 264,750 steps, GA 2, 768 B200, 392k GPU-h, 21 days (511 h),
# FLOPS 6.4e23.  TR Fig. 56 / B.7.2: running step "about 6 s" (per-run medians 16.53-16.59k tok/s/GPU).
KOLIBRI_PRETRAIN = Run(4608, 16_384, 264_750, 2, 768, 392e3, 511, 5.94, flops_reported=6.4e23)


def kolibri_report() -> dict:
    r, c = KOLIBRI_PRETRAIN, KOLIBRI
    P = param_counts(c)
    causal = train_flops_per_token(c, r.seq_len, causal=True)
    titan = train_flops_per_token(c, r.seq_len, causal=False)
    hw = causal["total"] + hardware_extra_per_token(c, r.seq_len, True, True)
    wall, run = r.tok_s_gpu_wall, r.tok_s_gpu_running
    return dict(
        total_params=P["total"], active_params=P["active"], matmul_active=P["matmul_active"],
        tokens_per_step=r.tokens_per_step, tokens=r.tokens, micro_batch_seqs=r.micro_batch_seqs,
        micro_batch_tokens=r.micro_batch_seqs * r.seq_len,
        tok_s_gpu_wall=wall, step_s_wall=r.step_s_wall, tok_s_gpu_running=run, step_s_running=r.step_s_running,
        flops_tok_6n=6 * P["matmul_active"], flops_tok_causal=causal["total"], flops_tok_titan=titan["total"],
        flops_tok_hw=hw, head_share_linear=causal["head"] / causal["linear"],
        head_share_total=causal["head"] / causal["total"], head_vs_backbone=causal["head"] / causal["backbone"],
        attn_share=causal["attn"] / causal["total"], global_share_of_attn=causal["attn_global"] / causal["attn"],
        own_total_flops=causal["total"] * r.tokens,
        mfu_official_wall=r.flops_reported / (r.gpu_hours * 3600 * B200_BF16_DENSE),
        mfu_causal_wall=mfu(wall, causal["total"]), mfu_causal_running=mfu(run, causal["total"]),
        mfu_titan_wall=mfu(wall, titan["total"]), mfu_titan_running=mfu(run, titan["total"]),
        hfu_running=mfu(run, hw),
    )


def reference_checks() -> dict:
    """Public runs, recomputed from their published inputs."""
    return dict(
        llama31_405b_6nd=6 * 405e9 * 15.6e12,                                      # Meta reports 3.8e25
        llama31_405b_effective_mfu=3.8e25 / (30.84e6 * 3600 * H100_BF16_DENSE),     # 30.84M H100-hours
        deepseek_v3_mfu=250e9 * 14.8e12 / (2.664e6 * 3600 * H100_BF16_DENSE),       # 2.664M H800-h, BF16 peak
        palm_mfu_no_attn=238.3e3 * 6 * 540e9 / (6144 * TPU_V4_BF16),               # PaLM App. B: 45.7%
        palm_effective=2.56e24 / (8.40e6 * 3600 * TPU_V4_BF16),                    # all chip-hours: ~30.8%
    )


if __name__ == "__main__":
    k = kolibri_report()
    print(f"Kolibri-1  total {k['total_params']:,}  active {k['active_params']:,}  (N for 6ND: {k['matmul_active']:,})")
    print(f"tokens/step {k['tokens_per_step']:,}  total {k['tokens']:.4e}  micro-batch "
          f"{k['micro_batch_seqs']:.0f} seqs = {k['micro_batch_tokens']:,.0f} tokens per GPU per micro-step")
    print(f"wall-clock   {k['tok_s_gpu_wall']:,.0f} tok/s/GPU  {k['step_s_wall']:.2f} s/step")
    print(f"running      {k['tok_s_gpu_running']:,.0f} tok/s/GPU  {k['step_s_running']:.2f} s/step")
    print(f"FLOPs/token  6N {k['flops_tok_6n']:.3e} | causal {k['flops_tok_causal']:.3e} | "
          f"TorchTitan {k['flops_tok_titan']:.3e} | executed (HFU) {k['flops_tok_hw']:.3e}")
    print(f"LM head: {k['head_vs_backbone']:.1%} of backbone, {k['head_share_linear']:.1%} of linear, "
          f"{k['head_share_total']:.1%} of total | attention {k['attn_share']:.1%} "
          f"(global layers carry {k['global_share_of_attn']:.0%} of it)")
    print(f"own count {k['own_total_flops']:.3e} FLOPs vs reported 6.4e23")
    print(f"MFU vs 2.25 PF: official {k['mfu_official_wall']:.1%} | causal wall {k['mfu_causal_wall']:.1%} / "
          f"running {k['mfu_causal_running']:.1%} | TorchTitan wall {k['mfu_titan_wall']:.1%} / running "
          f"{k['mfu_titan_running']:.1%} | HFU running {k['hfu_running']:.1%}")
    for name, v in reference_checks().items():
        print(f"{name:28s} {v:.4g}")
