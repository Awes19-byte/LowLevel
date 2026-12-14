"""
Rung 1 — the accounting spine.

Fill in every TODO. Do not import torch, jax, or transformers in this file.
This module must be pure arithmetic: config in, numbers out. If you need a
GPU to answer a question here, the question belongs in rung 2 or 3.

Rules of the rung:
  - Derive each formula yourself before writing it. No copying from a blog.
  - Every function returns exact integers where the quantity is discrete
    (params, bytes) and floats only for ratios and times.
  - Keep prefill and decode strictly separate. They are different regimes
    and collapsing them is the single most common modeling error.

===========================================================================
PLAIN-ENGLISH GUIDE  (read this once, then the code reads itself)
===========================================================================

WHAT THIS FILE IS
    A calculator. You hand it a model description and a GPU description, and
    it tells you how big the model is, how much arithmetic it does, how many
    bytes it has to drag out of memory, and therefore how fast it can
    possibly run. No GPU needed — this is all pen-and-paper math in Python.

THE ONE IDEA BEHIND EVERYTHING HERE
    A GPU does two things: it computes, and it reads/writes memory. Those
    happen at the same time, so the slower one decides your speed:

        time = max(FLOPs / compute_speed,  bytes / memory_speed)

    That is the "roofline" model. Every function below exists to feed one of
    those two numbers: FLOPs or bytes.

THE TWO PHASES (never mix them up)
    PREFILL  — you give the model a prompt of, say, 2000 tokens and it reads
               all of them at once. Lots of tokens, one pass. Tons of math
               per byte of weights read. Usually COMPUTE bound (the GPU's
               math units are the bottleneck).
    DECODE   — you generate the answer one token at a time. Each step reads
               *every weight in the model* just to produce ONE token. Almost
               no math per byte. Usually MEMORY bound.

    This is why a 7B model can chew through a 10k-token prompt in a blink
    but then dribble out 30 tokens/second. Same model, opposite bottleneck.

VOCABULARY (the config fields, in order)
    d_model     Width of the "residual stream": the size of the vector that
                represents one token as it flows through the network. Stays
                the same from top to bottom. Llama-3.2-1B: 2048 numbers.
    n_layers    How many identical blocks are stacked. Each block = attention
                + MLP. Llama-3.2-1B: 16.
    n_heads     Attention is done in parallel "heads", each looking at the
                sentence differently. This is how many.
    n_kv_heads  How many heads for the Keys and Values specifically. If it
                equals n_heads -> classic MHA. If it's smaller -> GQA: heads
                SHARE keys/values so the cache gets smaller. If 1 -> MQA.
                This single number is the biggest lever on decode speed.
    d_head      Width of ONE head. n_heads * d_head is the total attention
                width (often but NOT always equal to d_model).
    d_ff        Inner width of the MLP. Usually 3-4x d_model. This is where
                most of the parameters live.
    vocab       How many distinct tokens exist. The embedding table has one
                row of length d_model per token, so it is vocab * d_model
                numbers — surprisingly huge on small models.
    gated_mlp   Modern models (SwiGLU) use THREE matrices in the MLP instead
                of two. Set True for anything recent.
    tie_embeddings  Reuse the input embedding table as the output layer
                (saves vocab*d_model params). Small models do this.
    n_experts / top_k / n_dense_layers
                Mixture-of-Experts. Instead of one MLP per layer there are
                n_experts of them, and each token is routed to only top_k of
                them. So the model STORES a lot and USES a little.
                n_experts=1, top_k=1 means "normal dense model".

HOW TO READ THE REST OF THE FILE
    1. Structural helpers  — small utilities the rest builds on.
    2. Parameters          — how many numbers the model has.
    3. FLOPs               — how much arithmetic it does.
    4. Memory              — how many bytes must move.
    5. The payoff          — combine the above into speed predictions.

    Run `python cost_model.py` for a worked example with real numbers.
"""

from dataclasses import dataclass, field
from typing import Optional


# How many bytes ONE number takes, depending on the format you store it in.
# fp32 = the old default (4 bytes). bf16 = today's default for serving
# (2 bytes, half the memory traffic, so ~2x faster when memory bound).
# fp8/int8/int4 = quantization: fewer bytes, less precision, more speed.
DTYPE_BYTES = {"fp32": 4, "bf16": 2, "fp16": 2, "fp8": 1, "int8": 1, "int4": 0.5}


@dataclass
class ModelConfig:
    """A model description. See the VOCABULARY section at the top of the file
    for what each field means in plain English."""
    d_model: int             # width of the token vector everywhere
    n_layers: int            # how many attention+MLP blocks are stacked
    n_heads: int             # number of attention heads (query heads)
    n_kv_heads: int          # == n_heads for MHA, 1 for MQA, else GQA
    d_head: int              # width of one head
    d_ff: int                # intermediate size of ONE expert / the dense MLP
    vocab: int               # number of distinct tokens
    gated_mlp: bool = True   # SwiGLU-style: 3 matrices, not 2
    tie_embeddings: bool = False   # reuse embedding table as the output layer
    # MoE. n_experts=1, top_k=1 means dense.
    n_experts: int = 1       # how many MLPs are STORED per layer
    top_k: int = 1           # how many of them each token actually USES
    n_dense_layers: int = 0  # layers that stay dense in an otherwise-MoE stack

    name: str = "unnamed"


@dataclass
class HardwareConfig:
    """Fill these from rung 2 measurements. Spec-sheet values will make every
    latency prediction in this file optimistic by 15-30%.

    In plain terms, a GPU is described here by three numbers:
      peak_flops  how much math per second it really does  (not the brochure)
      peak_bw     how many bytes per second it really moves (not the brochure)
      hbm_bytes   how much memory it has
    """
    peak_flops: float        # achieved, not spec, at your serving dtype
    peak_bw: float           # achieved bytes/sec, from your own copy kernel
    hbm_bytes: int
    name: str = "unnamed"

    @property
    def ridge_point(self) -> float:
        """FLOP/byte above which you are compute bound.

        EASY VERSION: "how much math must I do per byte I read, to keep the
        math units busy while the memory system feeds them?"

        Time is max(F/peak_flops, B/peak_bw). Compute is the slower half when
            F/peak_flops > B/peak_bw   <=>   F/B > peak_flops/peak_bw
        so that ratio is the break-even point. On modern GPUs it is a big
        number (roughly 100-600 FLOP/byte). Decode almost never reaches it,
        which is the punchline of this whole rung.
        """
        return self.peak_flops / self.peak_bw


# ---------------------------------------------------------------------------
# Structural helpers
#
# A stack is n_dense_layers dense MLP layers followed by MoE layers. A model
# with n_experts == 1 is dense everywhere, whatever n_dense_layers says.
# ---------------------------------------------------------------------------

def _n_moe_layers(cfg: ModelConfig) -> int:
    """How many layers use the many-experts machinery.

    Some MoE models keep their first few layers "normal" (dense) because
    routing early in the network works badly. n_dense_layers is that count.
    A model with a single expert isn't MoE at all, so the answer is 0.
    """
    if cfg.n_experts <= 1:
        return 0
    return max(0, cfg.n_layers - cfg.n_dense_layers)


def _n_dense_mlp_layers(cfg: ModelConfig) -> int:
    """The rest of the layers: those with one ordinary MLP."""
    return cfg.n_layers - _n_moe_layers(cfg)


def _router_params_per_moe_layer(cfg: ModelConfig) -> int:
    """The router is the little network that decides which experts a token
    goes to. It is one [d_model, n_experts] matrix — it turns a token vector
    into one score per expert, and the top_k highest scores win.

    Tiny (a few thousand numbers) but it is read on every single step.
    """
    return cfg.d_model * cfg.n_experts


def _norm_params(cfg: ModelConfig) -> int:
    """Normalization layers rescale the token vector so numbers don't blow up.
    RMSNorm keeps one learned multiplier per channel, so d_model numbers each.

    There are two per block (one before attention, one before the MLP) plus
    one at the very end: (2 * n_layers + 1) * d_model. Utterly negligible for
    speed, but you must count them or your total won't match the checkpoint.
    """
    return (2 * cfg.n_layers + 1) * cfg.d_model


def _matmul_params_per_token(cfg: ModelConfig) -> int:
    """Weights a single token multiplies against: attention projections, the
    MLP it actually routes to, the router, and the lm_head.

    WHY THIS EXISTS: the FLOP formulas below are all "2 * tokens * (weights
    that token touches)". So we count those weights once, here, and reuse it.

    Not included, on purpose:
      - the embedding table: looking up a row is a copy, not multiplication,
        so it costs 0 FLOPs
      - the norms: a handful of multiplies per channel, invisible next to
        matrix multiplies
    Included even when tied: the lm_head, because turning the final vector
    into a score for every token in the vocabulary IS a real matrix multiply.
    """
    p = cfg.n_layers * attn_params_per_layer(cfg)
    p += _n_dense_mlp_layers(cfg) * mlp_params_per_layer(cfg)
    p += _n_moe_layers(cfg) * (cfg.top_k * mlp_params_per_layer(cfg)
                               + _router_params_per_moe_layer(cfg))
    p += cfg.vocab * cfg.d_model          # lm_head, read in full even if tied
    return p


def _expected_distinct_experts(cfg: ModelConfig, batch: float) -> float:
    """E[# distinct experts touched in one MoE layer] when `batch` tokens route
    independently and uniformly.

    THE QUESTION: you process `batch` tokens at once. Each picks its own top_k
    experts. How many DIFFERENT experts does the GPU end up having to load?

    THE ANSWER, step by step:
      - one token picks k experts out of n, so a given expert is skipped by
        that token with probability (n - k)/n = 1 - k/n
      - the tokens choose independently, so all `batch` of them skip it with
        probability (1 - k/n)**batch
      - so the chance an expert IS used is 1 - (1 - k/n)**batch, and with n
        experts the expected count is

            E[distinct] = n * (1 - (1 - k/n)**batch)

    Sanity check with Mixtral (n=8, k=2): batch 1 -> 2.0 experts. batch 8 ->
    ~6.0. batch 32 -> 7.999. It starts at k and saturates at n.

    WHY YOU SHOULD CARE: at batch 1 you load 2 experts to make 1 token — as
    expensive per token as a dense model of that size. At batch 32 you load
    all 8 but share them across 32 tokens. MoE is a throughput architecture
    and a poor latency architecture, and this one line is the reason.
    """
    if cfg.n_experts <= 1:
        return 1.0
    return cfg.n_experts * (1.0 - (1.0 - cfg.top_k / cfg.n_experts) ** batch)


# ---------------------------------------------------------------------------
# Parameters
#
# "Parameters" = the learned numbers. Counting them tells you how much GPU
# memory the model occupies and, as you will see, how many bytes decode has
# to move per step.
# ---------------------------------------------------------------------------

def attn_params_per_layer(cfg: ModelConfig) -> int:
    """Q, K, V, O projections. Watch the GQA asymmetry: K and V are narrower.

    EASY VERSION. Attention has four matrices per layer:
        W_q  turns the token vector into Queries  ("what am I looking for?")
        W_k  turns it into Keys                   ("what do I offer?")
        W_v  turns it into Values                 ("what do I pass on?")
        W_o  turns the attention result back into a d_model vector
    Q and O are full width (n_heads * d_head). With GQA, several query heads
    share one key/value head, so K and V are only n_kv_heads * d_head wide.
    Llama-3.2-1B: 32 query heads but 8 kv heads, so K and V are 4x thinner.
    """
    q_dim = cfg.n_heads * cfg.d_head        # full width
    kv_dim = cfg.n_kv_heads * cfg.d_head    # narrowed by the GQA ratio
    # W_q: [d_model, q_dim], W_k/W_v: [d_model, kv_dim], W_o: [q_dim, d_model].
    # Two matrices are d_model x q_dim (Q and O) and two are d_model x kv_dim
    # (K and V), which is where the 2 and 2 below come from.
    #
    # Biases (Qwen2 has them on q/k/v) are ignored: 2048 params against 5.5M
    # per layer, i.e. 0.04%, far below the checker's tolerance.
    return cfg.d_model * (2 * q_dim + 2 * kv_dim)


def mlp_params_per_layer(cfg: ModelConfig) -> int:
    """Params in ONE expert (or the dense MLP). Gating adds a third matrix.

    EASY VERSION. The MLP widens the token vector to d_ff, does something
    nonlinear, and squeezes it back to d_model:
        plain MLP : up [d_model, d_ff] then down [d_ff, d_model]   -> 2 mats
        SwiGLU    : ALSO a gate [d_model, d_ff] whose output multiplies the
                    up output element-wise, acting like a learned volume
                    knob                                           -> 3 mats
    Since d_ff is 3-4x d_model, this is the fattest part of a layer: roughly
    5x the attention parameters in a typical modern model.
    """
    n_mats = 3 if cfg.gated_mlp else 2
    return n_mats * cfg.d_model * cfg.d_ff


def total_params(cfg: ModelConfig) -> int:
    """Every trainable weight, including embeddings, lm_head, norms, router.

    If your answer is off by ~20% on a small model, you probably mishandled
    the embedding table or tied weights.

    EASY VERSION — add up five buckets:
        embed   the lookup table, one row per token in the vocabulary
        head    the output layer that scores every token; costs the same as
                the embedding table UNLESS it is tied (reused), then it's free
        attn    four matrices per layer, times n_layers
        mlp     dense layers get one MLP each; MoE layers store ALL n_experts
        router  one tiny matrix per MoE layer
        norms   two per block plus a final one

    The trap: on a 1B model the embedding table can be ~20% of everything,
    because vocab (128k) times d_model (2048) is a quarter of a billion.
    """
    embed = cfg.vocab * cfg.d_model
    head = 0 if cfg.tie_embeddings else cfg.vocab * cfg.d_model
    attn = cfg.n_layers * attn_params_per_layer(cfg)
    mlp = mlp_params_per_layer(cfg) * (
        _n_dense_mlp_layers(cfg) + _n_moe_layers(cfg) * cfg.n_experts
    )
    router = _n_moe_layers(cfg) * _router_params_per_moe_layer(cfg)
    return embed + head + attn + mlp + router + _norm_params(cfg)


def active_params_per_token(cfg: ModelConfig) -> int:
    """Params that participate in the forward pass for a single token.

    For a dense model this equals total_params minus the unused embedding rows.
    For MoE it does not. The gap between this and total_params is the entire
    reason MoE exists, and the entire reason MoE is hard to serve.

    EASY VERSION: same buckets as total_params, with two changes.
      1. The embedding lookup grabs ONE row (d_model numbers), not the whole
         table — the other 128k rows are irrelevant to this token.
      2. An MoE layer only runs top_k experts, not all n_experts.
    Mixtral stores 46.7B parameters but only ~12.7B take part in producing
    any given token. It has the quality budget of a 46B model and (roughly)
    the arithmetic cost of a 13B one — while still needing to hold 46.7B in
    memory. That trade is the whole architecture.
    """
    embed_row = cfg.d_model                 # one row of the table, not the table
    head = 0 if cfg.tie_embeddings else cfg.vocab * cfg.d_model
    attn = cfg.n_layers * attn_params_per_layer(cfg)
    mlp = mlp_params_per_layer(cfg) * (
        _n_dense_mlp_layers(cfg) + _n_moe_layers(cfg) * cfg.top_k
    )
    router = _n_moe_layers(cfg) * _router_params_per_moe_layer(cfg)
    # Caveat worth knowing: with tied embeddings the lm_head matmul does read
    # the whole table, so "active params" understates decode weight traffic by
    # vocab*d_model. decode_bytes_moved() counts the lm_head explicitly.
    return embed_row + head + attn + mlp + router + _norm_params(cfg)


# ---------------------------------------------------------------------------
# FLOPs
#
# FLOP = one floating-point operation. The rule you need, and the only one:
#   multiplying a token vector by a weight matrix with P numbers in it costs
#   2*P FLOPs — one multiply and one add per weight.
# So "FLOPs = 2 * tokens * params touched" for every matrix multiply below.
# ---------------------------------------------------------------------------

def prefill_flops(cfg: ModelConfig, batch: int, seq: int) -> float:
    """Forward pass over `seq` tokens for `batch` sequences.

    Two distinct terms: one linear in seq (the projections), one quadratic
    (the attention scores). Keep them as separate locals — you will want to
    know the crossover length where the quadratic term starts to matter.

    EASY VERSION. Reading a whole prompt costs two very different things:

      LINEAR part — every token goes through every weight matrix. Double the
      prompt, double this cost. It dominates at normal prompt lengths.

      QUADRATIC part — every token compares itself against every other token.
      Double the prompt, QUADRUPLE this cost. It involves no weights at all,
      just Q, K and V talking to each other. On a small model it is a few
      percent at 2k tokens, but it grows relentlessly and eventually wins.
    """
    tokens = batch * seq

    # Every matmul against a weight of P params costs 2*P FLOPs per token
    # (one multiply + one add per weight element).
    linear = 2.0 * tokens * _matmul_params_per_token(cfg)

    # Scores: QK^T is [seq, d_head] x [d_head, seq] per head -> 2*seq^2*d_head.
    # AV is the same shape budget again. Causal masking halves both (a token
    # only looks at earlier tokens, so half the seq x seq square is skipped):
    #   per head per layer: 2 * (2 * seq^2 * d_head) * 0.5 = 2*seq^2*d_head.
    # Note this term uses n_heads, not n_kv_heads: GQA replicates the KV heads,
    # it does not reduce the score arithmetic.
    quadratic = 2.0 * batch * cfg.n_layers * cfg.n_heads * seq * seq * cfg.d_head

    return linear + quadratic


def decode_flops(cfg: ModelConfig, batch: int, kv_len: int) -> float:
    """One decode step: `batch` new tokens, each attending over `kv_len`.

    EASY VERSION. Same two parts as prefill, but now there is exactly ONE new
    token per sequence:
      linear    — that one token still goes through every weight matrix. This
                  is a full pass over the model to produce a single token.
      quadratic — the new token compares itself against the kv_len tokens
                  already in the cache. Linear in kv_len here, not squared,
                  because there is only one new query.

    Consistency check you can do in your head: generating a sequence of length
    S one token at a time sums this over kv_len = 0..S-1, and the sum of
    0+1+2+...+S equals S^2/2 — exactly the causal half-square that prefill
    charges. Same total work, spread over S steps instead of one.
    """
    linear = 2.0 * batch * _matmul_params_per_token(cfg)

    # One query row against kv_len keys: QK^T is 2*kv_len*d_head, AV another
    # 2*kv_len*d_head. No causal halving — a single query attends to all of it.
    quadratic = 4.0 * batch * cfg.n_layers * cfg.n_heads * kv_len * cfg.d_head

    return linear + quadratic


# ---------------------------------------------------------------------------
# Memory
#
# The other half of the roofline. Every byte the GPU needs must be dragged
# from HBM (its main memory) into the chip. During decode this, not the math,
# is what you are actually paying for.
# ---------------------------------------------------------------------------

def kv_bytes_per_token(cfg: ModelConfig, dtype: str = "bf16") -> int:
    """Per sequence, per token, summed over all layers.

    This number is the one you should be able to recite from memory for any
    model you serve. It sets your maximum concurrency.

    WHAT THE KV CACHE IS. When generating, you do not want to recompute the
    Keys and Values of every earlier token at every step, so you keep them.
    That saved pile is the KV cache. It grows by this many bytes per token,
    per sequence, forever — and unlike the weights, every concurrent user
    gets their own copy.

    THE FORMULA: 2 tensors (K and V) x n_kv_heads x d_head x n_layers x bytes.
    Notice n_kv_heads: this is precisely where GQA earns its keep. Going from
    32 kv heads to 8 makes your cache 4x smaller, which means 4x more users
    on the same GPU.
    """
    return int(2 * cfg.n_kv_heads * cfg.d_head * cfg.n_layers
               * DTYPE_BYTES[dtype])


def weight_bytes(cfg: ModelConfig, dtype: str = "bf16") -> float:
    """How much GPU memory the weights occupy: every parameter, times the
    size of one number. In bf16 that is simply "2 bytes per parameter", which
    is why people say a 7B model needs ~14 GB."""
    return total_params(cfg) * DTYPE_BYTES[dtype]


def _activation_bytes_per_token(cfg: ModelConfig, dtype: str = "bf16") -> float:
    """Per-token intermediate traffic in one decode step. An over-estimate:
    assumes nothing but the score matmul stays resident in SRAM.

    "Activations" are the temporary vectors flowing between operations: the
    token vector itself, q/k/v, the MLP's wide intermediate, the final logits.
    Real kernels fuse many of these and keep them in fast on-chip memory, so
    counting them all as HBM traffic deliberately over-estimates. That is the
    point: if even the pessimistic count is negligible, you have PROVED it can
    be ignored instead of assuming it.
    """
    b = DTYPE_BYTES[dtype]
    mlp_width = (2 if cfg.gated_mlp else 1) * cfg.d_ff  # gate & up projections

    per_token = cfg.d_model                             # embedding row gathered
    per_token += cfg.n_layers * (
        4 * cfg.d_model                                 # residual in/out, both blocks
        + (cfg.n_heads + 2 * cfg.n_kv_heads) * cfg.d_head  # q, k, v written
        + cfg.n_heads * cfg.d_head                      # attention output
    )
    per_token += _n_dense_mlp_layers(cfg) * mlp_width
    per_token += _n_moe_layers(cfg) * cfg.top_k * mlp_width
    per_token += cfg.vocab                              # logits row written out
    return per_token * b


def decode_bytes_moved(cfg: ModelConfig, batch: int, kv_len: int,
                       dtype: str = "bf16") -> float:
    """Bytes that must cross HBM for ONE decode step at batch `batch`.

    Three terms, and their scaling with batch is the crux of the whole rung:
      - weights: read once per step regardless of batch  -> amortized by batch
      - KV: every sequence reads its own                 -> NOT amortized
      - activations: usually negligible, include anyway so you can prove it

    For MoE, the weight term is not simply "all expert weights" nor "top_k
    expert weights". Think about how many DISTINCT experts get touched when
    `batch` tokens route independently. Write that expectation down.

    EASY VERSION — why batching helps, and why it stops helping:
      The weights are read ONCE per step no matter how many sequences you are
      serving. So with 32 users in flight, each user pays 1/32 of that cost.
      That is the entire reason batching makes serving cheap.
      The KV cache is NOT shared: each user reads their own history, so that
      cost grows in lockstep with the batch and never gets cheaper per user.
      Result: batching gives you a big win at first, then the KV term takes
      over and further batching stops buying you efficiency. At long context
      you can be in the KV-dominated regime from batch 1.
    """
    b = DTYPE_BYTES[dtype]

    # --- weights: batch-independent, except for the MoE expert set ----------
    w = cfg.n_layers * attn_params_per_layer(cfg)
    w += _n_dense_mlp_layers(cfg) * mlp_params_per_layer(cfg)
    w += _n_moe_layers(cfg) * _router_params_per_moe_layer(cfg)
    w += _norm_params(cfg)
    w += cfg.vocab * cfg.d_model                     # lm_head, tied or not
    weight_term = w * b
    # E[distinct experts] -> top_k*batch at small batch (weights NOT amortized,
    # MoE behaves like a dense model of active size) and -> n_experts at large
    # batch (fully amortized). Everything painful about MoE serving is here.
    weight_term += (_n_moe_layers(cfg) * _expected_distinct_experts(cfg, batch)
                    * mlp_params_per_layer(cfg) * b)

    # --- KV cache: one full read per sequence, so it scales WITH batch -------
    kv_term = batch * kv_len * kv_bytes_per_token(cfg, dtype)
    # (+ the one token appended per sequence per step; a rounding error here)
    kv_term += batch * kv_bytes_per_token(cfg, dtype)

    # --- activations: also per-token, and provably small --------------------
    act_term = batch * _activation_bytes_per_token(cfg, dtype)

    return weight_term + kv_term + act_term


# ---------------------------------------------------------------------------
# The payoff
#
# Everything above was bookkeeping. These four functions answer the questions
# you actually have: how fast, how many users, and what is the bottleneck.
# ---------------------------------------------------------------------------

def decode_arithmetic_intensity(cfg: ModelConfig, batch: int, kv_len: int,
                                dtype: str = "bf16") -> float:
    """FLOPs done per byte moved, for one decode step.

    Compare it with hw.ridge_point:
        below the ridge -> memory bound (you are waiting on HBM; more FLOPS
                           of GPU would change nothing)
        above the ridge -> compute bound (the math units are the limit)
    Decode at batch 1 typically scores ~1-2 FLOP/byte against a ridge of a few
    hundred. You are using something like 1% of the GPU's arithmetic. Nothing
    is broken — that is simply what generating one token at a time costs.
    """
    return (decode_flops(cfg, batch, kv_len)
            / decode_bytes_moved(cfg, batch, kv_len, dtype))


def predict_decode_latency(cfg: ModelConfig, hw: HardwareConfig, batch: int,
                           kv_len: int, dtype: str = "bf16") -> float:
    """Seconds per decode step. A roofline bound, so this is a LOWER bound:
    it assumes zero launch overhead and perfect overlap. Rung 3 will show you
    how far from it you actually are.

    EASY VERSION: work out how long the math would take, work out how long the
    memory traffic would take, and return the bigger one — they overlap, so
    the slower one is what you feel. Reality will be slower still (kernel
    launches, gaps, imperfect overlap); measure_decode.py tells you by how
    much, and rung 3 tells you why.
    """
    t_compute = decode_flops(cfg, batch, kv_len) / hw.peak_flops
    t_memory = decode_bytes_moved(cfg, batch, kv_len, dtype) / hw.peak_bw
    return max(t_compute, t_memory)


def compute_bound_batch(cfg: ModelConfig, hw: HardwareConfig, kv_len: int,
                        dtype: str = "bf16") -> Optional[float]:
    """Smallest batch at which decode arithmetic intensity exceeds the ridge
    point. May be None: at long context the KV term can grow fast enough that
    you never get there. Convince yourself of when that happens.

    EASY VERSION: "how many users do I need in flight before the GPU's math
    units become the bottleneck instead of its memory?" Below that batch,
    adding users is nearly free — you were waiting on memory anyway.

    WHY THE ANSWER CAN BE None: batching amortizes the weights, but never the
    KV cache. So intensity climbs toward a ceiling of (FLOPs per token) /
    (KV bytes per token). If that ceiling already sits below the ridge point
    — which happens once the context is long enough — no batch size on earth
    makes you compute bound. Then the fixes are: shorter context, a smaller
    cache (more GQA, quantized KV), or an architecture doing more math per
    token.
    """
    ridge = hw.ridge_point

    # AI(b) = b*f / (W(b) + b*c), with f the per-token FLOPs and c the per-token
    # bytes (KV + activations). W is constant for a dense model and saturates at
    # the full expert set for MoE, so W(b)/b decreases monotonically: AI is
    # monotone increasing and bounded above by f/c. That ceiling is the test.
    f = decode_flops(cfg, 1, kv_len)
    c = (kv_len + 1) * kv_bytes_per_token(cfg, dtype) \
        + _activation_bytes_per_token(cfg, dtype)
    if f / c <= ridge:
        # The per-token KV read alone is heavier than the per-token FLOPs can
        # pay for. No batch size rescues you; only a shorter context, a smaller
        # KV (more GQA, quantized cache), or more FLOPs per token does.
        return None

    if decode_arithmetic_intensity(cfg, 1, kv_len, dtype) >= ridge:
        return 1.0

    # Intensity only ever increases with batch, so: double until we overshoot,
    # then binary-search the crossing point.
    lo, hi = 1.0, 2.0
    while decode_arithmetic_intensity(cfg, hi, kv_len, dtype) < ridge:
        lo, hi = hi, hi * 2.0
    for _ in range(64):                      # bisect to ~machine precision
        mid = 0.5 * (lo + hi)
        if decode_arithmetic_intensity(cfg, mid, kv_len, dtype) < ridge:
            lo = mid
        else:
            hi = mid
    return hi


def max_concurrent_seqs(cfg: ModelConfig, hw: HardwareConfig, seq: int,
                        dtype: str = "bf16") -> int:
    """How many sequences of length `seq` fit alongside the weights.
    Ignore fragmentation here; rung 6 will make you pay for it.

    EASY VERSION: the weights move in first and never leave. Whatever memory
    is left over gets divided among user KV caches, and each user of length
    `seq` needs seq * kv_bytes_per_token of it. That division is your real
    concurrency limit — and therefore your throughput ceiling.
    """
    free = hw.hbm_bytes - weight_bytes(cfg, dtype)
    if free <= 0:
        return 0                      # the weights alone don't fit on this GPU
    per_seq = seq * kv_bytes_per_token(cfg, dtype)
    return int(free // per_seq)


# ---------------------------------------------------------------------------
# Reference configs. Do not edit these.
# ---------------------------------------------------------------------------

LLAMA_3_2_1B = ModelConfig(
    d_model=2048, n_layers=16, n_heads=32, n_kv_heads=8, d_head=64,
    d_ff=8192, vocab=128256, gated_mlp=True, tie_embeddings=True,
    name="meta-llama/Llama-3.2-1B",
)

QWEN2_5_1_5B = ModelConfig(
    d_model=1536, n_layers=28, n_heads=12, n_kv_heads=2, d_head=128,
    d_ff=8960, vocab=151936, gated_mlp=True, tie_embeddings=True,
    name="Qwen/Qwen2.5-1.5B",
)

MIXTRAL_8X7B = ModelConfig(
    d_model=4096, n_layers=32, n_heads=32, n_kv_heads=8, d_head=128,
    d_ff=14336, vocab=32000, gated_mlp=True, tie_embeddings=False,
    n_experts=8, top_k=2,
    name="mistralai/Mixtral-8x7B-v0.1",
)


# ---------------------------------------------------------------------------
# A worked example: `python cost_model.py`
#
# Not part of the exercise — just a way to see the numbers move. Fill in your
# own GPU below once rung 2 gives you measured values instead of these.
# ---------------------------------------------------------------------------

def _explain(cfg: ModelConfig, hw: HardwareConfig, dtype: str = "bf16") -> None:
    gb = 1e9
    print(f"\n{'='*70}\n{cfg.name}  on  {hw.name}  ({dtype})\n{'='*70}")

    total = total_params(cfg)
    active = active_params_per_token(cfg)
    print(f"  parameters stored          {total/1e9:8.2f} B")
    print(f"  parameters used per token  {active/1e9:8.2f} B  "
          f"({100*active/total:.0f}% of stored)")
    print(f"  weights in memory          {weight_bytes(cfg, dtype)/gb:8.2f} GB")

    kvt = kv_bytes_per_token(cfg, dtype)
    print(f"  KV cache per token         {kvt/1024:8.1f} KB  "
          f"-> {kvt*2048/1e6:.0f} MB for a 2048-token conversation")
    fits = max_concurrent_seqs(cfg, hw, 2048, dtype)
    print(f"  users that fit at 2048 tok {fits:8d}")
    if fits == 0:
        print("    ^ the weights alone do not fit on this GPU. The timings")
        print("      below are still the right arithmetic, they just describe")
        print("      a machine you would have to build out of several GPUs.")

    print(f"\n  ridge point of this GPU    {hw.ridge_point:8.1f} FLOP/byte"
          f"   (above = compute bound)")
    for batch in (1, 8, 32, 128):
        ai = decode_arithmetic_intensity(cfg, batch, 2048, dtype)
        ms = predict_decode_latency(cfg, hw, batch, 2048, dtype) * 1e3
        where = "compute bound" if ai >= hw.ridge_point else "memory bound"
        print(f"  batch {batch:>4}  kv 2048    {ai:7.1f} FLOP/byte  "
              f"{ms:6.2f} ms/step  {batch/(ms/1e3):8.0f} tok/s  {where}")

    for kv in (2048, 32768):
        b = compute_bound_batch(cfg, hw, kv, dtype)
        answer = "never — KV traffic wins at every batch" if b is None \
            else f"batch {b:.0f}"
        print(f"  compute bound at kv {kv:>6}: {answer}")


if __name__ == "__main__":
    # Rough A100-80GB numbers. REPLACE with what you actually measure in
    # rung 2 — spec sheets lie by 15-30% and every prediction here inherits
    # that lie.
    A100 = HardwareConfig(peak_flops=250e12, peak_bw=1.6e12,
                          hbm_bytes=80 * 1024**3, name="A100-80GB (approx)")
    _explain(LLAMA_3_2_1B, A100)
    _explain(MIXTRAL_8X7B, A100)
