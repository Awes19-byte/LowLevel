"""
Rung 5 — Pallas kernels.

Kernel 1 (rmsnorm) is complete. Read it first; it exists to teach the API and
to make a point you will not like.

Kernels 2 and 3 have the plumbing written and the arithmetic left to you. The
plumbing is not the skill. The online softmax recurrence and the block-table
indirection are.

Everything here runs on CPU with interpret=True, so develop for correctness
there and only then move to GPU for timing.

    python pallas_kernels.py --test        # correctness, interpret mode, CPU ok
"""

import functools
import math

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl


# ===========================================================================
# Kernel 1 — fused RMSNorm. COMPLETE. This is your API tutorial.
# ===========================================================================

def _rmsnorm_kernel(x_ref, w_ref, o_ref, *, eps):
    """One program handles one row.

    Refs are not arrays. On the GPU backend they are pointers into global
    memory; `[...]` and `ref[pl.ds(...)]` emit the actual loads. The BlockSpec decides
    what slice of the full array this program sees.
    """
    x = x_ref[...]
    xf = x.astype(jnp.float32)
    v = jnp.mean(xf * xf)
    o_ref[...] = (xf * jax.lax.rsqrt(v + eps) * w_ref[...].astype(jnp.float32)
                  ).astype(o_ref.dtype)


def rmsnorm_pallas(x, w, eps=1e-5, interpret=False):
    n, d = x.shape
    return pl.pallas_call(
        functools.partial(_rmsnorm_kernel, eps=eps),
        out_shape=jax.ShapeDtypeStruct(x.shape, x.dtype),
        grid=(n,),
        in_specs=[pl.BlockSpec((None, d), lambda i: (i, 0)),
                  pl.BlockSpec((d,), lambda i: (0,))],
        out_specs=pl.BlockSpec((None, d), lambda i: (i, 0)),
        interpret=interpret,
        name="rmsnorm",
    )(x, w)


# ===========================================================================
# Kernel 2 — flash decode attention, GQA-aware. YOUR WORK.
# ===========================================================================

def _flash_decode_kernel(q_ref, k_ref, v_ref, o_ref, *, kv_len, block_k, rep,
                         scale):
    """One program per (batch, kv_head). Handles all `rep` query heads that
    share this kv head, so K and V are read exactly once — never expanded.

    q_ref : (rep, d)          the single decode query, for this kv head
    k_ref : (kv_len, d)       full K for this kv head, sliced inside
    v_ref : (kv_len, d)
    o_ref : (rep, d)

    Implement the online (streaming) softmax. Carry three things across kv
    blocks: the running row max, the running denominator, and the running
    weighted sum of V. Rescale the first two whenever the max moves.

    The whole point is that logits are never materialised over kv_len. If your
    implementation allocates anything of shape (rep, kv_len), you have written
    a slower version of what XLA already does.
    """
    d = q_ref.shape[-1]
    q = q_ref[...].astype(jnp.float32) * scale

    def body(i, carry):
        m, l, acc = carry
        kb = k_ref[pl.ds(i * block_k, block_k), :].astype(jnp.float32)
        vb = v_ref[pl.ds(i * block_k, block_k), :].astype(jnp.float32)
        s = jax.lax.dot_general(q, kb, (((1,), (1,)), ((), ())))  # (rep, block_k)

        # TODO: causal / length mask.
        # Position of column j in this block is i*block_k + j. Everything at or
        # before the current decode position is visible; the rest must not
        # contribute. Decide what value to write into s, and be careful about
        # what happens to a row whose entire block is masked.

        # TODO: online softmax update.
        #   m_new = ...
        #   correction factor for the old accumulator = ...
        #   p = ...
        #   l = ...
        #   acc = ...
        raise NotImplementedError("implement the online softmax recurrence")

    m0 = jnp.full((q_ref.shape[0],), -jnp.inf, jnp.float32)
    l0 = jnp.zeros((q_ref.shape[0],), jnp.float32)
    acc0 = jnp.zeros((q_ref.shape[0], d), jnp.float32)
    m, l, acc = jax.lax.fori_loop(0, kv_len // block_k, body, (m0, l0, acc0))

    # TODO: final normalisation.
    o_ref[...] = acc.astype(o_ref.dtype)


def flash_decode(q, k, v, block_k=128, interpret=False):
    """q: (B, H, D)   k, v: (B, S, Hk, D)  ->  (B, H, D)"""
    B, H, D = q.shape
    _, S, Hk, _ = k.shape
    rep = H // Hk
    assert S % block_k == 0, "pad kv_len to a multiple of block_k"

    qr = q.reshape(B, Hk, rep, D)
    out = pl.pallas_call(
        functools.partial(_flash_decode_kernel, kv_len=S, block_k=block_k,
                          rep=rep, scale=D ** -0.5),
        out_shape=jax.ShapeDtypeStruct((B, Hk, rep, D), q.dtype),
        grid=(B, Hk),
        in_specs=[
            pl.BlockSpec((None, None, rep, D), lambda b, g: (b, g, 0, 0)),
            pl.BlockSpec((None, S, None, D), lambda b, g: (b, 0, g, 0)),
            pl.BlockSpec((None, S, None, D), lambda b, g: (b, 0, g, 0)),
        ],
        out_specs=pl.BlockSpec((None, None, rep, D), lambda b, g: (b, g, 0, 0)),
        interpret=interpret,
        name="flash_decode",
    )(qr, k, v)
    return out.reshape(B, H, D)


# ===========================================================================
# Kernel 3 — paged decode attention. YOUR WORK.
# ===========================================================================

def _paged_decode_kernel(q_ref, kcache_ref, vcache_ref, table_ref, len_ref,
                         o_ref, *, page_size, max_pages, rep, scale):
    """Same math as kernel 2, but K and V live in a page pool and this
    sequence's pages are listed, out of order, in table_ref.

    kcache_ref : (n_pages, page_size, d)   the shared pool
    table_ref  : (max_pages,)              page ids for this sequence
    len_ref    : ()                        actual token count

    This is the kernel XLA cannot write for you, because the addresses are data
    dependent. It is also the kernel rung 6 needs.

    Two things to get right:
      - a page whose index is beyond this sequence's length must contribute
        nothing, and the last valid page is usually partial
      - the loop bound must be dynamic; do not loop over max_pages and rely on
        masking alone unless you have measured that it is free
    """
    # TODO: everything. Structure it like kernel 2, but load each block via
    # the page id from table_ref rather than by contiguous offset.
    raise NotImplementedError


def paged_decode(q, kcache, vcache, block_tables, lengths, page_size=16,
                 interpret=False):
    """q: (B, H, D)
    kcache, vcache: (n_pages, page_size, Hk, D)
    block_tables: (B, max_pages) int32, -1 for unused
    lengths: (B,) int32
    """
    raise NotImplementedError("wire this up once kernel 3 works")


# ===========================================================================
# References
# ===========================================================================

def rmsnorm_ref(x, w, eps=1e-5):
    xf = x.astype(jnp.float32)
    return (xf * jax.lax.rsqrt(jnp.mean(xf * xf, -1, keepdims=True) + eps)
            * w.astype(jnp.float32)).astype(x.dtype)


def attn_ref_naive(q, k, v):
    """The version rung 4 told you is bad. Kept as a baseline on purpose."""
    B, H, D = q.shape
    Hk = k.shape[2]
    rep = H // Hk
    k = jnp.repeat(k, rep, axis=2)
    v = jnp.repeat(v, rep, axis=2)
    s = jnp.einsum("bhd,bthd->bht", q, k).astype(jnp.float32) * (D ** -0.5)
    p = jax.nn.softmax(s, -1).astype(v.dtype)
    return jnp.einsum("bht,bthd->bhd", p, v)


def attn_ref_good(q, k, v):
    """The version rung 4 told you to write. This is the baseline that counts."""
    B, H, D = q.shape
    Hk = k.shape[2]
    rep = H // Hk
    qr = q.reshape(B, Hk, rep, D)
    s = jnp.einsum("bgrd,btgd->bgrt", qr, k).astype(jnp.float32) * (D ** -0.5)
    p = jax.nn.softmax(s, -1).astype(v.dtype)
    return jnp.einsum("bgrt,btgd->bgrd", p, v).reshape(B, H, D)


# ===========================================================================

def _test():
    key = jax.random.split(jax.random.PRNGKey(0), 4)
    x = jax.random.normal(key[0], (64, 512), jnp.float32)
    w = jax.random.normal(key[1], (512,), jnp.float32)
    a = rmsnorm_pallas(x, w, interpret=True)
    b = rmsnorm_ref(x, w)
    print(f"rmsnorm  max abs err {abs(a-b).max():.3e}  "
          f"{'OK' if abs(a-b).max() < 1e-4 else 'FAIL'}")

    B, H, Hk, D, S = 2, 8, 2, 64, 256
    q = jax.random.normal(key[2], (B, H, D), jnp.float32)
    k = jax.random.normal(key[3], (B, S, Hk, D), jnp.float32)
    v = jax.random.normal(key[0], (B, S, Hk, D), jnp.float32)

    ref = attn_ref_good(q, k, v)
    naive = attn_ref_naive(q, k, v)
    print(f"refs agree with each other: {abs(ref-naive).max():.3e}")

    try:
        out = flash_decode(q, k, v, block_k=64, interpret=True)
        err = abs(out - ref).max()
        print(f"flash    max abs err {err:.3e}  "
              f"{'OK' if err < 2e-3 else 'FAIL'}")
    except NotImplementedError as e:
        print(f"flash    not implemented yet: {e}")


if __name__ == "__main__":
    import sys
    if "--test" in sys.argv:
        _test()
    else:
        print(__doc__)
