"""Correctness of every kernel version in csrc/ against an fp32 reference.

    pytest Problem/test_flash.py               all versions
    pytest Problem/test_flash.py -k v1_naive   one version
    pytest Problem/test_flash.py -x            stop at the first failure

The rule is the one the official FlashAttention tests use: our max error against the fp32
reference must be at most 2x the max error of PyTorch's own fp16 kernel on the same inputs.
Versions that take fp8 only (v8_unified) get fp8 e4m3 inputs and the fp8 limit, FP8_ATOL from bench.py:
SDPA has no fp8 path, and the fp8 tensor cores accumulate with less precision (guide section 0.4).
New files csrc/vN_*.cu are picked up automatically.

Versions with a decode() (v8_unified) also get the decode tests: fp8 e4m3 q and paged KV cache, grouped-query
attention, split-KV, scales. The fp8 limit again; SDPA on fp16 copies of the gathered cache is printed for scale.
"""

import functools

import pytest
import torch

from bench import DTYPES, FP8_ATOL, decode_errors, input_dtype, make_decode_inputs, make_inputs, max_errors
from build import build, versions

# (B, H, N, d). Sequence lengths that are not multiples of any tile size catch most indexing bugs.
SHAPES = [
    (1, 1, 1, 64),
    (1, 2, 17, 64),
    (2, 3, 64, 64),
    (1, 2, 128, 128),
    (2, 2, 1000, 64),
    (1, 4, 1000, 128),
    (1, 2, 4096, 128),
]


@functools.cache
def compiled(version: str):
    return build(version)


@pytest.mark.parametrize("causal", [False, True], ids=["full", "causal"])
@pytest.mark.parametrize("shape", SHAPES, ids=lambda s: "B{}-H{}-N{}-d{}".format(*s))
@pytest.mark.parametrize("version", versions())
def test_matches_reference(version, shape, causal):
    declared = input_dtype(version)
    q, k, v = make_inputs(*shape, dtype=DTYPES[declared or "fp16"])
    out = compiled(version).forward(q, k, v, causal)
    assert out.shape == q.shape and out.dtype == (torch.float16 if q.dtype.itemsize == 1 else q.dtype)
    assert torch.isfinite(out).all(), "output contains NaN or inf"
    err, err_sdpa = max_errors(out, q, k, v, causal)
    if q.dtype.itemsize == 1:
        assert err <= FP8_ATOL, f"max error {err:.3e} > the fp8 limit {FP8_ATOL:.0e} (SDPA on fp16 copies: {err_sdpa:.3e})"
    else:
        assert err <= 2 * err_sdpa + 1e-5, f"max error {err:.3e} > 2 x SDPA's {err_sdpa:.3e}"


@pytest.mark.parametrize("version", versions())
def test_rejects_fp32_inputs(version):
    q, k, v = (t.float() for t in make_inputs(1, 1, 16, 64))
    with pytest.raises(RuntimeError, match="fp16"):
        compiled(version).forward(q, k, v, False)


# (B, Hq, Hkv, d, page_size, seq_lens, new tokens per sequence, num_splits)
DECODE_CASES = [
    (1, 4, 4, 64, 1, [1], 1, 0),                # one cached token, no grouping
    (3, 8, 2, 128, 16, [1, 17, 300], 1, 0),     # G = 4, ragged lengths, partly filled pages
    (2, 32, 8, 128, 16, [4096, 33], 1, 0),      # Llama-3-8B's heads
    (2, 28, 4, 128, 1, [1000, 513], 1, 0),      # G = 7, page_size 1 (SGLang's default)
    (1, 16, 1, 64, 64, [5000], 1, 0),           # G = 16 (multi-query), big pages
    (2, 8, 8, 64, 16, [64, 128], 1, 1),         # forced: no split
    (1, 8, 2, 128, 16, [2048], 1, 37),          # forced: many splits, some of them empty
    (2, 8, 2, 128, 16, [0, 100], 1, 0),         # an empty sequence gives 0
    (2, 8, 2, 128, 16, [300, 77], 5, 0),        # extend: 5 new tokens per sequence, causal
]
# (q_scale, k_scale, v_scale). q and the cache are fp8 e4m3; the scales are powers of 2, so dequantizing is exact.
DECODE_SCALES = [
    (1.0, 1.0, 1.0),
    (0.5, 2.0, 0.25),
    (2.0, 0.5, 4.0),
]


def decode_versions() -> list[str]:
    return [v for v in versions() if hasattr(compiled(v), "decode")]


@pytest.mark.parametrize("scales", DECODE_SCALES, ids=lambda s: "scales-q{}-k{}-v{}".format(*s))
@pytest.mark.parametrize("case", DECODE_CASES,
                         ids=lambda c: "B{}-Hq{}-Hkv{}-d{}-page{}-L{}-new{}-splits{}".format(
                             *c[:5], "_".join(map(str, c[5])), *c[6:]))
@pytest.mark.parametrize("version", decode_versions())
def test_decode_matches_reference(version, case, scales):
    batch, q_heads, kv_heads, dim, page_size, seq_lens, nq, splits = case
    q_scale, k_scale, v_scale = scales
    inputs = make_decode_inputs(batch, q_heads, kv_heads, seq_lens, dim, page_size, nq=nq)
    out = compiled(version).decode(*inputs, num_splits=splits, k_scale=k_scale, v_scale=v_scale, q_scale=q_scale)
    assert out.shape == inputs[0].shape and out.dtype == torch.float16
    assert torch.isfinite(out).all(), "output contains NaN or inf"
    err, err_sdpa = decode_errors(out, *inputs, k_scale, v_scale, q_scale)
    assert err <= FP8_ATOL, f"max error {err:.3e} > the fp8 limit {FP8_ATOL:.0e} (SDPA on fp16 copies: {err_sdpa:.3e})"


@pytest.mark.parametrize("kv_dtype", [torch.float16, torch.float8_e5m2], ids=["fp16", "e5m2"])
@pytest.mark.parametrize("version", decode_versions())
def test_decode_rejects_non_e4m3_cache(version, kv_dtype):
    q, k_cache, v_cache, block_table, seq_lens = make_decode_inputs(1, 4, 4, [16], 64, 16, kv_dtype=kv_dtype)
    with pytest.raises(RuntimeError, match="e4m3"):
        compiled(version).decode(q, k_cache, v_cache, block_table, seq_lens)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float8_e5m2], ids=["fp16", "bf16", "e5m2"])
@pytest.mark.parametrize("version", [v for v in versions() if input_dtype(v) == "fp8_e4m3"])
def test_fp8_only_rejects_other_types(version, dtype):
    q, k, v = make_inputs(1, 1, 16, 64, dtype)
    with pytest.raises(RuntimeError, match="e4m3"):
        compiled(version).forward(q, k, v, False)
    if hasattr(compiled(version), "decode"):
        dq, k_cache, v_cache, block_table, seq_lens = make_decode_inputs(1, 4, 4, [16], 64, 16, dtype=dtype)
        with pytest.raises(RuntimeError, match="e4m3"):
            compiled(version).decode(dq, k_cache, v_cache, block_table, seq_lens)
