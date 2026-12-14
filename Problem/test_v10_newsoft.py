"""v10_newsoft, v11_ovrwarp, v12_pingpong, v13_pingpong and v14_shrinqload (same softmax; v11 runs P V one tile late,
v12 adds the ping-pong of two warp groups, v13 widens V once per group and makes the groups persistent, v14 loads
fragments early and lightens the softmax side, v15 multiplies fp8 P with fp8 V where rows see >= 2560 keys):
anchored fixed shift (a),
fp16 Q K^T (f), overflow counter (d), optional tile skipping (b).

    python -m pytest Problem/test_v10_newsoft.py -v -s      (-s prints the counters of every case)

test_flash.py already checks v10_newsoft like every version (random inputs, decode). These tests add inputs that drive
each path of the new softmax, and read its counters (forward_with_stats: [tiles skipped, rows that failed the overflow
check, blocks]) to check that the path really ran:
  random            Gaussian q, k, v (bench.py's inputs): no row may overflow at the benchmark shapes
  huge key          one key has norm 400 but is orthogonal to every query: harmless for the anchored shift
  sink + skip=True  the first 32 keys are large and aligned with every query, every other key is tiny: (b) must skip
                    tiles, and no row may overflow
  later overflow    a key far stronger than every key of the first tile: P leaves the anchor's range
  S overflow        every score is 1600 d > 65504: the fp16 accumulator of Q K^T (f) overflows
The last two are known limitations (v10 has no fallback): the overflowing rows must be counted; their output is not
checked. Every other output must match the fp32 reference within FP8_ATOL, as in test_flash.py.
"""

import functools

import pytest
import torch

from bench import FP8_ATOL, make_inputs, reference
from build import build

E4M3 = torch.float8_e4m3fn


VERSIONS = ["v10_newsoft", "v11_ovrwarp", "v12_pingpong", "v13_pingpong", "v14_shrinqload", "v15_acclost",
            "v16_ppend"]


@functools.cache
def compiled(version: str):
    return build(version)


@pytest.fixture(params=VERSIONS)
def mod(request):
    return compiled(request.param)


def run_case(mod, q, k, v, causal, skip=False, check_output=True):
    """(max error against the fp32 reference, tiles skipped, rows overflowed, blocks); prints them."""
    o, stats = mod.forward_with_stats(q, k, v, causal, skip)
    skipped, overflowed, blocks = stats.tolist()
    err = float("nan")
    if check_output:
        group = q.shape[1] // k.shape[1]
        ref = reference(q, k.repeat_interleave(group, 1), v.repeat_interleave(group, 1), causal)
        assert torch.isfinite(o).all(), "output contains NaN or inf"
        err = (o.float() - ref).abs().max().item()
    print(f"\n  q {tuple(q.shape)} k {tuple(k.shape)} causal={causal} skip={skip}: max error {err:.2e}, "
          f"tiles skipped {skipped}, rows overflowed {overflowed}, blocks {blocks}")
    return err, skipped, overflowed, blocks


def unit(d):
    return torch.ones(d, device="cuda") / d ** 0.5


def sink_inputs(heads: int, n: int, d: int, seed: int = 0):
    """Keys 0..31 are 30 u (u = unit vector) plus a little noise, every query is 20 u plus noise, every other key is
    tiny: the scores of the sink keys are about 600, the others about 1. With skip=True every tile without sink keys is
    skipped exactly (its P are below 2^-26)."""
    gen = torch.Generator(device="cuda").manual_seed(seed)
    q = 20 * unit(d) + 0.3 * torch.randn(1, heads, n, d, device="cuda", generator=gen)
    k = 0.05 * torch.randn(1, heads, n, d, device="cuda", generator=gen)
    k[:, :, :32] = 30 * unit(d) + 0.05 * torch.randn(1, heads, min(32, n), d, device="cuda", generator=gen)
    v = torch.randn(1, heads, n, d, device="cuda", generator=gen)
    return tuple(t.to(E4M3) for t in (q, k, v))


STRONG_KEY = 300  # past the first key tile of every configuration (32, 64 or 128 keys)


def later_overflow_inputs(heads: int, n: int, d: int, seed: int = 0):
    """Queries 20 u plus noise, tiny keys, except key 300 = 30 u: its score (about 600) is far above every score of the
    first tile (about 1), so P = 2^(x - c_i) overflows for the rows that see key 300."""
    gen = torch.Generator(device="cuda").manual_seed(seed)
    q = 20 * unit(d) + 0.3 * torch.randn(1, heads, n, d, device="cuda", generator=gen)
    k = 0.05 * torch.randn(1, heads, n, d, device="cuda", generator=gen)
    k[:, :, STRONG_KEY] = 30 * unit(d)
    v = torch.randn(1, heads, n, d, device="cuda", generator=gen)
    return tuple(t.to(E4M3) for t in (q, k, v))


def huge_key_inputs(heads: int, n: int, d: int, seed: int = 0):
    """Gaussian q, k, v, except that channel 0 of every query is 0 and key 5 is (400, 0, ..., 0): |k_5| = 400 but
    q . k_5 = 0."""
    q, k, v = make_inputs(1, heads, n, d, dtype=torch.float32, seed=seed)
    q[..., 0] = 0
    k[:, :, 5] = 0
    k[:, :, 5, 0] = 400
    return tuple(t.to(E4M3) for t in (q, k, v))


def s_overflow_inputs(heads: int, n: int, d: int, seed: int = 0):
    """Every channel of q and k is 40 (an e4m3 value): S = 1600 d (102,400 at d=64) overflows fp16."""
    gen = torch.Generator(device="cuda").manual_seed(seed)
    q = torch.full((1, heads, n, d), 40.0, device="cuda")
    k = torch.full((1, heads, n, d), 40.0, device="cuda")
    v = torch.randn(1, heads, n, d, device="cuda", generator=gen)
    return tuple(t.to(E4M3) for t in (q, k, v))


RANDOM_SHAPES = [(1, 1, 1, 64), (1, 2, 17, 64), (2, 3, 64, 64), (1, 2, 128, 128), (2, 2, 1000, 64), (1, 4, 1000, 128),
                 (1, 2, 4096, 128), (1, 1, 1000, 128),  # (1, 1, 1000, 128) splits the keys (few blocks): lse path
                 # v12: an odd number of query tiles (3 of 128 rows at d=128, 5 of 64 causal, 3 of 64 at d=64), so the
                 # last block's second warp group has no tile; the last one also splits the keys
                 (1, 3, 300, 128), (2, 2, 150, 64), (1, 1, 300, 128)]


@pytest.mark.parametrize("skip", [False, True], ids=["dense", "skip"])
@pytest.mark.parametrize("causal", [False, True], ids=["full", "causal"])
@pytest.mark.parametrize("shape", RANDOM_SHAPES, ids=lambda s: "B{}-H{}-N{}-d{}".format(*s))
def test_random(mod, shape, causal, skip):
    q, k, v = make_inputs(*shape, dtype=E4M3)
    err, _, overflowed, _ = run_case(mod, q, k, v, causal, skip)
    assert err <= FP8_ATOL
    assert overflowed == 0


@pytest.mark.parametrize("causal", [False, True], ids=["full", "causal"])
@pytest.mark.parametrize("d", [64, 128])
def test_random_no_overflow_at_benchmark_shapes(mod, d, causal):
    """bench.py's default shape (B=1, H=16, N=4096)."""
    err, _, overflowed, _ = run_case(mod, *make_inputs(1, 16, 4096, d, dtype=E4M3), causal)
    assert err <= FP8_ATOL
    assert overflowed == 0, f"{overflowed} rows overflowed"


@pytest.mark.parametrize("causal", [False, True], ids=["full", "causal"])
@pytest.mark.parametrize("d", [64, 128])
def test_random_gqa(mod, d, causal):
    gen = torch.Generator(device="cuda").manual_seed(3)
    q, k, v = (torch.randn(1, h, 1000, d, device="cuda", generator=gen).to(E4M3) for h in (8, 2, 2))
    err, _, overflowed, _ = run_case(mod, q, k, v, causal)
    assert err <= FP8_ATOL
    assert overflowed == 0


@pytest.mark.parametrize("causal", [False, True], ids=["full", "causal"])
@pytest.mark.parametrize("d", [64, 128])
def test_huge_orthogonal_key(mod, d, causal):
    err, _, overflowed, _ = run_case(mod, *huge_key_inputs(8, 2048, d), causal)
    assert err <= FP8_ATOL
    assert overflowed == 0


# 8 heads x 2048 tokens: enough blocks that the keys are not split, so every block sees the sink tile first.
@pytest.mark.parametrize("causal", [False, True], ids=["full", "causal"])
@pytest.mark.parametrize("d", [64, 128])
def test_sink_skips_tiles(mod, d, causal):
    err, skipped, overflowed, _ = run_case(mod, *sink_inputs(8, 2048, d), causal, skip=True)
    assert err <= FP8_ATOL
    assert skipped > 0, "(b) skipped no tile"
    assert overflowed == 0


@pytest.mark.parametrize("causal", [False, True], ids=["full", "causal"])
@pytest.mark.parametrize("d", [64, 128])
def test_sink_with_split_keys(mod, d, causal):
    """One head, 1000 tokens: few blocks, so the keys are split; later splits don't contain the sink tile."""
    err, _, _, _ = run_case(mod, *sink_inputs(1, 1000, d), causal, skip=True)
    assert err <= FP8_ATOL


# Known limitations (no fallback): the overflowing rows must be counted. Their output is not checked.
@pytest.mark.parametrize("causal", [False, True], ids=["full", "causal"])
@pytest.mark.parametrize("d", [64, 128])
def test_later_overflow_is_counted(mod, d, causal):
    heads, n = 8, 2048
    _, _, overflowed, _ = run_case(mod, *later_overflow_inputs(heads, n, d), causal, check_output=False)
    # every row sees the strong key, except rows 0 .. STRONG_KEY - 1 with the causal mask
    assert overflowed == heads * (n - STRONG_KEY if causal else n)


@pytest.mark.parametrize("causal", [False, True], ids=["full", "causal"])
@pytest.mark.parametrize("d", [64, 128])
def test_s_overflow_is_counted(mod, d, causal):
    heads, n = 8, 2048
    _, _, overflowed, _ = run_case(mod, *s_overflow_inputs(heads, n, d), causal, check_output=False)
    assert overflowed == heads * n  # every score overflows


def test_forward_matches_forward_with_stats(mod):
    q, k, v = make_inputs(1, 4, 1000, 128, dtype=E4M3)
    for causal in (False, True):
        o1 = mod.forward(q, k, v, causal)
        o2, _ = mod.forward_with_stats(q, k, v, causal)
        assert torch.equal(o1, o2)


# v13: persistent warp groups take query tiles from a counter that the last group resets. Calls in a row must give the
# same result (a counter left non-zero would make the next call skip tiles). 16 heads x 2048 tokens is enough query
# tiles for the persistent launch (no split-KV) at d=64 and d=128.
@pytest.mark.parametrize("causal", [False, True], ids=["full", "causal"])
@pytest.mark.parametrize("d", [64, 128])
def test_calls_in_a_row(mod, d, causal):
    q, k, v = make_inputs(1, 16, 2048, d, dtype=E4M3)
    ref = reference(q, k, v, causal)
    outs = [mod.forward(q, k, v, causal) for _ in range(3)]
    for o in outs:
        assert (o.float() - ref).abs().max().item() <= FP8_ATOL
        assert torch.equal(o, outs[0])


# v15: with 4096 tokens every row sees enough keys for fp8 P V; the sink keys are in the first key tile, which keeps
# fp16 P (CPU emulation with sink inputs: 2.4e-2 if every key tile were fp8, 2.0e-4 with the first one in fp16).
@pytest.mark.parametrize("causal", [False, True], ids=["full", "causal"])
@pytest.mark.parametrize("d", [64, 128])
def test_sink_long(mod, d, causal):
    err, _, overflowed, _ = run_case(mod, *sink_inputs(4, 4096, d), causal)
    assert err <= FP8_ATOL
    assert overflowed == 0


@pytest.mark.parametrize("causal", [False, True], ids=["full", "causal"])
@pytest.mark.parametrize("d", [64, 128])
def test_v15_fp8_pv_runs_and_turns_off(d, causal):
    """fp8 P V must change the result (it ran), stay within FP8_ATOL, and fp8_pv_min_keys=0 must give the fp16 path."""
    mod = compiled("v15_acclost")
    q, k, v = make_inputs(1, 4, 4096, d, dtype=E4M3)
    ref = reference(q, k, v, causal)
    o8, st8 = mod.forward_with_stats(q, k, v, causal, False, mod.FP8_PV_MIN_KEYS)
    o16, st16 = mod.forward_with_stats(q, k, v, causal, False, 0)
    err8 = (o8.float() - ref).abs().max().item()
    err16 = (o16.float() - ref).abs().max().item()
    print(f"\n  d={d} causal={causal}: max error fp8 P V {err8:.2e}, fp16 P V {err16:.2e}")
    assert err8 <= FP8_ATOL and err16 <= FP8_ATOL
    assert not torch.equal(o8, o16)
    assert st8.tolist()[1] == 0 and st16.tolist()[1] == 0
