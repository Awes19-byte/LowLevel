"""Time, profile or check your kernels (csrc/) and, optionally, PyTorch's FlashAttention (SDPA).

    python Problem/bench.py --version v1_naive                          v1 next to SDPA, N = 512..8192, both masks
    python Problem/bench.py --version v1_naive --no-sdpa                v1 alone
    python Problem/bench.py --version v1_naive v2_fused --seq 4096      two of your versions next to SDPA
    python Problem/bench.py --version v1_naive --dtype bf16 --no-sdpa   other input types (default fp16)
    python Problem/bench.py --version v8_unified                        v8 takes fp8 e4m3 only: chosen automatically
    python Problem/bench.py --version v1_naive --seq 4096 --profile     for nsys / ncu (guide section 8)
    python Problem/bench.py --version v1_naive --seq 128 1000 --check   run once, compare to the fp32 reference
    python Problem/bench.py --seq 4096 --profile                        SDPA alone

Decode (v8: one new token per sequence, paged KV cache), --decode. Measured in GB/s of K and V read:
    python Problem/bench.py --decode --version v8_unified               B=8, Hq=32, Hkv=8, L = 1024..16384, all fp8 e4m3
    python Problem/bench.py --decode --version v8_unified --page-size 1
    python Problem/bench.py --decode --version v8_unified --seq 1 17 4096 --check

The two kinds of kernels are kept apart, and both have the signature attention(q, k, v, causal) -> o:
    custom_kernel(version)   csrc/<version>.cu, compiled by build.py
    sdpa(q, k, v, causal)    PyTorch's FlashAttention-2 kernel; runs unless --no-sdpa
select_kernels() decides which ones run. Every output is compared with the same fp32 reference.

A version can declare the only input type it takes (INPUT_DTYPE in its module; v8_unified: "fp8_e4m3"); --dtype
then defaults to it. SDPA has no fp8 path: on fp8 inputs it runs on an fp16 copy of the same values (exact), made
outside the timing. It is then a speed yardstick only, and the error limit is --atol.

Timing uses triton.testing.do_bench: median, with the L2 cache flushed before every run.
Laptop clocks drift: compare the "% of SDPA" column across runs, not the raw milliseconds.
"""

import argparse
import functools
import subprocess
import sys
import time
from collections.abc import Callable

import torch
import torch.nn.functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel
from triton.testing import do_bench

from build import build, versions

# attention(q, k, v, causal) -> o
Attention = Callable[[torch.Tensor, torch.Tensor, torch.Tensor, bool], torch.Tensor]

SWEEP = [1024, 2048, 4096, 8192]
DECODE_SWEEP = [1024, 4096, 16384]
PEAK_GBPS = 380  # DRAM bandwidth measured on this laptop (guide section 1)
FP8_ATOL = 1e-2  # error limit for fp8 inputs (and whenever SDPA can't give one); test_flash.py uses it too
DTYPES = {
    "fp16": torch.float16,
    "bf16": torch.bfloat16,
    "fp8_e4m3": torch.float8_e4m3fn,
    "fp8_e5m2": torch.float8_e5m2,
}


# ------------------------------------------------------------------ inputs, reference, accounting


def make_inputs(batch: int, heads: int, seq: int, dim: int, dtype: torch.dtype = torch.float16, seed: int = 0):
    """q, k, v: [B, H, N, d] on the GPU, reproducible for a given seed."""
    gen = torch.Generator(device="cuda").manual_seed(seed)
    shape = (batch, heads, seq, dim)
    # randn can't sample fp8 directly: sample in fp32, then round to the target type.
    sample_dtype = dtype if dtype.itemsize > 1 else torch.float32
    return tuple(
        torch.randn(shape, device="cuda", dtype=sample_dtype, generator=gen).to(dtype) for _ in range(3)
    )


def reference(q, k, v, causal: bool) -> torch.Tensor:
    """Attention in fp32, one (batch, head) at a time so memory stays at one N x N matrix."""
    n = q.shape[-2]
    scale = q.shape[-1] ** -0.5
    mask = torch.ones(n, n, dtype=torch.bool, device=q.device).triu(1) if causal else None
    out = torch.empty(q.shape, dtype=torch.float32, device=q.device)
    for b in range(q.shape[0]):
        for h in range(q.shape[1]):
            s = (q[b, h].float() @ k[b, h].float().T) * scale
            if mask is not None:
                s.masked_fill_(mask, float("-inf"))
            out[b, h] = torch.softmax(s, dim=-1) @ v[b, h].float()
    return out


def max_error(out: torch.Tensor, ref: torch.Tensor) -> float:
    return (out.float() - ref).abs().max().item()


def error_limit(sdpa_error: float | None, atol: float) -> float:
    """The test_flash.py rule, 2x SDPA's error, when SDPA ran on these inputs; otherwise --atol."""
    return atol if sdpa_error is None else 2 * sdpa_error + 1e-5


def attention_flops(batch: int, heads: int, seq: int, dim: int, causal: bool) -> float:
    """Two matmuls of 2*N*N*d FLOPs per head; causal does about half."""
    return 4 * batch * heads * seq * seq * dim / (2 if causal else 1)


def gpu_status() -> str:
    """SM clock, power draw and temperature, from nvidia-smi."""
    query = "--query-gpu=clocks.sm,power.draw,temperature.gpu"
    result = subprocess.run(["nvidia-smi", query, "--format=csv,noheader"], capture_output=True, text=True)
    return f"{result.stdout.strip()} °C" if result.stdout.strip() else "unknown"


def wake_gpu(seconds: float = 1.0) -> None:
    """Keep the GPU busy until its clock has ramped up. An idle laptop GPU sits near 210 MHz,
    which would slow down whichever kernel is timed first."""
    x = torch.randn(4096, 4096, device="cuda", dtype=torch.float16)
    end = time.perf_counter() + seconds
    while time.perf_counter() < end:
        for _ in range(10):
            x @ x
        torch.cuda.synchronize()


def first_line(error: Exception) -> str:
    text = str(error).strip()
    return text.splitlines()[0] if text else type(error).__name__


# ------------------------------------------------------------------ the two kinds of kernels


def sdpa(q, k, v, causal: bool) -> torch.Tensor:
    """PyTorch's FlashAttention-2 kernel, and nothing else: raises if it can't take these inputs (fp8)."""
    with sdpa_kernel(SDPBackend.FLASH_ATTENTION):
        return F.scaled_dot_product_attention(q, k, v, is_causal=causal)


def sdpa_inputs(q, k, v):
    """What SDPA gets: the inputs themselves, or for fp8 an fp16 copy of the same values (exact, since every fp8
    value is an fp16 value). Make it once per shape, outside the timing."""
    return tuple(t.half() for t in (q, k, v)) if q.dtype.itemsize == 1 else (q, k, v)


def custom_kernel(version: str) -> Attention:
    """forward(q, k, v, causal) of csrc/<version>.cu, compiled first if anything changed."""
    return build(version).forward


def input_dtype(version: str) -> str | None:
    """The only input type a version takes, if its module declares one (v8_unified: "fp8_e4m3")."""
    return getattr(build(version), "INPUT_DTYPE", None)


def select_kernels(custom_versions: list[str], with_sdpa: bool) -> dict[str, Attention]:
    """Name -> attention function, in the order they run. SDPA goes first: it is the yardstick."""
    kernels = {"sdpa": sdpa} if with_sdpa else {}
    for version in custom_versions:
        kernels[version] = custom_kernel(version)
    return kernels


def max_errors(out, q, k, v, causal: bool) -> tuple[float, float]:
    """(max |out - fp32 reference|, max |SDPA - fp32 reference|) on the same inputs (for fp8: SDPA on an fp16
    copy of the same values). Used by test_flash.py."""
    ref = reference(q, k, v, causal)
    return max_error(out, ref), max_error(sdpa(*sdpa_inputs(q, k, v), causal), ref)


# ------------------------------------------------------------------ decode (v8): a paged KV cache


def make_decode_inputs(batch: int, q_heads: int, kv_heads: int, seq_lens: list[int], dim: int, page_size: int,
                       dtype: torch.dtype = torch.float8_e4m3fn, kv_dtype: torch.dtype = torch.float8_e4m3fn,
                       nq: int = 1, seed: int = 0):
    """q, k_cache, v_cache, block_table, seq_lens for decode(), reproducible for a given seed.

    q is [B, Hq, d] (nq = 1) or [B, Hq, nq, d]. The cache is [num_pages, page_size, Hkv, d]; each sequence's
    pages are scattered at random through it, as in a real server. Unused block_table entries are -1, so a
    kernel that reads past a sequence's pages fails loudly under compute-sanitizer.
    """
    gen = torch.Generator(device="cuda").manual_seed(seed)
    pages_per_seq = [(n + page_size - 1) // page_size for n in seq_lens]
    num_pages = sum(pages_per_seq) + 1
    cache_shape = (num_pages, page_size, kv_heads, dim)
    k_cache, v_cache = (torch.randn(cache_shape, device="cuda", generator=gen).to(kv_dtype) for _ in range(2))
    order = torch.randperm(num_pages, device="cuda", generator=gen).to(torch.int32)
    block_table = torch.full((batch, max(max(pages_per_seq), 1)), -1, dtype=torch.int32, device="cuda")
    start = 0
    for b, count in enumerate(pages_per_seq):
        block_table[b, :count] = order[start:start + count]
        start += count
    q_shape = (batch, q_heads, dim) if nq == 1 else (batch, q_heads, nq, dim)
    q = torch.randn(q_shape, device="cuda", generator=gen).to(dtype)
    return q, k_cache, v_cache, block_table, torch.tensor(seq_lens, dtype=torch.int32, device="cuda")


def gather_kv(cache: torch.Tensor, block_table: torch.Tensor, b: int, length: int) -> torch.Tensor:
    """Sequence b's cached keys (or values), in token order: [L, Hkv, d]."""
    page_size = cache.shape[1]
    pages = block_table[b, : (length + page_size - 1) // page_size].long()
    return cache[pages].reshape(-1, *cache.shape[2:])[:length]


def decode_attention(q, k_cache, v_cache, block_table, seq_lens, k_scale=1.0, v_scale=1.0, q_scale=1.0,
                     dtype: torch.dtype = torch.float32, use_sdpa: bool = False) -> torch.Tensor:
    """Guide section 0.5, one sequence at a time: gather the pages, repeat each KV head G times, attend.

    dtype=float32: the reference. use_sdpa=True with dtype=float16: PyTorch's own kernel on the same values, the
    error yardstick. The new tokens are the last nq of each sequence (causal); an empty sequence gives 0.
    """
    q4 = q if q.dim() == 4 else q[:, :, None]
    batch, q_heads, nq, dim = q4.shape
    group = q_heads // k_cache.shape[2]
    out = torch.zeros(q4.shape, dtype=dtype, device=q.device)
    for b, length in enumerate(seq_lens.tolist()):
        if length == 0:
            continue
        k, v = (gather_kv(cache, block_table, b, length).to(dtype) * scale
                for cache, scale in ((k_cache, k_scale), (v_cache, v_scale)))
        k, v = (x.repeat_interleave(group, dim=1).transpose(0, 1) for x in (k, v))  # [Hq, L, d]
        visible = (torch.arange(length, device=q.device)[None]
                   <= torch.arange(nq, device=q.device)[:, None] + length - nq)  # [nq, L]
        qb = q4[b].to(dtype) * q_scale
        if use_sdpa:
            out[b] = F.scaled_dot_product_attention(qb, k, v, attn_mask=visible)
        else:
            s = (qb @ k.transpose(-1, -2)) * dim ** -0.5
            out[b] = torch.softmax(s.masked_fill(~visible, float("-inf")), dim=-1).nan_to_num() @ v
    return out if q.dim() == 4 else out[:, :, 0]


def decode_errors(out, q, k_cache, v_cache, block_table, seq_lens, k_scale=1.0, v_scale=1.0,
                  q_scale=1.0) -> tuple[float, float]:
    """(max |out - fp32 reference|, max |SDPA in fp16 on the same values - fp32 reference|). Used by test_flash.py."""
    args = (q, k_cache, v_cache, block_table, seq_lens, k_scale, v_scale, q_scale)
    ref = decode_attention(*args)
    return max_error(out, ref), max_error(decode_attention(*args, dtype=torch.float16, use_sdpa=True), ref)


def decode_bytes(batch: int, kv_heads: int, seq_len: int, dim: int, kv_dtype: torch.dtype) -> int:
    """Bytes of K and V a decode step must read: every cached token of every KV head, once."""
    return 2 * batch * seq_len * kv_heads * dim * kv_dtype.itemsize


def run_decode(args, versions_to_run: list[str]) -> bool:
    """Timing (default), --check or --profile for decode(). q and the cache are fp8 e4m3 (v8_unified's only type).
    SDPA runs on contiguous fp16 copies of the same q, K and V (gathered and widened outside the timing): a
    yardstick for a non-paged fp16 kernel, not the same work."""
    dtype = kv_dtype = torch.float8_e4m3fn
    kernels = {}
    for version in versions_to_run:
        module = build(version)
        if not hasattr(module, "decode"):
            sys.exit(f"{version} has no decode(); only v8_unified does")
        kernels[version] = functools.partial(module.decode, num_splits=args.splits)
    seqs = args.seq or (DECODE_SWEEP if not (args.check or args.profile) else [4096])
    timing = not (args.check or args.profile)
    if timing:
        wake_gpu()
        print(f"{torch.cuda.get_device_name()} | after a 1 s warm-up: {gpu_status()}")
        print(f"decode: B={args.batch} Hq={args.heads} Hkv={args.kv_heads} d={args.dim}, q and cache fp8_e4m3, "
              f"page_size={args.page_size} | do_bench median, L2 flushed\n")
        print(f"{'L':>7}  {'kernel':<20} {'ms':>9} {'GB/s':>8} {'% of ' + str(PEAK_GBPS):>9} {'max err vs fp32':>16}")
    all_ok, calls = True, []
    for seq in seqs:
        inputs = make_decode_inputs(args.batch, args.heads, args.kv_heads, [seq] * args.batch, args.dim,
                                    args.page_size, dtype, kv_dtype)
        q, k_cache, v_cache, block_table, seq_lens = inputs
        ref = decode_attention(*inputs)
        named = dict(kernels)
        if args.sdpa:
            k, v = (torch.stack([gather_kv(c, block_table, b, seq) for b in range(args.batch)]).transpose(1, 2)
                    .half().contiguous() for c in (k_cache, v_cache))  # [B, Hkv, L, d], fp16
            named = {"sdpa (contiguous)": lambda *_, q16=q.half(), k=k, v=v: F.scaled_dot_product_attention(
                q16[:, :, None], k, v, enable_gqa=True)[:, :, 0], **named}
        for name, kernel in named.items():
            call = functools.partial(kernel, *inputs)
            itemsize_dtype = torch.float16 if name.startswith("sdpa") else kv_dtype
            if args.profile:
                for _ in range(args.warmup):
                    call()
                calls.append((f"{name} decode B={args.batch} Hq={args.heads} Hkv={args.kv_heads} L={seq}", call))
                continue
            try:
                out = call()
            except RuntimeError as e:
                torch.cuda.empty_cache()
                print(f"{seq:>7}  {name:<20} {first_line(e)}")
                all_ok &= name.startswith("sdpa")
                continue
            err = max_error(out, ref)
            if args.check:
                if name.startswith("sdpa"):
                    continue
                # The test_flash.py rule: 2x the error of PyTorch's kernel in fp16 on the same values.
                sdpa_err = max_error(decode_attention(*inputs, dtype=torch.float16, use_sdpa=True), ref)
                limit = error_limit(sdpa_err, args.atol)
                ok = bool(torch.isfinite(out).all()) and err <= limit
                all_ok &= ok
                print(f"{'PASS' if ok else 'FAIL'}  L={seq:<7} {name:<20} max error {err:.2e}  "
                      f"(limit {limit:.2e}, 2x SDPA)")
                continue
            ms = do_bench(call, warmup=50, rep=500, return_mode="median")
            gbps = decode_bytes(args.batch, args.kv_heads, seq, args.dim, itemsize_dtype) / ms / 1e6
            print(f"{seq:>7}  {name:<20} {ms:>9.4f} {gbps:>8.1f} {100 * gbps / PEAK_GBPS:>8.1f}% {err:>16.1e}")
        if timing and len(named) > 1:
            print()
    if args.profile:
        torch.cuda.synchronize()
        torch.cuda.profiler.start()
        for label, call in calls:
            for _ in range(args.iters):
                with torch.cuda.nvtx.range(label):
                    call()
        torch.cuda.synchronize()
        torch.cuda.profiler.stop()
        print(f"profiled {len(seqs)} length(s) x {args.iters} call(s) of {', '.join(named)}")
    elif timing:
        print(f"at end: {gpu_status()}")
    return all_ok


# ------------------------------------------------------------------ the three modes


def run_timing(args, shapes, kernels: dict[str, Attention]) -> None:
    wake_gpu()
    print(f"{torch.cuda.get_device_name()} | after a 1 s warm-up: {gpu_status()}")
    fp8_note = " | SDPA on an fp16 copy of the same values" if DTYPES[args.dtype].itemsize == 1 else ""
    print(f"B={args.batch} H={args.heads} d={args.dim} {args.dtype}{fp8_note} | do_bench median, L2 flushed\n")
    print(f"{'N':>6} {'causal':>6}  {'kernel':<14} {'ms':>10} {'TFLOPS':>7} {'% of SDPA':>10} {'max err vs fp32':>16}")
    for seq, causal in shapes:
        q, k, v = make_inputs(args.batch, args.heads, seq, args.dim, DTYPES[args.dtype])
        ref = reference(q, k, v, causal)
        flops = attention_flops(args.batch, args.heads, seq, args.dim, causal)
        sdpa_qkv = sdpa_inputs(q, k, v)
        sdpa_ms = sdpa_err = None
        for name, attention in kernels.items():
            row = f"{seq:>6} {'yes' if causal else 'no':>6}  {name:<14}"
            call = functools.partial(attention, *(sdpa_qkv if name == "sdpa" else (q, k, v)), causal)
            try:
                err = max_error(call(), ref)
                ms = do_bench(call, warmup=50, rep=500, return_mode="median")
            except RuntimeError as e:  # a failed TORCH_CHECK, an unsupported dtype, out of memory, ...
                torch.cuda.empty_cache()
                print(f"{row} {first_line(e)}")
                continue
            if name == "sdpa":
                sdpa_ms = ms
                sdpa_err = err if q.dtype.itemsize > 1 else None  # fp8: a speed yardstick, not an error limit
            percent = f"{100 * sdpa_ms / ms:.1f}%" if sdpa_ms else "-"
            flag = "  <- run --check" if name != "sdpa" and err > error_limit(sdpa_err, args.atol) else ""
            print(f"{row} {ms:>10.3f} {flops / ms / 1e9:>7.2f} {percent:>10} {err:>16.1e}{flag}")
        if len(kernels) > 1:
            print()
    print(f"at end: {gpu_status()}")


def run_profile(args, shapes, kernels: dict[str, Attention]) -> None:
    """Warm up outside the capture range, then run --iters calls per shape and kernel inside it,
    one NVTX range each."""
    calls = []
    for seq, causal in shapes:
        q, k, v = make_inputs(args.batch, args.heads, seq, args.dim, DTYPES[args.dtype])
        sdpa_qkv = sdpa_inputs(q, k, v)
        for name, attention in kernels.items():
            call = functools.partial(attention, *(sdpa_qkv if name == "sdpa" else (q, k, v)), causal)
            for _ in range(args.warmup):
                call()
            label = f"{name} B={args.batch} H={args.heads} N={seq} d={args.dim} causal={int(causal)}"
            calls.append((label, call))
    torch.cuda.synchronize()

    torch.cuda.profiler.start()
    for label, call in calls:
        for _ in range(args.iters):
            with torch.cuda.nvtx.range(label):
                call()
    torch.cuda.synchronize()
    torch.cuda.profiler.stop()
    print(f"profiled {len(shapes)} shape(s) x {args.iters} call(s) of {', '.join(kernels)}")


def run_check(args, shapes, kernels: dict[str, Attention]) -> bool:
    """One call per shape and kernel against the fp32 reference. Returns True if every custom kernel passes.

    The limit is the test_flash.py rule (2x SDPA's error) when SDPA ran on the same inputs, otherwise --atol
    (always for fp8: SDPA runs on an fp16 copy, and fp8 tensor cores accumulate less precisely).
    """
    all_ok = True
    for seq, causal in shapes:
        q, k, v = make_inputs(args.batch, args.heads, seq, args.dim, DTYPES[args.dtype])
        ref = reference(q, k, v, causal)
        fp8 = q.dtype.itemsize == 1
        sdpa_err = None
        for name, attention in kernels.items():
            row = f"N={seq:<6} causal={int(causal)}  {name:<14}"
            try:
                out = attention(*(sdpa_inputs(q, k, v) if name == "sdpa" else (q, k, v)), causal)
            except RuntimeError as e:
                torch.cuda.empty_cache()
                if name == "sdpa":  # not your kernel's fault; the limit falls back to --atol
                    print(f"      {row} not run: {first_line(e)}")
                else:
                    print(f"FAIL  {row} {first_line(e)}")
                    all_ok = False
                continue
            err = max_error(out, ref)
            if name == "sdpa":
                sdpa_err = None if fp8 else err
                print(f"      {row} max error {err:.2e}  ({'fp16 copy, not a limit for fp8' if fp8 else 'yardstick'})")
                continue
            limit = error_limit(sdpa_err, args.atol)
            ok = bool(torch.isfinite(out).all()) and err <= limit
            all_ok &= ok
            source = "2x SDPA" if sdpa_err is not None else "--atol"
            print(f"{'PASS' if ok else 'FAIL'}  {row} max error {err:.2e}  (limit {limit:.2e}, {source})")
    return all_ok


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--version", nargs="+", default=[], metavar="VERSION",
                        help=f"your kernels from csrc/: {', '.join(versions())} (none: SDPA alone)")
    parser.add_argument("--sdpa", action=argparse.BooleanOptionalAction, default=True,
                        help="also run PyTorch's FlashAttention; --no-sdpa runs your kernels only")
    parser.add_argument("--dtype", choices=DTYPES,
                        help="type of q, k and v (default: the only type the versions take, e.g. fp8_e4m3 for "
                             "v8_unified; otherwise fp16)")
    parser.add_argument("--batch", type=int, help="default 1 (decode: 8)")
    parser.add_argument("--heads", type=int, help="query heads (default 16; decode: 32)")
    parser.add_argument("--dim", type=int, default=128)
    parser.add_argument("--seq", type=int, nargs="+", help=f"sequence lengths (timing default {SWEEP}, else 4096)")
    parser.add_argument("--causal", type=int, nargs="+", choices=[0, 1],
                        help="0, 1 or both (timing default: 0 1, else 0)")
    parser.add_argument("--atol", type=float, default=FP8_ATOL,
                        help="error limit for fp8 inputs or when SDPA doesn't run (otherwise 2x SDPA's error)")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--profile", action="store_true", help="capture-range mode for nsys / ncu")
    mode.add_argument("--check", action="store_true", help="run once per shape and compare to fp32")
    parser.add_argument("--warmup", type=int, default=3, help="--profile: calls before the capture starts")
    parser.add_argument("--iters", type=int, default=5, help="--profile: captured calls per shape and kernel")
    decode = parser.add_argument_group("decode (v8)")
    decode.add_argument("--decode", action="store_true", help="time decode() on a paged KV cache instead")
    decode.add_argument("--kv-heads", type=int, default=8, help="KV heads (Hq must be a multiple)")
    decode.add_argument("--page-size", type=int, default=16, help="tokens per page (SGLang's default is 1)")
    decode.add_argument("--splits", type=int, default=0, help="split-KV chunks (0: the kernel's heuristic)")
    args = parser.parse_args()
    args.batch = args.batch or (8 if args.decode else 1)
    args.heads = args.heads or (32 if args.decode else 16)

    unknown = [v for v in args.version if v not in versions()]
    if unknown:
        parser.error(f"unknown version(s) {unknown}; available: {versions()}. "
                     "SDPA isn't a version: it runs by default, and --no-sdpa turns it off")
    if not args.version and not args.sdpa:
        parser.error("nothing to run: give --version, or drop --no-sdpa")
    if args.dtype is None:
        # The only type all chosen versions take (v8_unified: fp8_e4m3), else fp16. A version given another type
        # prints its error in its row.
        declared = {input_dtype(v) for v in args.version}
        args.dtype = declared.pop() if len(declared) == 1 and None not in declared else "fp16"
    if args.decode:
        ok = run_decode(args, args.version)
        sys.exit(0 if ok or not args.check else 1)

    timing = not (args.profile or args.check)
    seqs = args.seq or (SWEEP if timing else [4096])
    masks = args.causal if args.causal is not None else ([0, 1] if timing else [0])
    shapes = [(seq, bool(c)) for seq in seqs for c in masks]
    kernels = select_kernels(args.version, args.sdpa)

    if args.profile:
        run_profile(args, shapes, kernels)
    elif args.check:
        sys.exit(0 if run_check(args, shapes, kernels) else 1)
    else:
        run_timing(args, shapes, kernels)


if __name__ == "__main__":
    main()
