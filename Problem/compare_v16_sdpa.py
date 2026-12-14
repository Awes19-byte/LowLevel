"""Compare v16_ppend with PyTorch's FlashAttention-2 (SDPA) over many shapes: loss, floor and timings.

    python Problem/compare_v16_sdpa.py                         default suite: 13 shapes x both masks
    python Problem/compare_v16_sdpa.py --quick                 4 shapes x both masks
    python Problem/compare_v16_sdpa.py --shapes 1,16,16,4096,128 2,32,8,4096,128 --causal 0
    python Problem/compare_v16_sdpa.py --csv Problem/profiles/v16_vs_sdpa.csv
    python Problem/compare_v16_sdpa.py --skip timing           the loss only (no timing, no floor)
    python Problem/compare_v16_sdpa.py --version v15_acclost   another of your versions in v16's place

A shape is B,Hq,Hkv,N,d: q is [B, Hq, N, d]; k and v are [B, Hkv, N, d] (Hkv < Hq: grouped-query attention).

Inputs: one draw per shape (both masks use it): randn in fp32, rounded to fp16 (x16). v16 takes x16 rounded to fp8
e4m3 (x8). SDPA takes x16: what you would run without fp8.

1. Timings (bench.py's method, paired). Each shape and mask is timed in --rounds rounds. In a round both kernels are
   timed back to back with triton's do_bench (median call time over --rep ms, L2 flushed before every call). The
   order flips every round so that clock drift doesn't favour one kernel.
     ms       median over the rounds, [min..max] across them
     speed    SDPA ms / v16 ms within each round, median [min..max]. Above 1: v16 is faster
     TFLOPS   useful FLOPs (below) / ms, the same count for both kernels
     MHz      SM clock, mean of NVML samples (every 10 ms) taken while that kernel was being timed

2. Floor: the shortest time the kernel's tensor cores could take if they did only the mma that the mask requires, at
   full rate, at the clock measured during that kernel's timing.
     useful FLOPs  2 d per (query row, visible key) for Q K^T and as much again for P V: 4 d x pairs x B x Hq, with
                   pairs = N^2 per head (no mask) or N(N+1)/2 (causal; bench.py's N^2/2 differs by 1/N)
     tensor rates, FLOP per clock per SM, dense, Ada GeForce: the Ada whitepaper's RTX 4090 peaks divided by its
     128 SMs x 2.52 GHz:
         fp8 in,  fp16 accumulator   660.6 TFLOPS -> 2048   v16's Q K^T and fp8 P V (QMMA.F16)
         fp16 in, fp16 accumulator   330.3 TFLOPS -> 1024   v16's fp16 P V (HMMA.F16)
         fp16 in, fp32 accumulator   165.2 TFLOPS ->  512   SDPA (FlashAttention-2 accumulates in fp32)
     v16's P V path, mirrored from v16_ppend.cu: a 64-row query tile (rows are token x G + head in group, G = Hq/Hkv)
     takes fp8 P V when its first row sees at least FP8_PV_MIN_KEYS keys (2560); even then the first key tile of each
     split (64 keys for d=128, 128 for d=64) stays fp16. The split count is v16's choose_splits; the suite never
     splits. Q K^T is always fp8.
     cycles/SM    sum over paths of FLOPs / rate / SMs
     floor ms     cycles/SM / clock
     % floor      floor / measured time in each round, median. 100% would mean the tensor cores do useful mma the
                  whole time; masked halves of diagonal tiles, softmax, loads and tails make up the gap.
   Check of the model against ncu counters (v16, N=4096, d=128, 16 heads, no mask): it predicts
   136,365,211,648 fp8 ops and 1,073,741,824 fp16 ops; ncu counted exactly these (sm__ops_path_tensor_src_fp8 and
   _src_fp16_dst_fp16).

3. Loss. Reference: softmax(Q K^T / sqrt(d)) V in fp32 (TF32 off), one head and a block of query rows at a time.
     max = max |o - ref|, mean = mean |o - ref|, rel = ||o - ref||_2 / ||ref||_2, over every element of the checked
     heads (all heads, or --err-heads of them spread evenly over B x Hq).
   (a) Kernel error. Both kernels get the same values, x8 (SDPA gets x8 widened to fp16, which is exact), and are
       compared with the reference of x8. This is bench.py's error. v16 passes if its max <= FP8_ATOL = 1e-2, its
       output is finite, and no row failed its overflow check ("ovf", counted by forward_with_stats).
       "fp16 P·V" is v16 with fp8 P V off (forward_with_stats(..., fp8_pv_min_keys=2**31-1)); the gap to "v16" is
       what rounding P and V to e4m3 costs.
   (b) End-to-end loss. v16 runs on x8 and SDPA on x16, both compared with the reference of x16. This adds the
       rounding of q, k and v to fp8, so it is what you lose by running v16 instead of SDPA on the same fp16 data.
       "ratio" = v16 rel / SDPA rel.
"""

import argparse
import csv
import ctypes
import functools
import math
import statistics
import threading
import time
from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel
from triton.testing import do_bench

from bench import DTYPES, FP8_ATOL, first_line, input_dtype, wake_gpu
from build import build, versions

# Tensor-core rates of Ada GeForce (sm_89), FLOP per clock per SM, dense: the Ada whitepaper's RTX 4090 peaks divided by
# 128 SMs x 2.52 GHz. 660.6e12 / (128 x 2.52e9) = 2048; 330.3e12 / ... = 1024; 165.2e12 / ... = 512.
RATE_FP8_F16ACC = 2048  # QMMA, fp8 in, fp16 accumulator: v16's Q K^T and fp8 P V
RATE_F16_F16ACC = 1024  # HMMA, fp16 in, fp16 accumulator: v16's fp16 P V
RATE_F16_F32ACC = 512   # HMMA, fp16 in, fp32 accumulator: SDPA (GeForce runs it at half the fp16-accumulate rate)

# v16_ppend.cu's prefill tiles (Tiles / Cfg / run()), for the floor of its P V paths.
V16_BLOCK_M = 64                 # query rows per warp-group tile: 4 warps x 16 rows
V16_BLOCK_N = {128: 64, 64: 128}  # keys per tile: Prefill128 (and Prefill128Causal), Prefill64
V16_MAX_SPLITS = 64              # kMaxSplits
V16_SLOTS_PER_SM = 2             # kMinBlocks (1: 255 registers x 256 threads fill the register file) x kGroups (2)
NO_FP8_PV = 2**31 - 1            # fp8_pv_min_keys that no row reaches: fp8 P V off


@dataclass(frozen=True)
class Shape:
    batch: int
    q_heads: int
    kv_heads: int
    seq: int
    dim: int

    @classmethod
    def parse(cls, text: str) -> "Shape":
        try:
            b, hq, hkv, n, d = (int(x) for x in text.split(","))
        except ValueError:
            raise argparse.ArgumentTypeError(f"{text!r}: expected B,Hq,Hkv,N,d (five integers)") from None
        if min(b, hq, hkv, n) < 1 or hq % hkv or d not in (64, 128):
            raise argparse.ArgumentTypeError(f"{text!r}: need positive sizes, Hq a multiple of Hkv, d 64 or 128")
        return cls(b, hq, hkv, n, d)

    @property
    def group(self) -> int:
        return self.q_heads // self.kv_heads

    def __str__(self) -> str:
        return f"B={self.batch} H={self.q_heads}/{self.kv_heads} N={self.seq} d={self.dim}"


SUITE = [
    # bench.py's sweep (B=1, 16 heads of 128), up to 16384 tokens
    Shape(1, 16, 16, 1024, 128), Shape(1, 16, 16, 2048, 128), Shape(1, 16, 16, 4096, 128),
    Shape(1, 16, 16, 8192, 128), Shape(1, 16, 16, 16384, 128),
    # more sequences per call
    Shape(4, 16, 16, 2048, 128), Shape(8, 16, 16, 1024, 128), Shape(2, 16, 16, 8192, 128),
    # model head layouts
    Shape(1, 32, 32, 4096, 128),  # 32 heads of 128 (Llama-2-7B)
    Shape(1, 32, 8, 8192, 128),   # grouped-query: 32 query heads share 8 KV heads (Llama-3-8B)
    Shape(2, 64, 8, 4096, 128),   # 64 query heads, 8 KV heads (Llama-3-70B layout)
    # head dimension 64
    Shape(4, 12, 12, 2048, 64),   # 12 heads of 64 (GPT-2 small, BERT-base)
    Shape(1, 16, 16, 8192, 64),
]
QUICK = [Shape(1, 16, 16, 1024, 128), Shape(1, 16, 16, 4096, 128), Shape(1, 32, 8, 4096, 128),
         Shape(4, 12, 12, 2048, 64)]


# ------------------------------------------------------------------ inputs and the two kernels


def make_inputs(shape: Shape, kernel_dtype: torch.dtype, seed: int):
    """(x16, xk): q, k, v drawn as randn rounded to fp16, and the same rounded to the custom kernel's input type."""
    gen = torch.Generator(device="cuda").manual_seed(seed)

    def draw(heads: int) -> torch.Tensor:
        size = (shape.batch, heads, shape.seq, shape.dim)
        return torch.randn(size, device="cuda", generator=gen).half()

    x16 = (draw(shape.q_heads), draw(shape.kv_heads), draw(shape.kv_heads))
    xk = x16 if kernel_dtype == torch.float16 else tuple(t.to(kernel_dtype) for t in x16)
    return x16, xk


def sdpa_call(q, k, v, causal: bool):
    """(call, note): PyTorch's FlashAttention-2 forward on these tensors, nothing else. Grouped-query shapes use
    enable_gqa; if the flash kernel refuses it, K and V are repeated to Hq heads here, once, outside the timing."""
    group = q.shape[1] // k.shape[1]

    def call(k=k, v=v, gqa=group > 1):
        with sdpa_kernel(SDPBackend.FLASH_ATTENTION):
            return F.scaled_dot_product_attention(q, k, v, is_causal=causal, enable_gqa=gqa)

    if group == 1:
        return call, ""
    try:
        call()
        return call, "enable_gqa"
    except RuntimeError:
        k_rep, v_rep = (t.repeat_interleave(group, dim=1) for t in (k, v))
        return functools.partial(call, k=k_rep, v=v_rep, gqa=False), "K/V repeated"


# ------------------------------------------------------------------ floor


def visible_pairs(n: int, causal: bool) -> int:
    """(query, key) pairs one head computes: every key, or keys up to the query's own position."""
    return n * (n + 1) // 2 if causal else n * n


def useful_flops(shape: Shape, causal: bool) -> int:
    """2 d FLOPs per pair for Q K^T and 2 d for P V."""
    return 4 * shape.dim * visible_pairs(shape.seq, causal) * shape.batch * shape.q_heads


def ceil_div(a: int, b: int) -> int:
    return -(-a // b)


def v16_splits(blocks: int, slots: int, key_tiles: int) -> int:
    """v16's choose_splits (FlashAttention-2's split heuristic), for the shapes too small to fill the GPU."""
    if blocks >= 0.8 * slots:
        return 1
    max_splits = min(V16_MAX_SPLITS, slots, max(key_tiles, 1))
    efficiency = {}
    for s in range(1, max_splits + 1):
        if s == 1 or ceil_div(key_tiles, s) != ceil_div(key_tiles, s - 1):
            waves = blocks * s / slots
            efficiency[s] = waves / math.ceil(waves)
    best = max(efficiency.values())
    return next(s for s, e in efficiency.items() if e >= 0.85 * best)


def v16_flops(shape: Shape, causal: bool, min_keys: int, sms: int) -> tuple[dict[int, int], int]:
    """({rate: useful FLOPs at that rate}, splits) for v16, from its tile rules (top of this file, section 2)."""
    n, g, d = shape.seq, shape.group, shape.dim
    block_n = V16_BLOCK_N[d]
    rows = torch.arange(n * g, dtype=torch.int64)  # one (batch, KV head): row = token x G + head in group
    token = rows // g
    keys = token + 1 if causal else torch.full_like(rows, n)  # keys each row sees
    tile_first_token = (rows // V16_BLOCK_M * V16_BLOCK_M) // g
    tile_min_keys = (tile_first_token + 1).clamp(max=n) if causal else torch.full_like(rows, n)
    fp8_pv = tile_min_keys >= min_keys if min_keys > 0 else torch.zeros_like(rows, dtype=torch.bool)
    q_tiles = ceil_div(n * g, V16_BLOCK_M)
    splits = min(v16_splits(q_tiles * shape.batch * shape.kv_heads, sms * V16_SLOTS_PER_SM, ceil_div(n, block_n)),
                 V16_MAX_SPLITS)
    per_split = ceil_div(ceil_div(n, splits), block_n) * block_n  # keys per split, whole tiles (run() in v16)
    first_tile_keys = torch.zeros_like(rows)  # keys of each row in the first key tile of each split
    for s in range(splits):
        begin = s * per_split
        first_tile_keys += (torch.minimum(keys, torch.full_like(keys, begin + block_n)) - begin).clamp(min=0)
    pairs = int(keys.sum())
    pv16_pairs = int(torch.where(fp8_pv, first_tile_keys, keys).sum())
    heads = shape.batch * shape.kv_heads
    fp8 = 2 * d * (pairs + pairs - pv16_pairs) * heads  # all of Q K^T, and P V past the fp16 part
    fp16 = 2 * d * pv16_pairs * heads
    assert fp8 + fp16 == useful_flops(shape, causal)
    return {RATE_FP8_F16ACC: fp8, RATE_F16_F16ACC: fp16}, splits


def cycles_per_sm(flops_by_rate: dict[int, int], sms: int) -> float:
    return sum(flops / rate for rate, flops in flops_by_rate.items()) / sms


# ------------------------------------------------------------------ clock


class ClockSampler:
    """SM clock (MHz), board power (W) and temperature (C), sampled every 10 ms through NVML (the library behind
    nvidia-smi), in a background thread. ok is False when NVML can't be loaded; the floor is then not computed."""

    def __init__(self, period_s: float = 0.01):
        self.samples: list[tuple[float, int, float, int]] = []  # (time.perf_counter(), MHz, W, C)
        self.ok = False
        try:
            self.nvml = ctypes.CDLL("libnvidia-ml.so.1")
        except OSError:
            return
        if self.nvml.nvmlInit_v2() != 0:
            return
        self.handle = ctypes.c_void_p()
        props = torch.cuda.get_device_properties(torch.cuda.current_device())
        bus_id = f"{props.pci_domain_id:08x}:{props.pci_bus_id:02x}:{props.pci_device_id:02x}.0".encode()
        if (self.nvml.nvmlDeviceGetHandleByPciBusId_v2(ctypes.c_char_p(bus_id), ctypes.byref(self.handle)) != 0
                and self.nvml.nvmlDeviceGetHandleByIndex_v2(0, ctypes.byref(self.handle)) != 0):
            return
        if self._sample() is None:
            return
        self.ok = True
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, args=(period_s,), daemon=True)
        self._thread.start()

    def _sample(self):
        mhz, mw, celsius = ctypes.c_uint(), ctypes.c_uint(), ctypes.c_uint()
        if self.nvml.nvmlDeviceGetClockInfo(self.handle, 1, ctypes.byref(mhz)) != 0:  # 1: NVML_CLOCK_SM
            return None
        self.nvml.nvmlDeviceGetPowerUsage(self.handle, ctypes.byref(mw))
        self.nvml.nvmlDeviceGetTemperature(self.handle, 0, ctypes.byref(celsius))  # 0: NVML_TEMPERATURE_GPU
        return time.perf_counter(), mhz.value, mw.value / 1000, celsius.value

    def _run(self, period_s: float) -> None:
        while not self._stop.is_set():
            sample = self._sample()
            if sample is not None:
                self.samples.append(sample)
            self._stop.wait(period_s)

    def window(self, t0: float, t1: float) -> tuple[float, float, float] | None:
        """Mean (MHz, W, C) of the samples taken between t0 and t1."""
        inside = [s for s in list(self.samples) if t0 <= s[0] <= t1]
        if not inside:
            return None
        return tuple(statistics.fmean(s[i] for s in inside) for i in (1, 2, 3))

    def close(self) -> None:
        if self.ok:
            self._stop.set()
            self._thread.join()
            self.nvml.nvmlShutdown()


# ------------------------------------------------------------------ loss


@dataclass
class Err:
    """max |o - ref|, sums for the mean and the relative L2 error, and non-finite outputs, over the checked elements."""
    max_abs: float = 0.0
    sum_abs: float = 0.0
    sum_sq: float = 0.0
    ref_sq: float = 0.0
    count: int = 0
    nonfinite: int = 0

    def add(self, out: torch.Tensor, ref: torch.Tensor) -> None:
        out = out.float()
        finite = torch.isfinite(out)
        diff = torch.where(finite, (out - ref).abs(), torch.full_like(ref, math.inf))
        f64 = torch.float64
        mx, s_abs, s_sq, r_sq, bad = torch.stack([
            diff.max().double(), diff.sum(dtype=f64), diff.square().sum(dtype=f64), ref.square().sum(dtype=f64),
            (~finite).sum().double()]).tolist()  # one synchronization
        self.max_abs = max(self.max_abs, mx)
        self.sum_abs += s_abs
        self.sum_sq += s_sq
        self.ref_sq += r_sq
        self.count += diff.numel()
        self.nonfinite += int(bad)

    @property
    def mean_abs(self) -> float:
        return self.sum_abs / max(self.count, 1)

    @property
    def rel_l2(self) -> float:
        return math.sqrt(self.sum_sq / self.ref_sq) if self.ref_sq > 0 else math.nan


def checked_heads(shape: Shape, limit: int) -> list[tuple[int, int]]:
    """(b, h) pairs whose error is measured: all of them, or `limit` spread evenly (first and last included)."""
    total = shape.batch * shape.q_heads
    if limit <= 0 or limit >= total:
        picks = range(total)
    else:
        picks = sorted({round(i * (total - 1) / max(limit - 1, 1)) for i in range(limit)})
    return [divmod(i, shape.q_heads) for i in picks]


def errors_vs_reference(q, k, v, causal: bool, outputs: dict[str, torch.Tensor],
                        heads: list[tuple[int, int]]) -> dict[str, Err]:
    """Each output against softmax(Q K^T / sqrt(d)) V in fp32, computed once for all outputs, one head and a block of
    query rows at a time (S and P stay below 2 x 256 MiB)."""
    n, d = q.shape[2], q.shape[3]
    group = q.shape[1] // k.shape[1]
    rows_per_block = max(16, min(n, (1 << 26) // n))
    positions = torch.arange(n, device=q.device)
    stats = {name: Err() for name in outputs}
    for b, h in heads:
        kf, vf = k[b, h // group].float(), v[b, h // group].float()
        for r0 in range(0, n, rows_per_block):
            r1 = min(n, r0 + rows_per_block)
            s = (q[b, h, r0:r1].float() @ kf.T) * d ** -0.5
            if causal:
                s.masked_fill_(positions[None, :] > positions[r0:r1, None], float("-inf"))
            ref = torch.softmax(s, dim=-1) @ vf
            del s
            for name, out in outputs.items():
                stats[name].add(out[b, h, r0:r1], ref)
    return stats


def measure_loss(mod, shape: Shape, causal: bool, x16, xk, sdpa_fn, err_heads: int, e2e: bool) -> dict:
    rec = {}
    fp8 = xk[0].dtype.itemsize == 1
    heads = checked_heads(shape, err_heads)
    rec["heads_checked"] = len(heads)
    out = mod.forward(*xk, causal)
    same = {"custom": out}
    if hasattr(mod, "forward_with_stats"):
        _, stats = mod.forward_with_stats(*xk, causal)
        rec["ovf_rows"] = int(stats[1].item())
        if hasattr(mod, "FP8_PV_MIN_KEYS"):
            same["fp16pv"] = mod.forward_with_stats(*xk, causal, skip=False, fp8_pv_min_keys=NO_FP8_PV)[0]
    same["sdpa"] = (sdpa_call(*(t.half() for t in xk), causal)[0] if fp8 else sdpa_fn)()
    for name, err in errors_vs_reference(*xk, causal, same, heads).items():
        rec[f"{name}_max"], rec[f"{name}_mean"], rec[f"{name}_rel"] = err.max_abs, err.mean_abs, err.rel_l2
        rec[f"{name}_nonfinite"] = err.nonfinite
    limit = FP8_ATOL if fp8 else 2 * rec["sdpa_max"] + 1e-5  # bench.py's limits
    rec["limit"] = limit
    rec["pass"] = rec["custom_nonfinite"] == 0 and rec["custom_max"] <= limit and rec.get("ovf_rows", 0) == 0
    del same
    if fp8 and e2e:
        for name, err in errors_vs_reference(*x16, causal, {"custom": out, "sdpa": sdpa_fn()}, heads).items():
            rec[f"e2e_{name}_max"], rec[f"e2e_{name}_rel"] = err.max_abs, err.rel_l2
        rec["e2e_ratio"] = rec["e2e_custom_rel"] / rec["e2e_sdpa_rel"]
    return rec


# ------------------------------------------------------------------ timing and floor


def measure_timing(calls: dict, floors: dict, rounds: int, warmup: int, rep: int, sampler: ClockSampler) -> dict:
    """Paired rounds (order flipped every round). floors: {name: cycles per SM, or None}."""
    names = list(calls)
    ms = {name: [] for name in names}
    clock = {name: [] for name in names}  # (MHz, W, C) per round, or None
    for r in range(rounds):
        for name in names if r % 2 == 0 else names[::-1]:
            t0 = time.perf_counter()
            ms[name].append(do_bench(calls[name], warmup=warmup, rep=rep, return_mode="median"))
            clock[name].append(sampler.window(t0, time.perf_counter()) if sampler.ok else None)
    rec = {}
    for name in names:
        rec[f"{name}_ms"] = statistics.median(ms[name])
        rec[f"{name}_ms_min"], rec[f"{name}_ms_max"] = min(ms[name]), max(ms[name])
        measured = [c for c in clock[name] if c is not None]
        if measured:
            rec[f"{name}_mhz"], rec[f"{name}_watts"], rec[f"{name}_celsius"] = (
                statistics.fmean(c[i] for c in measured) for i in range(3))
        cycles = floors.get(name)
        if cycles is not None and measured:
            rec[f"{name}_floor_ms"] = cycles / (rec[f"{name}_mhz"] * 1e3)
            rec[f"{name}_pct_floor"] = statistics.median(
                100 * cycles / (c[0] * 1e3) / t for t, c in zip(ms[name], clock[name]) if c is not None)
    speeds = [s / c for s, c in zip(ms["sdpa"], ms["custom"])]
    rec["speed"], rec["speed_min"], rec["speed_max"] = statistics.median(speeds), min(speeds), max(speeds)
    return rec


# ------------------------------------------------------------------ output


CSV_FIELDS = [
    "shape", "B", "Hq", "Hkv", "N", "d", "causal", "error", "sdpa_note", "useful_gflop",
    "custom_fp8_gflop", "custom_fp16_gflop", "custom_splits", "custom_floor_kcycles", "sdpa_floor_kcycles",
    "sdpa_ms", "sdpa_ms_min", "sdpa_ms_max", "custom_ms", "custom_ms_min", "custom_ms_max",
    "speed", "speed_min", "speed_max", "sdpa_tflops", "custom_tflops",
    "sdpa_mhz", "sdpa_watts", "sdpa_celsius", "custom_mhz", "custom_watts", "custom_celsius",
    "sdpa_floor_ms", "sdpa_pct_floor", "custom_floor_ms", "custom_pct_floor",
    "heads_checked", "custom_max", "custom_mean", "custom_rel", "custom_nonfinite", "fp16pv_max", "fp16pv_mean",
    "fp16pv_rel", "fp16pv_nonfinite", "sdpa_max", "sdpa_mean", "sdpa_rel", "sdpa_nonfinite", "ovf_rows", "limit",
    "pass", "e2e_custom_max", "e2e_custom_rel", "e2e_sdpa_max", "e2e_sdpa_rel", "e2e_ratio",
]


def write_csv(path: str, records: list[dict]) -> None:
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=CSV_FIELDS, restval="", extrasaction="ignore")
        writer.writeheader()
        writer.writerows(records)


def fmt(value, spec: str) -> str:
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return "-"
    return format(value, spec)


def span(rec: dict, key: str, spec: str, suffix: str = "") -> str:
    """'median [min..max]'"""
    if rec.get(key) is None:
        return "-"
    return (f"{fmt(rec[key], spec)}{suffix} [{fmt(rec[key + '_min'], spec)}..{fmt(rec[key + '_max'], spec)}]")


def print_table(title: str, headers: list[str], rows: list[list[str]]) -> None:
    if not rows:
        return
    widths = [max(len(h), *(len(r[i]) for r in rows)) for i, h in enumerate(headers)]
    line = lambda cells: "  ".join(  # noqa: E731
        c.ljust(w) if i < 2 else c.rjust(w) for i, (c, w) in enumerate(zip(cells, widths)))
    print(f"\n{title}\n{line(headers)}")
    for r in rows:
        print(line(r))


def report(records: list[dict], label: str) -> None:
    mask = lambda r: "causal" if r["causal"] else "none"  # noqa: E731
    timed = [r for r in records if "speed" in r]
    print_table(
        "Timings and floor (ms: median [min..max] of the rounds; speed = SDPA ms / " + label + " ms; % floor = floor / ms)",
        ["shape", "mask", "SDPA ms", f"{label} ms", "speed", "SDPA TFLOPS", f"{label} TFLOPS",
         "SDPA floor", "% floor", f"{label} floor", "% floor", "MHz SDPA/" + label],
        [[r["shape"], mask(r), span(r, "sdpa_ms", ".3f"), span(r, "custom_ms", ".3f"),
          span(r, "speed", ".2f", "x"), fmt(r.get("sdpa_tflops"), ".1f"), fmt(r.get("custom_tflops"), ".1f"),
          fmt(r.get("sdpa_floor_ms"), ".3f"), fmt(r.get("sdpa_pct_floor"), ".1f"),
          fmt(r.get("custom_floor_ms"), ".3f"), fmt(r.get("custom_pct_floor"), ".1f"),
          f"{fmt(r.get('sdpa_mhz'), '.0f')}/{fmt(r.get('custom_mhz'), '.0f')}"] for r in timed])
    print_table(
        "Floor derivation (cycles/SM = sum of GFLOP / rate / SMs; floor ms = cycles/SM / MHz, MHz as above)",
        ["shape", "mask", "useful GFLOP", f"{label} fp8 GFLOP @{RATE_FP8_F16ACC}",
         f"{label} fp16 GFLOP @{RATE_F16_F16ACC}", "splits", f"{label} kcycles/SM",
         f"SDPA GFLOP @{RATE_F16_F32ACC}", "SDPA kcycles/SM"],
        [[r["shape"], mask(r), fmt(r["useful_gflop"], ".2f"), fmt(r.get("custom_fp8_gflop"), ".2f"),
          fmt(r.get("custom_fp16_gflop"), ".3f"), str(r.get("custom_splits", "-")),
          fmt(r.get("custom_floor_kcycles"), ".1f"), fmt(r["useful_gflop"], ".2f"),
          fmt(r.get("sdpa_floor_kcycles"), ".1f")] for r in records if "useful_gflop" in r])
    lossy = [r for r in records if "custom_max" in r]
    print_table(
        "Kernel error: both on the same fp8 values, vs fp32 (max | mean | rel L2); ovf = rows failing the overflow check",
        ["shape", "mask", f"{label} max", "mean", "rel", "fp16 P·V max", "rel", "SDPA max", "mean", "rel", "ovf",
         "limit", "pass"],
        [[r["shape"], mask(r), fmt(r["custom_max"], ".2e"), fmt(r["custom_mean"], ".2e"), fmt(r["custom_rel"], ".2e"),
          fmt(r.get("fp16pv_max"), ".2e"), fmt(r.get("fp16pv_rel"), ".2e"), fmt(r["sdpa_max"], ".2e"),
          fmt(r["sdpa_mean"], ".2e"), fmt(r["sdpa_rel"], ".2e"), str(r.get("ovf_rows", "-")),
          fmt(r["limit"], ".0e"), "PASS" if r["pass"] else "FAIL"] for r in lossy])
    print_table(
        f"End-to-end loss: {label} on fp8-rounded data, SDPA on the fp16 data, both vs fp32 of the fp16 data",
        ["shape", "mask", f"{label} max", f"{label} rel", "SDPA max", "SDPA rel", "ratio of rel"],
        [[r["shape"], mask(r), fmt(r["e2e_custom_max"], ".2e"), fmt(r["e2e_custom_rel"], ".2e"),
          fmt(r["e2e_sdpa_max"], ".2e"), fmt(r["e2e_sdpa_rel"], ".2e"), fmt(r["e2e_ratio"], ".1f")]
         for r in lossy if "e2e_ratio" in r])
    failed = [r for r in records if r.get("error")]
    for r in failed:
        print(f"\n{r['shape']} {mask(r)}: {r['error']}")

    print("\nSummary")
    if timed:
        def geomean(rs):
            return math.exp(statistics.fmean(math.log(r["speed"]) for r in rs)) if rs else math.nan
        for name, rs in (("all", timed), ("no mask", [r for r in timed if not r["causal"]]),
                         ("causal", [r for r in timed if r["causal"]])):
            if rs:
                faster = sum(r["speed"] > 1 for r in rs)
                print(f"  speed (SDPA / {label}), geometric mean, {name:<8} {geomean(rs):.2f}x   "
                      f"({label} faster on {faster} of {len(rs)})")
        for key, name in (("sdpa_pct_floor", "SDPA"), ("custom_pct_floor", label)):
            vals = [r[key] for r in timed if r.get(key) is not None]
            if vals:
                print(f"  % of floor, {name:<5} median {statistics.median(vals):.1f}%  [{min(vals):.1f}..{max(vals):.1f}]")
    if lossy:
        worst = max(lossy, key=lambda r: r["custom_max"])
        print(f"  worst {label} kernel error {worst['custom_max']:.2e} at {worst['shape']} {mask(worst)} "
              f"(limit {worst['limit']:.0e}); {sum(r['pass'] for r in lossy)} of {len(lossy)} pass")
        ratios = [r["e2e_ratio"] for r in lossy if "e2e_ratio" in r]
        if ratios:
            print(f"  end-to-end rel L2, {label} / SDPA: median {statistics.median(ratios):.1f}x  "
                  f"[{min(ratios):.1f}..{max(ratios):.1f}]")
    if failed:
        print(f"  {len(failed)} shape(s) failed to run (above)")


# ------------------------------------------------------------------ main


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--version", default="v16_ppend", help="your kernel from csrc/ (default v16_ppend)")
    parser.add_argument("--shapes", nargs="+", type=Shape.parse, metavar="B,Hq,Hkv,N,d",
                        help="shapes to run instead of the suite")
    parser.add_argument("--quick", action="store_true", help=f"{len(QUICK)} shapes instead of {len(SUITE)}")
    parser.add_argument("--causal", type=int, nargs="+", choices=[0, 1], default=[0, 1])
    parser.add_argument("--rounds", type=int, default=3, help="paired timing rounds per shape (default 3)")
    parser.add_argument("--rep", type=int, default=300, help="ms of calls per do_bench (default 300)")
    parser.add_argument("--warmup", type=int, default=25, help="ms of warm-up per do_bench (default 25)")
    parser.add_argument("--err-heads", type=int, default=0,
                        help="measure the error on this many (b, h) heads, spread evenly (default 0: all)")
    parser.add_argument("--no-e2e", action="store_true", help="skip the end-to-end loss")
    parser.add_argument("--skip", nargs="+", choices=["timing", "loss"], default=[])
    parser.add_argument("--csv", metavar="PATH", help="also write one row per shape and mask (rewritten as it goes)")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--pause", type=float, default=0.0, help="seconds to rest between shapes (laptop heat)")
    args = parser.parse_args()
    if args.version not in versions():
        parser.error(f"unknown version {args.version!r}; available: {versions()}")
    shapes = args.shapes or (QUICK if args.quick else SUITE)

    torch.backends.cuda.matmul.allow_tf32 = False  # the fp32 reference
    torch.set_float32_matmul_precision("highest")
    mod = build(args.version)
    label = args.version.split("_")[0]
    kernel_dtype = DTYPES[input_dtype(args.version) or "fp16"]
    min_keys = getattr(mod, "FP8_PV_MIN_KEYS", None)  # v15 and v16: the floor model applies
    props = torch.cuda.get_device_properties(torch.cuda.current_device())
    sms = props.multi_processor_count

    sampler = ClockSampler() if "timing" not in args.skip else None
    print(f"{props.name}: {sms} SMs, sm_{props.major}{props.minor} | torch {torch.__version__}")
    print(f"{args.version}: inputs {str(kernel_dtype).removeprefix('torch.')}"
          + (f", fp8 P·V for query tiles whose rows see >= {min_keys} keys" if min_keys is not None else "")
          + f" | SDPA: FlashAttention-2 on fp16")
    if (props.major, props.minor) != (8, 9):
        print("note: the tensor rates of the floor are Ada GeForce's (sm_89); this GPU differs")
    if sampler is not None and not sampler.ok:
        print("note: NVML not available, so no clock samples and no floor in ms (the cycle counts are still shown)")
    if "timing" not in args.skip:
        wake_gpu()

    records = []
    total, done = len(shapes) * len(args.causal), 0
    with torch.no_grad():
        for shape in shapes:
            x16, xk = make_inputs(shape, kernel_dtype, args.seed)
            for causal in map(bool, args.causal):
                done += 1
                rec = {"shape": str(shape), "B": shape.batch, "Hq": shape.q_heads, "Hkv": shape.kv_heads,
                       "N": shape.seq, "d": shape.dim, "causal": int(causal)}
                flops = useful_flops(shape, causal)
                rec["useful_gflop"] = flops / 1e9
                floors = {"sdpa": cycles_per_sm({RATE_F16_F32ACC: flops}, sms), "custom": None}
                rec["sdpa_floor_kcycles"] = floors["sdpa"] / 1e3
                if min_keys is not None:
                    by_rate, splits = v16_flops(shape, causal, min_keys, sms)
                    floors["custom"] = cycles_per_sm(by_rate, sms)
                    rec["custom_fp8_gflop"] = by_rate[RATE_FP8_F16ACC] / 1e9
                    rec["custom_fp16_gflop"] = by_rate[RATE_F16_F16ACC] / 1e9
                    rec["custom_splits"] = splits
                    rec["custom_floor_kcycles"] = floors["custom"] / 1e3
                try:
                    sdpa_fn, rec["sdpa_note"] = sdpa_call(*x16, causal)
                    calls = {"sdpa": sdpa_fn, "custom": functools.partial(mod.forward, *xk, causal)}
                    if "loss" not in args.skip:
                        rec.update(measure_loss(mod, shape, causal, x16, xk, sdpa_fn, args.err_heads,
                                                not args.no_e2e))
                    if "timing" not in args.skip:
                        rec.update(measure_timing(calls, floors, args.rounds, args.warmup, args.rep, sampler))
                        rec["sdpa_tflops"] = flops / rec["sdpa_ms"] / 1e9
                        rec["custom_tflops"] = flops / rec["custom_ms"] / 1e9
                except RuntimeError as e:  # out of memory, an unsupported shape, ...
                    rec["error"] = first_line(e)
                    torch.cuda.empty_cache()
                records.append(rec)
                parts = []
                if "speed" in rec:
                    parts.append(f"SDPA {rec['sdpa_ms']:.3f} ms, {label} {rec['custom_ms']:.3f} ms "
                                 f"({rec['speed']:.2f}x), % floor {fmt(rec.get('sdpa_pct_floor'), '.0f')} / "
                                 f"{fmt(rec.get('custom_pct_floor'), '.0f')}")
                if "custom_max" in rec:
                    parts.append(f"{label} max err {rec['custom_max']:.1e} ({'PASS' if rec['pass'] else 'FAIL'})")
                if rec.get("error"):
                    parts.append(f"error: {rec['error']}")
                print(f"[{done}/{total}] {shape} {'causal' if causal else 'no mask'}: {'; '.join(parts)}", flush=True)
                if args.csv:
                    write_csv(args.csv, records)
                if args.pause:
                    time.sleep(args.pause)
            del x16, xk
            torch.cuda.empty_cache()
    if sampler is not None:
        sampler.close()
    report(records, label)
    if args.csv:
        print(f"\nwrote {args.csv}")


if __name__ == "__main__":
    main()
