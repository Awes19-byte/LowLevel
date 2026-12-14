"""Find the fastest prefill configuration of csrc/v9_updated.cu: loop form, Q in registers or not, rows per warp,
keys per tile, register floor (blocks per SM).

    python Problem/tune_v9.py                         d=128 candidates: build, registers/spills, accuracy, timing
    python Problem/tune_v9.py --build-only            only build + registers/spills + accuracy (no timing)
    python Problem/tune_v9.py --dim 64                the d=64 candidates
    python Problem/tune_v9.py --candidates m2-n32-plain-qsmem-r255 m2-n32-pvbehind-qsmem-r255 --rounds 7

A candidate name is  m<m tiles per warp>-n<keys per tile>-<plain|sahead|pvbehind>-<qreg|qsmem>-r<register floor>
with an optional -acc32 (P V accumulates in fp32, v8's way; the default is change 1's fp16 partial sums).
  m1 / m2       16 / 32 query rows per warp (4 warps: 64 / 128 rows per block)
  plain         one S in registers; sahead: S_{t+1} during the softmax of S_t (v8); pvbehind: P_{t-1} V_{t-1} during it
  qreg / qsmem  Q fragments kept in registers / read from shared memory every tile
  r255/168/128  register floor: 2 / 3 / 4 blocks of 4 warps per SM (if shared memory allows)

Each candidate is a copy of csrc/v9_updated.cu whose Tiles uses the candidate for prefill at --dim (both masks; the
other cases keep the file's own Tiles), built into Problem/build/tune_v9/<name>/. The production file is never
modified. Builds run one at a time (MAX_JOBS=1). Timing is paired: every round times every candidate and v8_unified
back to back in rotated order, and the table reports the speedup over v8_unified within the round (median and
min..max over rounds), so laptop clock drift between rounds cancels out.
"""

import argparse
import importlib.machinery
import importlib.util
import math
import os
import re
import statistics
import subprocess
import sys
import time
from pathlib import Path

os.environ.setdefault("MAX_JOBS", "1")  # one compiler process at a time

import build as problem_build  # noqa: E402  (must come before torch.utils.cpp_extension: sets CUDA_HOME)
import torch  # noqa: E402
from torch.utils import cpp_extension  # noqa: E402
from triton.testing import do_bench  # noqa: E402

from bench import FP8_ATOL, make_inputs, reference  # noqa: E402

PROBLEM = Path(__file__).resolve().parent
SOURCE = PROBLEM / "csrc" / "v9_updated.cu"
TUNE_ROOT = PROBLEM / "build" / "tune_v9"
V8_SO = PROBLEM / "build" / "v8_unified" / "myfa_v8_unified.so"

CANDIDATES = {
    128: [
        "m2-n32-plain-qsmem-r255",     # the file's current d=128 non-causal choice (1.39x v8 in ncu)
        "m2-n64-plain-qsmem-r255",     # 64-key tiles (spilled 24 bytes in the 11:25 build)
        "m2-n32-plain-qreg-r255",      # Q in registers
        "m2-n32-pvbehind-qsmem-r255",  # overlap, lean form
        "m2-n64-pvbehind-qsmem-r255",
        "m2-n32-sahead-qsmem-r255",    # overlap, v8's form (a second fp32 S)
        "m1-n64-sahead-qreg-r255",     # the file's current d=128 causal choice
        "m1-n64-pvbehind-qreg-r255",
        "m1-n64-plain-qreg-r168",      # 3 blocks per SM
        "m1-n64-pvbehind-qsmem-r168",  # 3 blocks per SM
        "m2-n32-plain-qsmem-r168",     # 3 blocks per SM with 32 rows per warp (expect spills)
        "m1-n32-plain-qreg-r128",      # 4 blocks per SM
    ],
    64: [
        "m1-n128-sahead-qreg-r255",    # the file's current d=64 choice
        "m1-n128-pvbehind-qreg-r255",
        "m1-n128-plain-qreg-r255",
        "m1-n64-plain-qreg-r168",
        "m1-n64-pvbehind-qreg-r168",
        "m2-n64-plain-qsmem-r255",
        "m2-n64-pvbehind-qsmem-r255",
        "m2-n128-plain-qsmem-r255",    # FlashAttention-2's d=64 tiles (128 x 128)
    ],
}
LOOPS = {"plain": 0, "sahead": 1, "pvbehind": 2}  # kLoopPlain, kLoopSAhead, kLoopPvBehind in the .cu


def parse(name: str) -> dict:
    m = re.fullmatch(r"m([12])-n(32|64|128)-(plain|sahead|pvbehind)-(qreg|qsmem)-r(\d+)(-acc32)?", name)
    if not m:
        raise SystemExit(f"bad candidate name {name!r} (see --help)")
    return {"m": int(m[1]), "n": int(m[2]), "loop": LOOPS[m[3]], "qreg": m[4] == "qreg", "floor": int(m[5]),
            "acc16": m[6] is None}


def cfg_type(c: dict, dim: int) -> str:
    b = lambda x: "true" if x else "false"  # noqa: E731
    return f"Cfg<{dim}, 4, {c['m']}, {c['n']}, false, {c['floor']}, {c['loop']}, {b(c['qreg'])}, {b(c['acc16'])}>"


def smem_bytes(c: dict, dim: int) -> int:
    """Shared memory per block, as Cfg computes it (+1 KiB the driver reserves, rounded to 128 B)."""
    tile = c["n"] * dim
    v = (2 if c["loop"] == 2 else 1) * tile
    q = 4 * 16 * c["m"] * dim
    flag = tile + max(q, v) if c["qreg"] else tile + v + q
    return math.ceil((flag + 16 + 1024) / 128) * 128


def tuned_source(c: dict, dim: int) -> str:
    """csrc/v9_updated.cu with Tiles renamed TilesDefault and a new Tiles that uses the candidate for prefill at dim."""
    src = SOURCE.read_text()
    head = "template <bool kPaged, int D, bool kCausal>\nstruct Tiles {"
    if src.count(head) != 1:
        raise SystemExit("could not find the Tiles struct in csrc/v9_updated.cu")
    a = src.index(head)
    b = src.index("\n};\n", a) + len("\n};\n")
    default = src[a:b].replace("struct Tiles {", "struct TilesDefault {")
    override = (
        "template <bool kPaged, int D, bool kCausal>\n"
        "struct Tiles {\n"
        f"    using C = std::conditional_t<!kPaged && D == {dim}, {cfg_type(c, dim)},\n"
        "                                 typename TilesDefault<kPaged, D, kCausal>::C>;\n"
        "};\n")
    return src[:a] + default + override + src[b:]


def build_candidate(name: str, dim: int):
    c = parse(name)
    module = "myfa_v9t_" + re.sub(r"\W", "_", f"d{dim}_{name}")
    folder = TUNE_ROOT / module
    folder.mkdir(parents=True, exist_ok=True)
    source = folder / f"{module}.cu"
    text = tuned_source(c, dim)
    if not source.exists() or source.read_text() != text:  # rewrite only on change: ninja then skips the build
        source.write_text(text)
    t0 = time.time()
    mod = cpp_extension.load(name=module, sources=[str(source)], extra_include_paths=[str(PROBLEM / "csrc")],
                             extra_cuda_cflags=problem_build.CUDA_FLAGS, build_directory=str(folder), verbose=False)
    return mod, folder / f"{module}.so", time.time() - t0


def resource_usage(library: Path, c: dict, dim: int) -> tuple[int, int, int]:
    """(registers, stack bytes, local bytes) of the candidate's prefill kernel, from cuobjdump -res-usage."""
    cuobjdump = Path(os.environ.get("CUDA124_BIN", "/usr/local/cuda-12.4/bin")) / "cuobjdump"
    dump = subprocess.run([str(cuobjdump), "-res-usage", str(library)], capture_output=True, text=True).stdout
    dump = subprocess.run(["c++filt"], input=dump, capture_output=True, text=True).stdout
    want = cfg_type(c, dim)
    lines = dump.splitlines()
    for i, line in enumerate(lines):
        if want in line and i + 1 < len(lines):
            fields = dict(item.split(":", 1) for item in lines[i + 1].split() if ":" in item)
            return int(fields["REG"]), int(fields["STACK"]), int(fields["LOCAL"])
    return -1, -1, -1


def load_v8():
    """Problem/build/v8_unified's existing .so, imported directly: nothing is rebuilt."""
    loader = importlib.machinery.ExtensionFileLoader("myfa_v8_unified", str(V8_SO))
    spec = importlib.util.spec_from_file_location("myfa_v8_unified", str(V8_SO), loader=loader)
    mod = importlib.util.module_from_spec(spec)
    loader.exec_module(mod)
    return mod


def max_error(forward, dim: int) -> float:
    """Worst max |out - fp32 reference| over a few shapes (odd lengths, GQA), both masks; inf if NaN/inf."""
    worst = 0.0
    shapes = [(1, 2, 17, dim), (2, 3, 64, dim), (1, 4, 1000, dim), (1, 2, 4096, dim)]
    cases = [(make_inputs(*s, dtype=torch.float8_e4m3fn), 1) for s in shapes]
    gen = torch.Generator(device="cuda").manual_seed(1)
    gqa = tuple(torch.randn(1, h, 1000, dim, device="cuda", generator=gen).to(torch.float8_e4m3fn) for h in (8, 2, 2))
    cases.append((gqa, 4))
    for (q, k, v), group in cases:
        for causal in (False, True):
            out = forward(q, k, v, causal)
            if not torch.isfinite(out).all():
                return math.inf
            ref = reference(q, k.repeat_interleave(group, 1), v.repeat_interleave(group, 1), causal)
            worst = max(worst, (out.float() - ref).abs().max().item())
    return worst


def gpu_status() -> str:
    return subprocess.run(["nvidia-smi", "--query-gpu=clocks.sm,power.draw,temperature.gpu", "--format=csv,noheader"],
                          capture_output=True, text=True).stdout.strip()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dim", type=int, default=128, choices=[64, 128])
    parser.add_argument("--candidates", nargs="+", help="names (default: the list for --dim in this file)")
    parser.add_argument("--seq", type=int, nargs="+", default=[1024, 2048, 4096, 8192])
    parser.add_argument("--rounds", type=int, default=5)
    parser.add_argument("--build-only", action="store_true", help="stop after registers, spills and accuracy")
    args = parser.parse_args()
    names = args.candidates or CANDIDATES[args.dim]
    dim = args.dim

    print(f"d={dim}: building {len(names)} candidates one at a time into {TUNE_ROOT}\n")
    print(f"{'candidate':30} {'regs':>4} {'spill B':>7} {'smem/block':>10} {'blocks/SM':>9} {'max err':>9}  build")
    v8 = load_v8()
    kernels = {"v8_unified": v8.forward}
    print(f"{'v8_unified (existing .so)':30} {'':>4} {'':>7} {'':>10} {'':>9} {max_error(v8.forward, dim):9.2e}")
    for name in names:
        c = parse(name)
        try:
            mod, lib, secs = build_candidate(name, dim)
        except Exception as e:  # noqa: BLE001  (a candidate that doesn't compile is a result, not a crash)
            print(f"{name:30} build failed: {str(e).splitlines()[0][:80]}")
            continue
        regs, stack, local = resource_usage(lib, c, dim)
        rpw = math.ceil(regs * 32 / 256) * 256 if regs > 0 else 0
        blocks_regs = 16384 // rpw if rpw else 0  # 4 warps per block: one per sub-partition
        blocks = min(blocks_regs, 102400 // smem_bytes(c, dim), 12)
        err = max_error(mod.forward, dim)
        ok = "" if err <= FP8_ATOL else "  <- FAILS the 1e-2 limit"
        print(f"{name:30} {regs:4d} {stack + local:7d} {smem_bytes(c, dim):10d} {blocks:9d} {err:9.2e}  {secs:4.0f} s{ok}",
              flush=True)
        if err <= FP8_ATOL:
            kernels[name] = mod.forward
        time.sleep(2)  # let the laptop breathe between builds
    if args.build_only or len(kernels) < 2:
        return

    shapes = [(1, 16, n, dim, c) for n in args.seq for c in (0, 1)]
    inputs = {s: make_inputs(*s[:4], dtype=torch.float8_e4m3fn) for s in shapes}
    q, k, v = inputs[shapes[0]]
    do_bench(lambda: v8.forward(q, k, v, False), warmup=500, rep=1000)  # leave the idle clocks
    print(f"\ntiming, {args.rounds} rounds; GPU after warm-up: {gpu_status()}")
    names_t = list(kernels)
    ratio = {(s, n): [] for s in shapes for n in names_t}
    tflops = {(s, n): [] for s in shapes for n in names_t}
    for rnd in range(args.rounds):
        order = names_t[rnd % len(names_t):] + names_t[:rnd % len(names_t)]
        for s in shapes:
            q, k, v = inputs[s]
            ms = {}
            for n in order:
                f = kernels[n]
                ms[n] = do_bench(lambda: f(q, k, v, bool(s[4])), warmup=25, rep=150, return_mode="median")
            for n in names_t:
                ratio[(s, n)].append(ms["v8_unified"] / ms[n])
                tflops[(s, n)].append(4 * s[0] * s[1] * s[2] ** 2 * s[3] / (2 if s[4] else 1) / ms[n] / 1e9)
        print(f"  round {rnd + 1}/{args.rounds} ({gpu_status()})", flush=True)

    print("\nspeedup over v8_unified in the same round: median [min..max]; then TFLOPS (median)")
    for causal in (0, 1):
        print(f"\n-- causal={causal}")
        print(f"{'candidate':30} " + " ".join(f"{'N=' + str(n):>20}" for n in args.seq) + f" {'geomean':>8}")
        rows = []
        for n in names_t:
            cells, logs = [], []
            for N in args.seq:
                r = ratio[((1, 16, N, dim, causal), n)]
                cells.append(f"{statistics.median(r):5.3f} [{min(r):5.3f}..{max(r):5.3f}]")
                logs.append(math.log(statistics.median(r)))
            rows.append((math.exp(sum(logs) / len(logs)), n, cells))
        for gm, n, cells in sorted(rows, reverse=True):
            print(f"{n:30} " + " ".join(f"{c:>20}" for c in cells) + f" {gm:8.3f}")
        print(f"{'TFLOPS':30} " + " ".join(f"{'':>20}" for _ in args.seq))
        for gm, n, _ in sorted(rows, reverse=True):
            t = [statistics.median(tflops[((1, 16, N, dim, causal), n)]) for N in args.seq]
            print(f"{n:30} " + " ".join(f"{x:20.1f}" for x in t))


if __name__ == "__main__":
    main()
