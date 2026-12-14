"""Compile and run the Lesson 05 CUDA programs; print their CHECK / RESULT lines.

usage:
    python run_all.py                 # every program
    python run_all.py scan streams    # only these
Environment: NVCC (default /usr/local/cuda-12.4/bin/nvcc), T05_ARCH (default sm_89).
"""
import concurrent.futures as cf
import os
import pathlib
import shutil
import subprocess
import sys
import tempfile

HERE = pathlib.Path(__file__).resolve().parent
ARCH = os.environ.get("T05_ARCH", "sm_89")
PROGRAMS = ["transpose", "banks", "coalesce", "divergence", "warp", "reduce", "atomics",
            "scan", "moe_offsets", "streams", "unified", "gridsync", "barriers"]


def nvcc_path():
    for cand in (os.environ.get("NVCC", "/usr/local/cuda-12.4/bin/nvcc"), shutil.which("nvcc") or ""):
        if cand and pathlib.Path(cand).exists():
            return cand
    return None


def compile_one(name, outdir, nvcc):
    exe = pathlib.Path(outdir) / name
    cmd = [nvcc, "-O3", f"-arch={ARCH}", "-std=c++17", "-I", str(HERE), str(HERE / f"{name}.cu"), "-o", str(exe)]
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0:
        raise RuntimeError(f"nvcc failed for {name}:\n{r.stderr}")
    return exe


def compile_all(outdir, names=PROGRAMS):
    nvcc = nvcc_path()
    if nvcc is None:
        raise RuntimeError("nvcc not found (set NVCC=/path/to/nvcc)")
    with cf.ThreadPoolExecutor(max_workers=min(8, len(names))) as ex:
        futs = {n: ex.submit(compile_one, n, outdir, nvcc) for n in names}
        return {n: f.result() for n, f in futs.items()}


def run(exe, timeout=180):
    r = subprocess.run([str(exe)], capture_output=True, text=True, timeout=timeout)
    return r.returncode, r.stdout + r.stderr


def parse(out):
    """RESULT lines -> {key: value}; CHECK lines -> {description: passed}."""
    res, checks = {}, {}
    for line in out.splitlines():
        p = line.split()
        if len(p) >= 4 and p[0] == "RESULT":
            res[p[1]] = float(p[2])
        elif len(p) >= 3 and p[0] == "CHECK":
            checks[" ".join(p[1:-1])] = p[-1] == "PASS"
    return res, checks


if __name__ == "__main__":
    wanted = sys.argv[1:] or PROGRAMS
    with tempfile.TemporaryDirectory(prefix="t05_") as d:
        exes = compile_all(d, wanted)
        for n in wanted:
            code, out = run(exes[n])
            print(f"===== {n}  (exit code {code})")
            print(out.rstrip())
