"""Build and run kernels.cu (Lesson 06), and print its results as tables.
Run:  python run_cuda.py [check|bench|occ]
"""
import hashlib
import os
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
NVCC = os.environ.get("NVCC", "/usr/local/cuda-12.4/bin/nvcc")
ARCH = os.environ.get("T06_ARCH", "sm_89")


def build() -> str:
    """Compile kernels.cu once per source version; returns the executable path."""
    src = os.path.join(HERE, "kernels.cu")
    tag = hashlib.sha1(open(src, "rb").read() + ARCH.encode()).hexdigest()[:12]
    exe = os.path.join(tempfile.gettempdir(), f"t06_kernels_{tag}")
    if not os.path.exists(exe):
        subprocess.run([NVCC, "-O3", f"-arch={ARCH}", "-lineinfo", src, "-o", exe + ".tmp"], check=True,
                       capture_output=True, text=True)
        os.replace(exe + ".tmp", exe)
    return exe


def run(mode: str) -> list:
    """Run one mode; returns the CSV rows as lists of strings."""
    out = subprocess.run([build(), mode], capture_output=True, text=True, timeout=120)
    if out.returncode not in (0, 1):
        raise RuntimeError(out.stderr)
    return [line.split(",") for line in out.stdout.splitlines() if "," in line]


if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else "bench"
    for row in run(mode):
        if row[0] == "BENCH" and row[1] in ("oneshot", "gridstride"):
            what = "occupancy" if row[1] == "oneshot" else "waves of resident blocks"
            print(f"{row[1]:10s} {row[2]:10s} {row[3]:>3s} B/thread  {what} {float(row[4]):6.3f}  "
                  f"{float(row[5]):6.1f} GB/s  ({float(row[6]):.0%} of peak)")
        elif row[0] == "BENCH" and row[1] == "regs":
            print(f"registers  {row[2]:20s} {row[3]:>3s} regs  occupancy {float(row[4]):.0%}  {float(row[5]):.3f} ms  "
                  f"local {row[6]} B/thread")
        elif row[0] == "BENCH":
            print(f"{row[1]:10s} {row[2]:20s} {row[3]:>5s}  {float(row[5]):6.1f} GB/s  ({float(row[6]):.0%} of peak)")
        else:
            print(",".join(row))
