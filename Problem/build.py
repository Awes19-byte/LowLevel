"""Compile Problem/csrc/<version>.cu into a Python module, with the venv's CUDA 13 nvcc.

    python Problem/build.py v1_naive            build, then print registers / shared memory / spills
    python Problem/build.py v1_naive --rebuild  delete the build folder first (ptxas prints its report again)
    python Problem/build.py --list              list the versions in csrc/

From Python (bench.py, test_flash.py):
    from build import build
    mod = build("v1_naive")
    o = mod.forward(q, k, v, causal)

Builds go to Problem/build/<version>/. Each run rebuilds only what changed, headers included.
Works without `source Problem/env.sh` too (for example from a PyCharm run configuration).
"""

import argparse
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

PROBLEM = Path(__file__).resolve().parent
CSRC = PROBLEM / "csrc"
BUILD_ROOT = PROBLEM / "build"
# -lineinfo lets ncu map stalls to source lines; ptxas -v prints registers and spills per kernel.
CUDA_FLAGS = ["-O3", "-lineinfo", "--ptxas-options=-v"]


def _use_venv_cuda() -> Path:
    """Point torch's extension builder at the venv's CUDA 13 toolkit and ninja.

    torch.utils.cpp_extension reads CUDA_HOME once, when it is imported, so this runs first.
    Without it torch falls back to /usr/local/cuda (12.4) and refuses the major-version mismatch.
    """
    try:
        import nvidia  # namespace package of the nvidia-* wheels
    except ImportError as e:
        raise RuntimeError(
            "No CUDA wheels in this Python. Use the project venv: source Problem/env.sh"
        ) from e
    candidates = [Path(p) / "cu13" for p in nvidia.__path__]
    cuda_home = next((c for c in candidates if (c / "bin" / "nvcc").exists()), None)
    if cuda_home is None:
        raise RuntimeError(f"nvcc 13 not found under {candidates}; run `uv sync`")
    os.environ.setdefault("CUDA_HOME", str(cuda_home))
    # ninja comes from the venv; a PyCharm run configuration does not put .venv/bin on PATH.
    os.environ["PATH"] = os.pathsep.join([str(Path(sys.executable).parent), os.environ.get("PATH", "")])
    # The pip runtime ships only libcudart.so.13, but the link step uses -lcudart (guide section 2.2).
    libcudart = cuda_home / "lib" / "libcudart.so"
    if not libcudart.exists() and (cuda_home / "lib" / "libcudart.so.13").exists():
        libcudart.symlink_to("libcudart.so.13")
    return Path(os.environ["CUDA_HOME"])


_CUDA_HOME = _use_venv_cuda()

from torch.utils import cpp_extension  # noqa: E402  (must follow _use_venv_cuda)

if Path(cpp_extension.CUDA_HOME or "") != _CUDA_HOME:
    raise RuntimeError(
        f"torch.utils.cpp_extension was imported before build.py and uses CUDA_HOME="
        f"{cpp_extension.CUDA_HOME}, not {_CUDA_HOME}. Import build first, or source Problem/env.sh."
    )


def versions() -> list[str]:
    """Kernel versions in csrc/, in numeric order: v1_naive, v2_fused, ..., v10_..."""
    names = [p.stem for p in CSRC.glob("v[0-9]*.cu")]
    return sorted(names, key=lambda name: int(re.match(r"v(\d+)", name).group(1)))


def library_path(version: str) -> Path:
    return BUILD_ROOT / version / f"myfa_{version}.so"


def build(version: str, verbose: bool = False):
    """Compile csrc/<version>.cu if anything changed, then import and return the module."""
    source = CSRC / f"{version}.cu"
    if not source.exists():
        raise FileNotFoundError(f"{source} does not exist; available versions: {', '.join(versions())}")
    build_dir = BUILD_ROOT / version
    build_dir.mkdir(parents=True, exist_ok=True)
    return cpp_extension.load(
        name=f"myfa_{version}",
        sources=[str(source)],
        extra_include_paths=[str(CSRC)],
        extra_cuda_cflags=CUDA_FLAGS,
        build_directory=str(build_dir),
        verbose=verbose,
    )


def print_resource_usage(library: Path) -> None:
    """Registers per thread, static shared memory and local memory (spills) of each kernel."""
    cuobjdump = Path(os.environ.get("CUDA124_BIN", "/usr/local/cuda-12.4/bin")) / "cuobjdump"
    if not cuobjdump.exists():
        print(f"(cuobjdump not found at {cuobjdump}; skipping resource usage)")
        return
    dump = subprocess.run(
        [str(cuobjdump), "-res-usage", str(library)], capture_output=True, text=True, check=True
    ).stdout
    dump = subprocess.run(["c++filt"], input=dump, capture_output=True, text=True).stdout or dump

    rows = []
    name = None
    for line in dump.splitlines():
        line = line.strip()
        if line.startswith("Function"):
            # "void (anonymous namespace)::myfa_v1_pv_kernel<__half, __half>(float const*, ...)"
            #   -> "myfa_v1_pv_kernel<__half, __half>"
            # "void (anonymous namespace)::myfa_v8_kernel<(anonymous namespace)::Cfg<__half, ...> >((anonymous ...
            #   -> "myfa_v8_kernel<Cfg<__half, ...> >"
            name = line.removeprefix("Function").strip().rstrip(":").replace("(anonymous namespace)::", "")
            name = name[: name.rfind("(")].removeprefix("void ").split("::")[-1]
        elif line.startswith("REG:") and name is not None:
            fields = dict(item.split(":", 1) for item in line.split())
            rows.append((name, fields["REG"], fields["STACK"], fields["LOCAL"], fields["SHARED"]))
    width = max([len("kernel")] + [len(row[0]) for row in rows])
    print(f"\n{'kernel':<{width}} {'registers':>9} {'stack B':>8} {'local B':>8} {'static shared B':>16}")
    for name, registers, stack, local, shared in sorted(rows):
        print(f"{name:<{width}} {registers:>9} {stack:>8} {local:>8} {shared:>16}")
    print("stack or local > 0 usually means register spills: run with --rebuild and read ptxas's 'spill' lines.\n"
          "Dynamic shared memory (extern __shared__, sized at launch) is not in the static column.")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("version", nargs="?", help="file name in csrc/ without .cu, for example v1_naive")
    parser.add_argument("--rebuild", action="store_true", help="delete the build folder first")
    parser.add_argument("--list", action="store_true", help="list the versions in csrc/")
    args = parser.parse_args()

    if args.list or args.version is None:
        print("\n".join(versions()))
        return
    if args.rebuild:
        shutil.rmtree(BUILD_ROOT / args.version, ignore_errors=True)
    build(args.version, verbose=True)
    print_resource_usage(library_path(args.version))


if __name__ == "__main__":
    main()
