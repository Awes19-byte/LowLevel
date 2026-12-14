# Usage, from any directory: source /home/o-mahfoudhi/PycharmProjects/LowLevel/Problem/env.sh
LOWLEVEL=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
source "$LOWLEVEL/.venv/bin/activate"
export CUDA_HOME=$(ls -d "$LOWLEVEL"/.venv/lib/python3.*/site-packages/nvidia/cu13)
export PATH="$CUDA_HOME/bin:$PATH"          # nvcc 13.0, matching torch
export TORCH_CUDA_ARCH_LIST="8.9"           # compile for this GPU only (faster builds)
# ncu-ui has no PATH entry of its own; use the newest installed Nsight Compute (ncu and ncu-ui).
NCU_DIR=$(ls -d /opt/nvidia/nsight-compute/*/ 2>/dev/null | sort -V | tail -1)
[ -n "$NCU_DIR" ] && export PATH="${NCU_DIR%/}:$PATH"
# The CUDA 12.4 tools still work on these binaries (tested): compute-sanitizer, cuobjdump.
export CUDA124_BIN=/usr/local/cuda-12.4/bin
# Every command in BUILD_AND_PROFILE.md uses paths relative to the project root.
cd "$LOWLEVEL"
