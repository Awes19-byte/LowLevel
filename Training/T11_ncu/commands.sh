#!/usr/bin/env bash
# Lesson 11 - Nsight Compute command cookbook. Flags checked against ncu 2026.2.1 (`ncu --help`).
# Run from this folder:  bash commands.sh [step]     (steps: check sets gemm all realistic metrics sass ladder)
# On a machine where counters are admin-only, every profiling step stops with ERR_NVGPUCTRPERM (see README).
PY=${PY:-/home/o-mahfoudhi/anaconda3/envs/Experiment/bin/python}
NVCC=${NVCC:-/usr/local/cuda-12.4/bin/nvcc}; CUOBJDUMP=$(dirname "$NVCC")/cuobjdump
OUT=${OUT:-/tmp/t11_ncu}; mkdir -p "$OUT"
step=${1:-check}

case $step in
check)    # 0. may this user read performance counters?  (RmProfilingAdminOnly: 1 => no, unless root)
  grep RmProfilingAdminOnly /proc/driver/nvidia/params
  "$PY" target.py --check ;;
sets)     # what --set basic / full collect (works without counters)
  ncu --list-sets; ncu --list-sections ;;
gemm)     # 1. ONE kernel: NVTX range + name regex + count, full set, source correlation
  ncu --nvtx --nvtx-include "t11_gemm/" -k regex:"gemm|xmma|cutlass|nvjet" -c 1 \
      --set full --import-source yes -o "$OUT/gemm" -f "$PY" target.py --profile gemm ;;
all)      # 2. the first kernel of every workload, basic set (SOL + launch + occupancy), printed to the terminal
  for w in gemm add transpose tiny; do
    ncu --nvtx --nvtx-include "t11_$w/" -c 1 "$PY" target.py --profile $w; done ;;
realistic) # 3. durations comparable with nsys: no cache flush, no clock lock, replay the whole application
  ncu --nvtx --nvtx-include "t11_add/" -c 1 --replay-mode application \
      --clock-control none --cache-control none --metrics gpu__time_duration.sum "$PY" target.py --profile add ;;
metrics)  # 4. the metrics-first list as raw counters, CSV for scripts
  M=gpu__time_duration.sum,sm__throughput.avg.pct_of_peak_sustained_elapsed
  M=$M,gpu__compute_memory_throughput.avg.pct_of_peak_sustained_elapsed,gpu__dram_throughput.avg.pct_of_peak_sustained_elapsed
  M=$M,dram__bytes_read.sum,dram__bytes_write.sum,lts__t_sector_hit_rate.pct
  M=$M,sm__maximum_warps_per_active_cycle_pct,sm__warps_active.avg.pct_of_peak_sustained_active
  M=$M,smsp__issue_active.avg.per_cycle_active,smsp__warps_eligible.avg.per_cycle_active
  M=$M,sm__pipe_tensor_cycles_active.avg.pct_of_peak_sustained_elapsed
  M=$M,launch__registers_per_thread,launch__waves_per_multiprocessor
  M=$M,smsp__sass_inst_executed_op_local_ld.sum,smsp__sass_inst_executed_op_local_st.sum
  ncu --nvtx --nvtx-include "t11_transpose/" -c 1 --metrics $M --csv "$PY" target.py --profile transpose
  # stall reasons need the section (sampled): add  --section WarpStateStats --section SourceCounters
  ;;
sass)     # 5. SASS without a profiler: spills, vector width, FMA count, tensor-core opcodes
  "$NVCC" -O3 -arch=sm_89 -lineinfo -Xptxas -v sgemm_ladder.cu -lcublas -o "$OUT/sgemm_ladder" 2>&1 | grep -E "Function|spill|Used"
  for f in _Z8regblockiPKfS0_Pf _Z12regblock_veciPKfS0_Pf; do      # -fun wants the mangled name
    echo "== $f"; "$CUOBJDUMP" -sass -fun "$f" "$OUT/sgemm_ladder" 2>/dev/null | grep -oE "(LDG|STG|LDS|STS|STL|LDL)[.A-Z0-9]*|FFMA" | sort | uniq -c
  done ;;
ladder)   # 6. time the ladder, then profile one rung (the report opens in ncu-ui)
  "$OUT/sgemm_ladder" 4096
  ncu -k regex:"regblock_vec" -c 1 --set full --import-source yes -o "$OUT/rung5" -f "$OUT/sgemm_ladder" 2048
  ncu -i "$OUT/rung5.ncu-rep" --page details --section SpeedOfLight --section WarpStateStats ;;
*) echo "unknown step $step"; exit 2 ;;
esac
