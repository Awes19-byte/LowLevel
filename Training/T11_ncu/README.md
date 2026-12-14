# T11 · Nsight Compute & speed of light — hands-on

What is here

| file | what it does |
|---|---|
| `target.py` | A small PyTorch program with four workloads (bf16 GEMM, `x + y`, transpose copy, a tiny add), each inside its own NVTX range `t11_<name>`. Without counters it still does step 1 of the method: it measures this GPU's ceilings (best bf16 matmul over a shape sweep, big copy), predicts each kernel's floor time `max(FLOPs/P, bytes/BW)`, times it with CUDA events and prints `SOL = floor / measured`. `--profile <name>` runs one workload inside its NVTX range for ncu; `--check` says whether counters are readable. |
| `sgemm_ladder.cu` | FP32 SGEMM in five rungs (naive → coalesced → shared-memory tiled → 2-D register-blocked → vectorised) against cuBLAS with TF32 off. Prints CSV rows `RUNG,name,ms,GFLOP/s,%cuBLAS,maxdiff`. |
| `commands.sh` | The ncu cookbook: permission check, one kernel by NVTX + name, realistic-clock replay, the metrics-first list as raw counters, SASS greps, profiling one ladder rung. `bash commands.sh <step>`. |
| `test_t11_ncu.py` | Floor-time numbers used in the lesson, permission parsing, the target script's classification, ladder correctness, "no spills" and "vector loads present" in SASS. |

Run

```bash
cd /home/o-mahfoudhi/PycharmProjects/LowLevel
/home/o-mahfoudhi/anaconda3/envs/Experiment/bin/python -m pytest Training/T11_ncu -q     # 6 passed, ~12 s
cd Training/T11_ncu
python target.py                 # the timing-only SOL table
bash commands.sh sass            # ptxas -v + SASS opcode counts of rungs 4 and 5
bash commands.sh gemm            # the real ncu run (needs counters)
```

Expected (RTX 4080 Laptop, torch 2.13, GPU shared with other jobs, so ±20%)

```
measured ceilings: 67.1 TFLOP/s bf16, 381 GB/s copy
kernel       measured      floor  bound by    SOL
gemm         2036.7us  2048.98us   compute 100.6%   (the ceiling is itself a GEMM sweep)
add           524.3us   528.96us    memory 100.9%
transpose    1834.0us   705.28us    memory  38.5%   <- worth a look: 146 GB/s vs 381 for a copy
tiny           20.4us     0.04us    memory   0.2%   <- launch/latency-bound; event timing includes the CPU gap
```

SGEMM ladder, N = 4096, best of 5 runs: cuBLAS 5.32 ms (25.8 TFLOP/s); naive 505 ms (1.1%), coalesced 69.1 ms
(7.7%), tiled 53.1 ms (10.0%), register-blocked 13.1 ms (40.6%), vectorised 10.5 ms (50.9%). SASS of rung 4 vs 5:
same 256 `FFMA`; 14 `LDG.E.CONSTANT` + 16 `STG.E` become 2 `LDG.E.128.CONSTANT` + 4 `STG.E.128`; ptxas had already
turned the shared-memory reads into `LDS.128` in both. No spills (0-byte stack frames).

Counters on this laptop

`ncu` 2026.2.1 is installed, but every profiling run stops with

```
==ERROR== ERR_NVGPUCTRPERM - The user does not have permission to access NVIDIA GPU Performance Counters on the target device 0.
```

because the driver option `NVreg_RestrictProfilingToAdminUsers` is 1 (visible as `RmProfilingAdminOnly: 1` in
`/proc/driver/nvidia/params`). Fixes, all needing an administrator (we did **not** apply them): run ncu as root, or put
`options nvidia NVreg_RestrictProfilingToAdminUsers=0` in a file under `/etc/modprobe.d/`, rebuild the initramfs and
reboot (see https://developer.nvidia.com/ERR_NVGPUCTRPERM). In containers the same applies to the host driver; on
clusters ask the admins, and note that DCGM profiling must be paused (`dcgmi profile --pause`) while ncu runs.
