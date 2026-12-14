"""Occupancy, Little's-law and wave-quantization calculators for Lesson 06 (Training track).

Occupancy rules mirror NVIDIA's cuda_occupancy.h (CUDA 13.x):
  * registers are allocated per warp in units of 256 and per SM sub-partition (4 x 16,384 per SM);
  * a block whose warps-per-block (rounded up to a multiple of 4) times registers-per-warp exceeds 65,536 cannot launch;
  * every block reserves 1 KiB of shared memory (CC >= 8.0); shared memory is allocated in 128-byte units.
test_t06_occupancy.py checks this against cudaOccupancyMaxActiveBlocksPerMultiprocessor on the local GPU.

Run:  python occupancy.py     (prints the lesson's worked examples)
"""
import math
from dataclasses import dataclass


@dataclass(frozen=True)
class GPU:
    name: str
    cc: str
    sms: int
    max_warps: int          # resident warps per SM
    max_blocks: int         # resident blocks per SM
    smem_sm: int            # shared memory per SM at the largest carveout (bytes)
    smem_block: int         # largest opt-in dynamic shared memory per block (bytes)
    hbm_bw: float           # spec DRAM bandwidth, bytes/s
    regs_sm: int = 65536
    reg_unit: int = 256     # registers per warp are allocated in these units
    smem_reserved: int = 1024
    smem_unit: int = 128
    subparts: int = 4       # SM sub-partitions (one warp scheduler each)


KiB = 1024
GPUS = {   # limits: CUDA Programming Guide v13.5 tables; bandwidths: vendor specs (RTX: 192-bit GDDR6 @ 9 GHz)
    "B200": GPU("B200 (HGX)", "10.0", 148, 64, 32, 228 * KiB, 227 * KiB, 8e12),
    "H100": GPU("H100 SXM", "9.0", 132, 64, 32, 228 * KiB, 227 * KiB, 3.35e12),
    "A100": GPU("A100 SXM", "8.0", 108, 64, 32, 164 * KiB, 163 * KiB, 2.039e12),
    "RTX4080L": GPU("RTX 4080 Laptop", "8.9", 58, 48, 24, 100 * KiB, 99 * KiB, 432e9),
}


def occupancy(gpu: GPU, threads: int, regs: int, smem: int = 0) -> dict:
    """Theoretical occupancy of one kernel launch configuration.

    threads = threads per block, regs = registers per thread (from ptxas -v), smem = static + dynamic bytes per block.
    Returns blocks allowed by each limiter, resident blocks, active warps, occupancy and the binding limiter.
    """
    wb = math.ceil(threads / 32)                                   # warps per block
    reg_warp = gpu.reg_unit * math.ceil(regs * 32 / gpu.reg_unit)  # registers allocated per warp
    out = {"warps_per_block": wb, "regs_alloc_per_thread": reg_warp // 32}
    fails = (threads > 1024 or regs > 255 or smem > gpu.smem_block
             or reg_warp * gpu.subparts * math.ceil(wb / gpu.subparts) > gpu.regs_sm)
    if fails:                                                      # "too many resources requested for launch"
        out.update(limits={}, blocks=0, warps=0, occupancy=0.0, limiter="cannot launch")
        return out
    warps_per_subpart = (gpu.regs_sm // gpu.subparts) // reg_warp
    s_blk = gpu.smem_unit * math.ceil((smem + gpu.smem_reserved) / gpu.smem_unit)
    limits = {
        "warps": gpu.max_warps // wb,
        "blocks": gpu.max_blocks,
        "registers": (gpu.subparts * warps_per_subpart) // wb,
        "shared memory": gpu.smem_sm // s_blk,
    }
    blocks = min(limits.values())
    limiter = min(limits, key=lambda k: (limits[k], ["warps", "blocks", "registers", "shared memory"].index(k)))
    out.update(limits=limits, blocks=blocks, warps=blocks * wb, occupancy=blocks * wb / gpu.max_warps, limiter=limiter)
    return out


# ---------------------------------------------------------------- Little's law: bytes in flight = bandwidth x latency
def bytes_in_flight_per_sm(gpu: GPU, latency_s: float, bw: float = None) -> float:
    return (bw or gpu.hbm_bw) * latency_s / gpu.sms


def threads_needed_per_sm(gpu: GPU, latency_s: float, bytes_per_thread: float, bw: float = None) -> float:
    """Threads per SM that must each keep `bytes_per_thread` of independent loads outstanding."""
    return bytes_in_flight_per_sm(gpu, latency_s, bw) / bytes_per_thread


def achievable_bw(gpu: GPU, latency_s: float, bytes_per_thread: float, occ: float) -> float:
    """Upper bound on DRAM bandwidth from Little's law at a given occupancy (fraction of max warps)."""
    in_flight = occ * gpu.max_warps * 32 * bytes_per_thread * gpu.sms
    return min(gpu.hbm_bw, in_flight / latency_s)


# ---------------------------------------------------------------- tile and wave quantization
def waves(M: int, N: int, BM: int, BN: int, units: int) -> dict:
    """units = concurrent tile slots (SMs x CTAs per SM, or SM pairs for 2-CTA tiles)."""
    tiles = math.ceil(M / BM) * math.ceil(N / BN)
    w = tiles / units
    return {"tiles": tiles, "waves": w, "full_waves": math.ceil(w),
            "wave_eff": w / math.ceil(w), "tile_eff": M * N / (tiles * BM * BN),
            "last_wave_busy": tiles - (math.ceil(w) - 1) * units}


def streamk_eff(M: int, N: int, K: int, BM: int, BN: int, BK: int, units: int) -> float:
    """Stream-K hands every unit an equal share of all MAC-loop iterations (ignoring the partial-tile fix-up)."""
    iters = math.ceil(M / BM) * math.ceil(N / BN) * math.ceil(K / BK)
    return iters / (units * math.ceil(iters / units))


# Kolibri-1 per-GPU shapes for one micro-step (3 x 16k tokens); balanced routing gives 6,144 tokens per expert (EP8).
KOLIBRI_GEMMS = {   # name: (M, N, K)
    "Q projection": (49152, 6144, 2560),
    "K (or V) projection alone": (49152, 512, 2560),
    "fused QKV": (49152, 7168, 2560),
    "one expert gate+up": (6144, 1024, 2560),
    "one expert down-proj": (6144, 2560, 512),
    "one expert wgrad (down)": (512, 2560, 6144),
}


if __name__ == "__main__":
    B200, H100 = GPUS["B200"], GPUS["H100"]
    print("Worked occupancy examples (B200, CC 10.0):")
    for label, args in [("elementwise   256 thr, 32 regs", (256, 32, 0)),
                        ("reg-hungry    256 thr, 72 regs", (256, 72, 0)),
                        ("smem 113 KiB  128 thr, 64 regs", (128, 64, 113 * KiB)),
                        ("smem 114 KiB  128 thr, 64 regs", (128, 64, 114 * KiB)),
                        ("FA4-like      512 thr, 128 regs", (512, 128, 200 * KiB)),
                        ("can't launch 1024 thr, 72 regs", (1024, 72, 0))]:
        r = occupancy(B200, *args)
        print(f"  {label}: {r['blocks']} blocks, {r['warps']} warps, {r['occupancy']:.1%}  ({r['limiter']})")
    for lat in (600e-9, 1.0e-6):
        print(f"B200 Little's law @ {lat * 1e9:.0f} ns: {bytes_in_flight_per_sm(B200, lat) / 1e3:.1f} kB per SM in flight; "
              f"threads/SM needed at 4 B: {threads_needed_per_sm(B200, lat, 4):.0f}, 16 B: {threads_needed_per_sm(B200, lat, 16):.0f}")
    print("Kolibri GEMMs on B200, 256x256 tiles on 74 SM pairs:")
    for name, (M, N, K) in KOLIBRI_GEMMS.items():
        r = waves(M, N, 256, 256, 74)
        print(f"  {name:26s} tiles {r['tiles']:5d}  waves {r['waves']:6.2f}  wave eff {r['wave_eff']:.1%}")
