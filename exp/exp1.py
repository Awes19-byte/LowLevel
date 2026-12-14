# Warp divergence: how much slower a GPU gets when threads that run in lockstep take different branches of an `if`.
#
# A GPU runs threads in fixed groups of 32 called warps. All 32 threads of a warp execute the same instruction at the
# same moment; they can't run different code at the same time. When an `if` sends some threads of a warp one way and
# the rest the other way, the warp runs BOTH branches one after the other, and during each branch the threads that
# didn't take it sit idle. So a warp's cost is the sum of the distinct paths its threads take.
#
#   MODE 1 (whole warp agrees)        MODE 2 (warp split in half)
#   time ---------->                  time ------------------------->
#   warp: [ path_a, 32 busy ]         warp: [ path_a, 16 busy ][ path_b, 16 busy ]
#                                            16 idle             16 idle
#
# Setup: ~4M threads each load one float, run one path on it and write it back. A path is 1024 multiply-adds in a row,
# and all four paths cost the same (call it P). Almost all the time is arithmetic, so kernel time is basically
# "how many paths each warp runs, one after another" x P. The only thing that changes between modes is which threads
# take which path:
#
#   MODE  who takes which path                               paths per warp  expected
#   1     even-numbered warps a, odd ones b (warp agrees)     1               1x
#   2     even-numbered threads a, odd ones b (16/16 split)   2 (a then b)    2x
#   3     threads cycle a, b, c, d (8/8/8/8 split)            4               4x
#   4     same half a / half b as MODE 2, but the first 128   1               1x
#         threads of a block take b and the rest take a
#         (128 is a multiple of 32, so every warp agrees)
#
# Results land just under 2x and 4x because a few fixed costs (loading, storing, launching the kernel) don't double.
#
# Takeaway: MODE 2 and MODE 4 do exactly the same useful work (half a, half b), yet MODE 2 takes twice as long. The
# amount of work isn't the problem; mixing work types inside one warp is. That's why GPU code often sorts or groups data
# by type before processing it, e.g. a mixture-of-experts layer reorders tokens so each expert's tokens sit together.
import torch

# Four equal-cost paths: `it` dependent FMAs each, distinct constants so the compiler can't fold two
# branches into a single loop (that would hide the divergence we want to measure).
Paths = """
__device__ __forceinline__ float path_a(float x, int it) { for (int i = 0; i < it; ++i) x = fmaf(x,  0.9999f, 0.0001f); return x; }
__device__ __forceinline__ float path_b(float x, int it) { for (int i = 0; i < it; ++i) x = fmaf(x, -0.9999f, 0.0002f); return x; }
__device__ __forceinline__ float path_c(float x, int it) { for (int i = 0; i < it; ++i) x = fmaf(x,  0.5f,    0.5f);    return x; }
__device__ __forceinline__ float path_d(float x, int it) { for (int i = 0; i < it; ++i) x = fmaf(x, -0.5f,    0.75f);   return x; }
"""

Cuda = """template <int MODE>
__global__ void branchy(float* data, int it) {
  const int t = blockIdx.x * blockDim.x + threadIdx.x;
  float x = data[t];
  // MODE 1, warp-uniform (warp index): 1.00x
  if (MODE == 1) x = ((threadIdx.x >> 5) & 1) ? path_b(x, it) : path_a(x, it);
  // MODE 2, lane-varying (lane parity): 1.91x
  if (MODE == 2) x = (threadIdx.x & 1) ? path_b(x, it) : path_a(x, it);
  if (MODE == 3) {                       // four paths per warp: 3.75x
    switch (threadIdx.x & 3) {
      case 0: x = path_a(x, it); break;  case 1: x = path_b(x, it); break;
      case 2: x = path_c(x, it); break;  default: x = path_d(x, it); break;
    }
  }
  if (MODE == 4) {   // MODE 2's work, items grouped by type first: 0.99x
    const int item_is_b = (threadIdx.x < (blockDim.x >> 1));
    x = item_is_b ? path_b(x, it) : path_a(x, it);
  }
  data[t] = x;
}"""

# ---------------------------------------------------------------------------------------------------------------------
# NVRTC via torch: no nvcc needed, so no mismatch with the CUDA version torch was built with.
kernels = {m: torch.cuda._compile_kernel(Paths + Cuda, f"branchy<{m}>") for m in (1, 2, 3, 4)}
N, BLOCK, IT = 1 << 22, 256, 1024                 # no bounds check in the kernel: N % BLOCK == 0
GRID = N // BLOCK


def run(mode, data, it):                          # one thread per element, updates `data` in place
    kernels[mode](grid=(GRID, 1, 1), block=(BLOCK, 1, 1), args=[data, it])


# Sanity check: MODE 3 runs all four paths, compare against the same recurrence in torch.
# This only confirms the kernel computes the right numbers; it says nothing about speed.
x0 = torch.rand(N, device="cuda")
lane = torch.arange(N, device="cuda") % BLOCK & 3
a = torch.tensor([0.9999, -0.9999, 0.5, -0.5], device="cuda")[lane]
b = torch.tensor([0.0001, 0.0002, 0.5, 0.75], device="cuda")[lane]
ref, out = x0.clone(), x0.clone()
for _ in range(8):
    ref = a * ref + b
run(3, out, 8)
torch.testing.assert_close(out, ref)


def bench_ms(mode, reps=50):
    """Average ms per launch: 5 warm-up runs, then `reps` runs between two GPU timestamps (CUDA events)."""
    data = torch.rand(N, device="cuda")
    for _ in range(5):
        run(mode, data, IT)
    start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(reps):
        run(mode, data, IT)
    end.record()
    torch.cuda.synchronize()
    return start.elapsed_time(end) / reps


ms = {m: bench_ms(m) for m in kernels}
print(f"{torch.cuda.get_device_name()} | N={N} block={BLOCK} it={IT}")
for m, t in ms.items():
    print(f"MODE {m}: {t:.3f} ms  {t / ms[1]:.2f}x")   # time relative to MODE 1 (no divergence)
# NVIDIA GeForce RTX 4080 Laptop GPU | N=4194304 block=256 it=1024
# MODE 1: 0.430 ms  1.00x    1 path per warp: baseline
# MODE 2: 0.852 ms  1.98x    2 paths per warp, half the threads idle in each
# MODE 3: 1.696 ms  3.94x    4 paths per warp, three quarters idle in each
# MODE 4: 0.431 ms  1.00x    MODE 2's work, grouped so each warp has one type: divergence gone
