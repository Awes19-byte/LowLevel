// barriers.cu -- B8: barriers below and beside __syncthreads.
//   (1) named barriers: PTX bar.arrive / bar.sync with an ID (1..15) and a thread count. A producer warp hands
//       a shared-memory buffer to a consumer warp without stopping the rest of the block (the CUTLASS
//       NamedBarrier / FlashAttention-3 warpgroup pattern).
//   (2) cuda::barrier (an mbarrier object in shared memory) + cuda::memcpy_async: a double-buffered
//       global -> shared pipeline. The copy of tile k+1 is in flight while the block sums tile k.
//       On sm_80/sm_89 this compiles to cp.async + mbarrier arrive; on sm_90+ the same source can use bulk
//       copies whose completion is counted in BYTES on the mbarrier (the transaction count TMA uses).
//   SASS on sm_89 (cuobjdump -sass): LDGSTS.E.BYPASS.128 (16-byte cp.async) + ARRIVES.LDGSTSBAR.64 (mbarrier arrive),
//   and BAR.ARV / BAR.SYNC with a register barrier ID and count 0x40 (= 64 threads) for the named barriers.
//   nvcc -O3 -arch=sm_89 barriers.cu -o barriers && ./barriers
#include <cmath>
#include <cuda/barrier>
#include <cooperative_groups.h>
#include "t05_common.cuh"
namespace cg = cooperative_groups;

__device__ __forceinline__ void named_arrive(int id, int nthreads) {   // signal, do not wait
  asm volatile("bar.arrive %0, %1;" :: "r"(id), "r"(nthreads) : "memory");
}
__device__ __forceinline__ void named_sync(int id, int nthreads) {     // signal and wait for nthreads arrivals
  asm volatile("bar.sync %0, %1;" :: "r"(id), "r"(nthreads) : "memory");
}

// Block of 128 threads = 4 warps = 2 independent producer/consumer pairs, each with its own barrier ID.
__global__ void handoff(const int* in, int* out, int rounds) {
  __shared__ int buf[2][32];
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, pair = warp >> 1, id = 1 + pair;
  const bool producer = (warp & 1) == 0;
  for (int r = 0; r < rounds; ++r) {
    if (producer) {
      buf[pair][lane] = in[(blockIdx.x * rounds + r) * 64 + pair * 32 + lane] * 3;
      named_arrive(id, 64);                 // "full": 32 producer arrivals ...
      named_sync(id + 2, 64);               // wait for "empty" before overwriting buf next round
    } else {
      named_sync(id, 64);                   // ... + 32 consumer arrivals = 64: data is visible
      out[(blockIdx.x * rounds + r) * 64 + pair * 32 + lane] = buf[pair][lane] + 1;
      named_arrive(id + 2, 64);             // "empty": the buffer may be reused
    }
  }
}

constexpr int TILE = 2048;                  // floats per tile (8 KiB)
__global__ void sum_tiles(const float* __restrict__ in, int ntiles, float* out) {
  __shared__ alignas(16) float buf[2][TILE];
#pragma nv_diag_suppress static_var_with_dynamic_init   // the documented idiom: thread 0 calls init() below
  __shared__ cuda::barrier<cuda::thread_scope_block> full[2];
  auto block = cg::this_thread_block();
  if (block.thread_rank() == 0) { init(&full[0], block.size()); init(&full[1], block.size()); }
  block.sync();
  int t = blockIdx.x, k = 0;
  if (t < ntiles) cuda::memcpy_async(block, buf[0], in + size_t(t) * TILE, cuda::aligned_size_t<16>(TILE * 4), full[0]);
  float acc = 0.f;
  for (; t < ntiles; t += gridDim.x, ++k) {
    const int nxt = t + gridDim.x, s = k & 1;
    if (nxt < ntiles)                        // prefetch tile k+1 into the other buffer
      cuda::memcpy_async(block, buf[s ^ 1], in + size_t(nxt) * TILE, cuda::aligned_size_t<16>(TILE * 4), full[s ^ 1]);
    full[s].arrive_and_wait();               // tile k has landed in buf[s] (and every thread arrived)
    for (int i = threadIdx.x; i < TILE; i += blockDim.x) acc += buf[s][i];
    block.sync();                            // "empty": nobody reads buf[s] any more, so it can be refilled
  }
  for (int off = 16; off > 0; off >>= 1) acc += __shfl_down_sync(0xffffffffu, acc, off);
  if ((threadIdx.x & 31) == 0) atomicAdd(out, acc);
}

int main() {
  // (1) named barriers
  const int blocks = 64, rounds = 50, n = blocks * rounds * 64;
  std::vector<int> h(n), o(n);
  for (int i = 0; i < n; ++i) h[i] = i % 1000;
  int *din, *dout; CUDA_CHECK(cudaMalloc(&din, n * 4)); CUDA_CHECK(cudaMalloc(&dout, n * 4));
  CUDA_CHECK(cudaMemcpy(din, h.data(), n * 4, cudaMemcpyHostToDevice));
  handoff<<<blocks, 128>>>(din, dout, rounds);
  CUDA_CHECK(cudaGetLastError());
  CUDA_CHECK(cudaMemcpy(o.data(), dout, n * 4, cudaMemcpyDeviceToHost));
  bool ok = true; for (int i = 0; i < n; ++i) ok &= o[i] == h[i] * 3 + 1;
  check("named-barrier handoff, 2 pairs x 50 rounds", ok);

  // (2) mbarrier-tracked async copies
  const int ntiles = 8192; const size_t m = size_t(ntiles) * TILE;            // 64 MiB
  std::vector<float> hf(m); unsigned s = 5u; double ref = 0;
  for (size_t i = 0; i < m; ++i) { hf[i] = urand(s); ref += hf[i]; }
  float *fin, *fout; CUDA_CHECK(cudaMalloc(&fin, m * 4)); CUDA_CHECK(cudaMalloc(&fout, 4));
  CUDA_CHECK(cudaMemcpy(fin, hf.data(), m * 4, cudaMemcpyHostToDevice));
  const int grid = num_sms() * 4;
  auto run = [&] { CUDA_CHECK(cudaMemsetAsync(fout, 0, 4)); sum_tiles<<<grid, 256>>>(fin, ntiles, fout); };
  float ms = time_ms(run);
  float got; CUDA_CHECK(cudaMemcpy(&got, fout, 4, cudaMemcpyDeviceToHost));
  check("memcpy_async + cuda::barrier sum", std::fabs(got - ref) / ref < 1e-4);
  result("pipelined_sum", m * 4 / ms / 1e6, "GB/s", "double-buffered memcpy_async, mbarrier completion");
  CUDA_CHECK(cudaFree(din)); CUDA_CHECK(cudaFree(dout)); CUDA_CHECK(cudaFree(fin)); CUDA_CHECK(cudaFree(fout));
  return finish();
}
