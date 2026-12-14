// atomics.cu -- B10: what contention costs, and why float atomics are non-deterministic.
// 16.8M float atomicAdds with different contention patterns (per-lane float values, so the compiler cannot
// pre-aggregate them), then the same sum done 10 times with float atomics vs integer atomics vs a fixed tree.
//   nvcc -O3 -arch=sm_89 atomics.cu -o atomics && ./atomics
#include <cstring>
#include <set>
#include "t05_common.cuh"

constexpr unsigned FULL = 0xffffffffu;
__device__ __forceinline__ float warp_sum(float v) {
  for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(FULL, v, off);
  return v;
}
template <int MODE>   // 0: one address  1: 32 addresses (lane)  2: 64K addresses  3: warp-aggregated  4: block-aggregated
__global__ void hammer(const float* __restrict__ in, int n, float* acc) {
  const int t = blockIdx.x * blockDim.x + threadIdx.x, lane = threadIdx.x & 31;
  float v = t < n ? in[t] : 0.f;
  if (MODE == 0) atomicAdd(acc, v);
  if (MODE == 1) atomicAdd(acc + lane, v);
  if (MODE == 2) atomicAdd(acc + (t & 65535), v);
  if (MODE == 3) { v = warp_sum(v); if (lane == 0) atomicAdd(acc, v); }
  if (MODE == 4) {
    __shared__ float ws[32];
    v = warp_sum(v); if (lane == 0) ws[threadIdx.x >> 5] = v; __syncthreads();
    if (threadIdx.x < 32) { v = threadIdx.x < (blockDim.x >> 5) ? ws[threadIdx.x] : 0.f; v = warp_sum(v); if (threadIdx.x == 0) atomicAdd(acc, v); }
  }
}
__global__ void int_sum(const int* in, int n, unsigned long long* acc) {      // integer adds are associative
  const int t = blockIdx.x * blockDim.x + threadIdx.x;
  if (t < n) atomicAdd(acc, (unsigned long long)in[t]);
}

int main() {
  const int n = 1 << 24, T = 256, B = n / T;
  std::vector<float> h(n); std::vector<int> hi(n); unsigned s = 3u;
  for (int i = 0; i < n; ++i) { h[i] = urand(s); hi[i] = int(h[i] * 1e6f); }
  float *in, *acc; int* iin; unsigned long long* iacc;
  CUDA_CHECK(cudaMalloc(&in, size_t(n) * 4)); CUDA_CHECK(cudaMalloc(&iin, size_t(n) * 4));
  CUDA_CHECK(cudaMalloc(&acc, 65536 * 4)); CUDA_CHECK(cudaMalloc(&iacc, 8));
  CUDA_CHECK(cudaMemcpy(in, h.data(), size_t(n) * 4, cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(iin, hi.data(), size_t(n) * 4, cudaMemcpyHostToDevice));

  const char* keys[5] = {"one_address", "lane_addresses", "spread_64k", "warp_aggregated", "block_aggregated"};
  const char* labs[5] = {"every thread -> 1 address", "lane i -> address i (32 hot addresses)",
                         "thread -> 1 of 65,536 addresses", "warp sum, then 1 atomic per warp", "block sum, then 1 atomic per block"};
  float t[5];
  t[0] = time_ms([&] { hammer<0><<<B, T>>>(in, n, acc); }, 9);
  t[1] = time_ms([&] { hammer<1><<<B, T>>>(in, n, acc); }, 9);
  t[2] = time_ms([&] { hammer<2><<<B, T>>>(in, n, acc); }, 9);
  t[3] = time_ms([&] { hammer<3><<<B, T>>>(in, n, acc); }, 9);
  t[4] = time_ms([&] { hammer<4><<<B, T>>>(in, n, acc); }, 9);
  for (int m = 0; m < 5; ++m) result(keys[m], n / (t[m] * 1e-3) / 1e9, "G add/s", labs[m]);

  // Reproducibility: 10 runs of the same sum.
  std::set<unsigned> f_one, f_block; std::set<unsigned long long> i_sum;
  for (int r = 0; r < 10; ++r) {
    float x; unsigned u; unsigned long long y;
    CUDA_CHECK(cudaMemset(acc, 0, 4)); hammer<0><<<B, T>>>(in, n, acc);
    CUDA_CHECK(cudaMemcpy(&x, acc, 4, cudaMemcpyDeviceToHost)); std::memcpy(&u, &x, 4); f_one.insert(u);
    CUDA_CHECK(cudaMemset(acc, 0, 4)); hammer<4><<<B, T>>>(in, n, acc);
    CUDA_CHECK(cudaMemcpy(&x, acc, 4, cudaMemcpyDeviceToHost)); std::memcpy(&u, &x, 4); f_block.insert(u);
    CUDA_CHECK(cudaMemset(iacc, 0, 8)); int_sum<<<B, T>>>(iin, n, iacc);
    CUDA_CHECK(cudaMemcpy(&y, iacc, 8, cudaMemcpyDeviceToHost)); i_sum.insert(y);
  }
  unsigned long long iref = 0; for (int v : hi) iref += (unsigned long long)v;
  result("distinct_float_per_thread", double(f_one.size()), "of 10", "float atomicAdd per thread");
  result("distinct_float_per_block", double(f_block.size()), "of 10", "float atomicAdd per block (fewer, still unordered)");
  result("distinct_int", double(i_sum.size()), "of 10", "64-bit integer atomicAdd: exact and order-free");
  check("integer atomics are exact and reproducible", i_sum.size() == 1 && *i_sum.begin() == iref);
  CUDA_CHECK(cudaFree(in)); CUDA_CHECK(cudaFree(iin)); CUDA_CHECK(cudaFree(acc)); CUDA_CHECK(cudaFree(iacc));
  return finish();
}
