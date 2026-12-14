// reduce.cu -- R13 / B9 / B10: parallel sum reduction, 2007 vs today, and determinism.
//   harris1  : interleaved addressing, `if (tid % (2*s) == 0)` -> divergent warps (Harris 2007, kernel 1)
//   harris3  : sequential addressing -> active threads stay packed in whole warps (kernel 3)
//   modern   : grid-stride + float4 loads + warp shuffles + ONE atomicAdd per block (fast, order varies)
//   twopass  : same, but block partials go to an array and one block sums them in a fixed order (bitwise stable)
//   cub      : cub::DeviceReduce::Sum
//   nvcc -O3 -arch=sm_89 reduce.cu -o reduce && ./reduce
#include <cmath>
#include <set>
#include <cub/cub.cuh>
#include "t05_common.cuh"

constexpr unsigned FULL = 0xffffffffu;
__device__ __forceinline__ float warp_sum(float v) {
  for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(FULL, v, off);
  return v;
}
// Block sum: warp shuffles, one shared slot per warp, then warp 0 reduces the slots. Result valid in thread 0.
__device__ __forceinline__ float block_sum(float v) {
  __shared__ float warp_sums[32];
  const int lane = threadIdx.x & 31, wid = threadIdx.x >> 5;
  v = warp_sum(v);
  if (lane == 0) warp_sums[wid] = v;
  __syncthreads();
  v = (threadIdx.x < (blockDim.x >> 5)) ? warp_sums[lane] : 0.f;
  if (wid == 0) v = warp_sum(v);
  return v;
}

__global__ void harris1(const float* in, float* out, int n) {            // 2007, kernel 1
  extern __shared__ float sd[];
  const unsigned tid = threadIdx.x, i = blockIdx.x * blockDim.x + threadIdx.x;
  sd[tid] = i < n ? in[i] : 0.f;
  __syncthreads();
  for (unsigned s = 1; s < blockDim.x; s *= 2) {
    if (tid % (2 * s) == 0) sd[tid] += sd[tid + s];                    // active lanes are scattered: divergence
    __syncthreads();
  }
  if (tid == 0) out[blockIdx.x] = sd[0];
}
__global__ void harris3(const float* in, float* out, int n) {            // 2007, kernel 3
  extern __shared__ float sd[];
  const unsigned tid = threadIdx.x, i = blockIdx.x * blockDim.x + threadIdx.x;
  sd[tid] = i < n ? in[i] : 0.f;
  __syncthreads();
  for (unsigned s = blockDim.x / 2; s > 0; s >>= 1) {
    if (tid < s) sd[tid] += sd[tid + s];                               // active threads packed at the front
    __syncthreads();
  }
  if (tid == 0) out[blockIdx.x] = sd[0];
}
template <bool ATOMIC>
__global__ void modern(const float4* __restrict__ in, int n4, float* out) {
  float v = 0.f;
  for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n4; i += blockDim.x * gridDim.x) {
    float4 q = in[i]; v += (q.x + q.y) + (q.z + q.w);                  // 16 bytes per load
  }
  v = block_sum(v);
  if (threadIdx.x == 0) { if (ATOMIC) atomicAdd(out, v); else out[blockIdx.x] = v; }
}
__global__ void sum_partials(const float* partials, int m, float* out) { // one block, fixed order
  float v = 0.f;
  for (int i = threadIdx.x; i < m; i += blockDim.x) v += partials[i];
  v = block_sum(v);
  if (threadIdx.x == 0) *out = v;
}

int main() {
  const int n = 1 << 25, T = 256;                                        // 128 MiB of floats
  std::vector<float> h(n); unsigned s = 99u; double ref = 0;
  for (int i = 0; i < n; ++i) { h[i] = urand(s); ref += h[i]; }
  float *in, *tmp, *res; CUDA_CHECK(cudaMalloc(&in, size_t(n) * 4)); CUDA_CHECK(cudaMalloc(&tmp, size_t(n / T) * 4 + 64));
  CUDA_CHECK(cudaMalloc(&res, 64));
  CUDA_CHECK(cudaMemcpy(in, h.data(), size_t(n) * 4, cudaMemcpyHostToDevice));
  auto fetch = [&] { float r; CUDA_CHECK(cudaMemcpy(&r, res, 4, cudaMemcpyDeviceToHost)); return r; };
  auto close = [&](float r) { return std::fabs(r - ref) <= 1e-4 * ref; };
  const double gb = double(n) * 4 / 1e6;                                 // GB/s = gb / ms

  // Harris kernels: one pass gives n/T partials; finish with the deterministic single-block kernel.
  auto harris = [&](void (*k)(const float*, float*, int)) {
    k<<<n / T, T, T * 4>>>(in, tmp, n); sum_partials<<<1, 1024>>>(tmp, n / T, res);
  };
  float t1 = time_ms([&] { harris(harris1); });  check("harris1 (interleaved, divergent)", close(fetch()));
  float t3 = time_ms([&] { harris(harris3); });  check("harris3 (sequential addressing)", close(fetch()));
  const int blocks = num_sms() * 6;                                      // one full wave of 256-thread blocks
  auto run_atomic = [&] { CUDA_CHECK(cudaMemsetAsync(res, 0, 4)); modern<true><<<blocks, T>>>((const float4*)in, n / 4, res); };
  auto run_two = [&] { modern<false><<<blocks, T>>>((const float4*)in, n / 4, tmp); sum_partials<<<1, 1024>>>(tmp, blocks, res); };
  float ta = time_ms(run_atomic); check("modern + one atomicAdd per block", close(fetch()));
  float tt = time_ms(run_two);    check("modern two-pass (deterministic)", close(fetch()));
  size_t tb = 0; cub::DeviceReduce::Sum(nullptr, tb, in, res, n);
  void* tstore; CUDA_CHECK(cudaMalloc(&tstore, tb));
  float tc = time_ms([&] { cub::DeviceReduce::Sum(tstore, tb, in, res, n); }); check("cub::DeviceReduce::Sum", close(fetch()));
  result("harris1", gb / t1, "GB/s", "2007 kernel 1: interleaved, divergent");
  result("harris3", gb / t3, "GB/s", "2007 kernel 3: sequential addressing");
  result("modern_atomic", gb / ta, "GB/s", "float4 + shuffles + 1 atomic/block");
  result("modern_twopass", gb / tt, "GB/s", "float4 + shuffles + ordered 2nd pass");
  result("cub", gb / tc, "GB/s", "cub::DeviceReduce::Sum");

  // Run-to-run reproducibility: how many distinct float results in 20 runs?
  std::set<unsigned> bits_atomic, bits_two;
  for (int r = 0; r < 20; ++r) {
    float x; run_atomic(); x = fetch(); unsigned u; std::memcpy(&u, &x, 4); bits_atomic.insert(u);
    run_two(); x = fetch(); std::memcpy(&u, &x, 4); bits_two.insert(u);
  }
  result("distinct_atomic", double(bits_atomic.size()), "of 20", "one atomicAdd per block: arrival order varies");
  result("distinct_twopass", double(bits_two.size()), "of 20", "fixed-order second pass");
  check("two-pass reduction is bitwise reproducible", bits_two.size() == 1);
  CUDA_CHECK(cudaFree(in)); CUDA_CHECK(cudaFree(tmp)); CUDA_CHECK(cudaFree(res)); CUDA_CHECK(cudaFree(tstore));
  return finish();
}
