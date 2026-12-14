// divergence.cu -- B3: what warp divergence costs, and when a branch is free.
// Branch bodies are separate __noinline__ functions of equal cost (so the compiler cannot merge them).
//   MODE 0: no branch (every lane runs path A)            -> baseline
//   MODE 1: if ((threadIdx.x / 32) & 1)   warp-uniform     -> each warp runs ONE path: free
//   MODE 2: if (threadIdx.x & 1)          lane-varying     -> each warp runs BOTH paths, one after the other
//   MODE 3: switch (threadIdx.x & 3)      4-way, per lane  -> each warp runs all FOUR paths
//   MODE 4: same as 2, but lanes are first SORTED by type  -> work for type 0 goes to whole warps (free again)
//   nvcc -O3 -arch=sm_89 divergence.cu -o divergence && ./divergence
#include "t05_common.cuh"

// Four DIFFERENT functions with the same cost. Calls to different functions cannot be merged by the compiler,
// so when lanes of one warp want different paths, the warp must run them one after the other.
__device__ __noinline__ float path_a(float x, int it) { for (int i = 0; i < it; ++i) x = fmaf(x, 0.9999f, 0.25f); return x; }
__device__ __noinline__ float path_b(float x, int it) { for (int i = 0; i < it; ++i) x = fmaf(x, 0.9998f, 0.50f); return x; }
__device__ __noinline__ float path_c(float x, int it) { for (int i = 0; i < it; ++i) x = fmaf(x, 0.9997f, 0.75f); return x; }
__device__ __noinline__ float path_d(float x, int it) { for (int i = 0; i < it; ++i) x = fmaf(x, 0.9996f, 1.00f); return x; }

template <int MODE>
__global__ void branchy(float* data, int it) {
  const int t = blockIdx.x * blockDim.x + threadIdx.x;
  float x = data[t];
  if (MODE == 0) x = path_a(x, it);
  if (MODE == 1) x = ((threadIdx.x >> 5) & 1) ? path_b(x, it) : path_a(x, it);
  if (MODE == 2) x = (threadIdx.x & 1) ? path_b(x, it) : path_a(x, it);
  if (MODE == 3) {
    switch (threadIdx.x & 3) {
      case 0: x = path_a(x, it); break;  case 1: x = path_b(x, it); break;
      case 2: x = path_c(x, it); break;  default: x = path_d(x, it); break;
    }
  }
  if (MODE == 4) {   // the same two work types as MODE 2, but thread t handles item perm(t): types are grouped
    const int item_is_b = (threadIdx.x < (blockDim.x >> 1));   // first half of the block = all type-B items
    x = item_is_b ? path_b(x, it) : path_a(x, it);
  }
  data[t] = x;
}

int main() {
  const int sms = num_sms(), T = 256, B = sms * 6 * 4, n = B * T, it = 2048;
  float* d; CUDA_CHECK(cudaMalloc(&d, n * sizeof(float)));
  CUDA_CHECK(cudaMemset(d, 0, n * sizeof(float)));
  float t[5];
  t[0] = time_ms([&] { branchy<0><<<B, T>>>(d, it); }, 7);
  t[1] = time_ms([&] { branchy<1><<<B, T>>>(d, it); }, 7);
  t[2] = time_ms([&] { branchy<2><<<B, T>>>(d, it); }, 7);
  t[3] = time_ms([&] { branchy<3><<<B, T>>>(d, it); }, 7);
  t[4] = time_ms([&] { branchy<4><<<B, T>>>(d, it); }, 7);
  // compare against the warp-uniform version, which does the same amount of useful work as modes 2 and 4
  result("no_branch",    t[0] / t[1], "x", "every lane runs path A");
  result("warp_uniform", 1.0,         "x", "if ((tid / 32) & 1): one path per warp (reference)");
  result("lane_varying", t[2] / t[1], "x", "if (tid & 1): both paths per warp");
  result("four_way",     t[3] / t[1], "x", "switch (tid & 3): four paths per warp");
  result("sorted",       t[4] / t[1], "x", "same work as lane_varying, items grouped by type first");
  check("kernels ran", cudaGetLastError() == cudaSuccess);
  CUDA_CHECK(cudaFree(d));
  return finish();
}
