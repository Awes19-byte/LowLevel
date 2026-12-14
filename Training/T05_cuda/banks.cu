// banks.cu -- B5: shared-memory bank conflicts when shared memory IS the bottleneck.
// Each lane reads word (lane * stride + k); the "+k" moves all lanes together, so the conflict degree is set
// by the stride alone: degree = gcd(stride, 32) for 4-byte words. Eight independent accumulators give ILP so
// the shared-memory pipe, not latency, limits the kernel. Also tests 16-byte (float4) accesses.
//   nvcc -O3 -arch=sm_89 banks.cu -o banks && ./banks
#include "t05_common.cuh"

__global__ void smem_stride32(float* out, int stride, int iters) {
  __shared__ float s[4096];
  for (int i = threadIdx.x; i < 4096; i += blockDim.x) s[i] = float(i & 7);
  __syncthreads();
  const int off = (threadIdx.x & 31) * stride;
  float a0 = 0, a1 = 0, a2 = 0, a3 = 0, a4 = 0, a5 = 0, a6 = 0, a7 = 0;
  for (int k = 0; k < iters; k += 8) {
    a0 += s[(off + k) & 4095];     a1 += s[(off + k + 1) & 4095]; a2 += s[(off + k + 2) & 4095]; a3 += s[(off + k + 3) & 4095];
    a4 += s[(off + k + 4) & 4095]; a5 += s[(off + k + 5) & 4095]; a6 += s[(off + k + 6) & 4095]; a7 += s[(off + k + 7) & 4095];
  }
  out[blockIdx.x * blockDim.x + threadIdx.x] = a0 + a1 + a2 + a3 + a4 + a5 + a6 + a7;
}

__global__ void smem_stride128(float* out, int stride, int iters) {        // 16-byte loads (LDS.128)
  __shared__ float4 s[1024];
  for (int i = threadIdx.x; i < 1024; i += blockDim.x) s[i] = make_float4(1.f, 2.f, 3.f, float(i & 7));
  __syncthreads();
  const int off = (threadIdx.x & 31) * stride;
  float a0 = 0, a1 = 0, a2 = 0, a3 = 0;
  for (int k = 0; k < iters; k += 4) {
    float4 v0 = s[(off + k) & 1023], v1 = s[(off + k + 1) & 1023], v2 = s[(off + k + 2) & 1023], v3 = s[(off + k + 3) & 1023];
    a0 += v0.x + v0.w; a1 += v1.y + v1.w; a2 += v2.z + v2.w; a3 += v3.x + v3.w;
  }
  out[blockIdx.x * blockDim.x + threadIdx.x] = a0 + a1 + a2 + a3;
}

int gcd(int a, int b) { return b ? gcd(b, a % b) : a; }

int main() {
  const int sms = num_sms(), blocks = sms * 6, threads = 256, iters = 4096;
  float* out; CUDA_CHECK(cudaMalloc(&out, size_t(blocks) * threads * sizeof(float)));
  std::printf("32-bit words: conflict degree = gcd(stride, 32); time relative to stride 1\n");
  float base = 0.f;
  for (int st : {1, 2, 3, 4, 8, 16, 32, 33}) {
    float ms = time_ms([&] { smem_stride32<<<blocks, threads>>>(out, st, iters); }, 7);
    if (st == 1) base = ms;
    char key[32], lab[64];
    std::snprintf(key, sizeof key, "w32_stride%d", st);
    std::snprintf(lab, sizeof lab, "4-byte loads, stride %d (degree %d)", st, gcd(st, 32));
    result(key, ms / base, "x", lab);
  }
  std::printf("16-byte loads: a warp moves 512 B, so 4 wavefronts is the conflict-free minimum\n");
  for (int st : {1, 2, 3, 4, 8}) {
    float ms = time_ms([&] { smem_stride128<<<blocks, threads>>>(out, st, iters); }, 7);
    if (st == 1) base = ms;
    char key[32], lab[64];
    std::snprintf(key, sizeof key, "w128_stride%d", st);
    std::snprintf(lab, sizeof lab, "16-byte loads, stride %d float4", st);
    result(key, ms / base, "x", lab);
  }
  check("kernels ran", cudaGetLastError() == cudaSuccess);
  CUDA_CHECK(cudaFree(out));
  return finish();
}
