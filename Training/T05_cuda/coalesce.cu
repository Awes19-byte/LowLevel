// coalesce.cu -- B4: coalescing, alignment and vector width.
//   (1) strided reads: lane i reads in[i * stride]; a warp touches min(32, 4*stride) 32-byte sectors
//   (2) misaligned reads: in[i + offset]
//   (3) 4-, 8- and 16-byte loads per thread, at full and at very low occupancy (Little's law)
//   nvcc -O3 -arch=sm_89 coalesce.cu -o coalesce && ./coalesce
#include "t05_common.cuh"

// Read-only kernels (one float written per thread at the end), so DRAM *reads* dominate the time.
// Lane i reads in[i * stride]: a warp touches min(32, 4 * stride) 32-byte sectors to use 128 bytes.
__global__ void read_stride(float* __restrict__ out, const float* __restrict__ in, int stride, size_t n) {
  float acc = 0.f;
  for (size_t i = blockIdx.x * size_t(blockDim.x) + threadIdx.x; i < n; i += size_t(blockDim.x) * gridDim.x)
    acc += in[i * stride];
  out[blockIdx.x * blockDim.x + threadIdx.x] = acc;
}
__global__ void read_offset(float* __restrict__ out, const float* __restrict__ in, int offset, size_t n) {
  float acc = 0.f;
  for (size_t i = blockIdx.x * size_t(blockDim.x) + threadIdx.x; i < n; i += size_t(blockDim.x) * gridDim.x)
    acc += in[i + offset];                               // the whole warp is shifted off the sector grid
  out[blockIdx.x * blockDim.x + threadIdx.x] = acc;
}
template <class T>                                       // grid-stride copy with T = float, float2 or float4
__global__ void copy_vec(T* __restrict__ out, const T* __restrict__ in, size_t n) {
  for (size_t i = blockIdx.x * size_t(blockDim.x) + threadIdx.x; i < n; i += size_t(blockDim.x) * gridDim.x)
    out[i] = in[i];
}

int main() {
  const size_t span = size_t(1) << 27;                    // 512 MiB of floats: far larger than the 48 MB L2
  const int sms = num_sms(), B = sms * 6, T = 256;        // 6 x 256 threads = a full Ada SM (1,536 threads)
  float *in, *out;
  CUDA_CHECK(cudaMalloc(&in, span * sizeof(float) + 1024));
  CUDA_CHECK(cudaMalloc(&out, size_t(64) << 20));
  CUDA_CHECK(cudaMemset(in, 0, span * sizeof(float) + 1024));

  // (1) stride sweep over the same 512 MiB span: useful bytes = 4 per element actually used
  for (int st : {1, 2, 4, 8, 16, 32}) {
    const size_t n = span / st;
    float ms = time_ms([&] { read_stride<<<B, T>>>(out, in, st, n); }, 9);
    int sectors = st >= 8 ? 32 : 4 * st;
    char key[32], lab[96];
    std::snprintf(key, sizeof key, "stride%d", st);
    std::snprintf(lab, sizeof lab, "stride %d: %d sectors/request, ideal efficiency %.1f%%", st, sectors, 400.0 / sectors);
    result(key, 4.0 * n / ms / 1e6, "GB/s", lab);
  }
  // (2) misalignment: shift every warp by a few words (one extra sector per request at most)
  for (int off : {0, 1, 8, 32}) {
    float ms = time_ms([&] { read_offset<<<B, T>>>(out, in, off, span - 64); }, 9);
    char key[32], lab[64];
    std::snprintf(key, sizeof key, "offset%d", off);
    std::snprintf(lab, sizeof lab, "offset %d words (%d bytes)", off, 4 * off);
    result(key, 4.0 * (span - 64) / ms / 1e6, "GB/s", lab);
  }
  // (3) vector width: copy 64 MiB with float / float2 / float4, at full occupancy and with 1 small block per SM
  const size_t bytes = size_t(64) << 20;
  struct Cfg { const char* tag; int blocks, threads; } cfgs[] = {{"full", sms * 24, 256}, {"low", sms, 128}};
  for (const Cfg& c : cfgs) {
    float t1 = time_ms([&] { copy_vec<float><<<c.blocks, c.threads>>>(out, in, bytes / 4); });
    float t2 = time_ms([&] { copy_vec<float2><<<c.blocks, c.threads>>>((float2*)out, (const float2*)in, bytes / 8); });
    float t4 = time_ms([&] { copy_vec<float4><<<c.blocks, c.threads>>>((float4*)out, (const float4*)in, bytes / 16); });
    char k1[32], k2[32], k4[32];
    std::snprintf(k1, sizeof k1, "vec4B_%s", c.tag); std::snprintf(k2, sizeof k2, "vec8B_%s", c.tag);
    std::snprintf(k4, sizeof k4, "vec16B_%s", c.tag);
    result(k1, 2.0 * bytes / t1 / 1e6, "GB/s", c.blocks == sms ? "float loads, 4 warps per SM" : "float loads, full occupancy");
    result(k2, 2.0 * bytes / t2 / 1e6, "GB/s", c.blocks == sms ? "float2 loads, 4 warps per SM" : "float2 loads, full occupancy");
    result(k4, 2.0 * bytes / t4 / 1e6, "GB/s", c.blocks == sms ? "float4 loads, 4 warps per SM" : "float4 loads, full occupancy");
  }
  check("kernels ran", cudaGetLastError() == cudaSuccess);
  CUDA_CHECK(cudaFree(in)); CUDA_CHECK(cudaFree(out));
  return finish();
}
