// snippets.cu - tiny kernels whose SASS sass_probe.py inspects (compile only: nvcc -cubin -arch=sm_89 -O3).
#include <cuda_bf16.h>
#define I (blockIdx.x * blockDim.x + threadIdx.x)

// exponentials: IEEE expf vs exp2f with a folded constant vs the fast intrinsic
extern "C" __global__ void k_expf(const float* x, float* y) { y[I] = expf(x[I]); }
extern "C" __global__ void k_exp2f_folded(const float* x, float* y, float scale_log2e) { y[I] = exp2f(x[I] * scale_log2e); }
extern "C" __global__ void k_fast_expf(const float* x, float* y) { y[I] = __expf(x[I]); }

// division: IEEE '/' vs fast divide vs one reciprocal reused for many multiplies
extern "C" __global__ void k_div(const float* x, const float* d, float* y) { y[I] = x[I] / d[I]; }
extern "C" __global__ void k_fdividef(const float* x, const float* d, float* y) { y[I] = __fdividef(x[I], d[I]); }
extern "C" __global__ void k_rcp_reuse(const float4* x, const float* d, float4* y) {
  float r = 1.0f / d[blockIdx.x];                              // one IEEE reciprocal per row ...
  float4 v = x[I]; y[I] = make_float4(v.x * r, v.y * r, v.z * r, v.w * r);   // ... then cheap multiplies
}

// packed bf16x2 math vs two scalar bf16 FMAs
extern "C" __global__ void k_bf16x2(const __nv_bfloat162* a, const __nv_bfloat162* b, __nv_bfloat162* c) {
  c[I] = __hfma2(a[I], b[I], c[I]);
}
extern "C" __global__ void k_bf16_scalar(const __nv_bfloat16* a, const __nv_bfloat16* b, __nv_bfloat16* c) {
  int i = 2 * I; c[i] = __hfma(a[i], b[i], c[i]); c[i + 1] = __hfma(a[i + 1], b[i + 1], c[i + 1]);
}

// load width: 4-byte vs 16-byte accesses
extern "C" __global__ void k_load32(const float* x, float* y) { y[I] = 2.0f * x[I]; }
extern "C" __global__ void k_load128(const float4* x, float4* y) {
  float4 v = x[I]; y[I] = make_float4(2.0f * v.x, 2.0f * v.y, 2.0f * v.z, 2.0f * v.w);
}

// the classic unexpected conversion: a double literal promotes float math to FP64
extern "C" __global__ void k_double_literal(const float* x, float* y) { y[I] = x[I] * 1.1; }
extern "C" __global__ void k_float_literal(const float* x, float* y) { y[I] = x[I] * 1.1f; }

// warp-shuffle butterfly reduction
extern "C" __global__ void k_warp_sum(const float* x, float* y) {
  float v = x[I];
  for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
  if ((threadIdx.x & 31) == 0) y[I / 32] = v;
}

// a per-thread array indexed at run time: small ones become register select chains, this one lives in local memory
// (ptxas -v reports a 512-byte stack frame but "0 bytes spill stores": local memory that is not a spill)
extern "C" __global__ void k_dynamic_index(const float* x, const int* idx, float* y) {
  float a[128];
#pragma unroll
  for (int j = 0; j < 128; ++j) a[j] = x[I * 128 + j];  // data-dependent values: cannot be constant-folded
  y[I] = a[idx[I] & 127] + a[idx[I + 1] & 127];       // run-time index
}
