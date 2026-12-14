// kernels.cu - Lesson 06 hands-on: bytes in flight, vector width, grid size, spills, fused bf16 math.
// Build: nvcc -O3 -arch=sm_89 -lineinfo -Xptxas -v kernels.cu -o kernels      Run: ./kernels check|bench|occ
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <vector>
#include <cuda_runtime.h>
#include <cuda_bf16.h>

#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { \
  fprintf(stderr, "CUDA error %s at %s:%d\n", cudaGetErrorString(e_), __FILE__, __LINE__); exit(1); } } while (0)

// ---------------------------------------------------------------- 1. one-shot copy (Volkov-style Little's-law probe)
// Each thread copies exactly K elements of type T: K independent loads are in flight before the first store.
// Occupancy is forced from outside with dynamic shared memory the kernel never touches.
template <int K, class T>
__global__ void copy_oneshot(T* __restrict__ out, const T* __restrict__ in) {
  size_t base = (size_t)blockIdx.x * blockDim.x * K + threadIdx.x;
  T r[K];
#pragma unroll
  for (int k = 0; k < K; ++k) r[k] = in[base + (size_t)k * blockDim.x];
#pragma unroll
  for (int k = 0; k < K; ++k) out[base + (size_t)k * blockDim.x] = r[k];
}

// ---------------------------------------------------------------- 2. grid-stride copy, T = float / float2 / float4
template <class T>
__global__ void copy_gridstride(T* __restrict__ out, const T* __restrict__ in, size_t n) {
  for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x)
    out[i] = in[i];
}

// ---------------------------------------------------------------- 3. SwiGLU activation y = silu(g) * u in bf16
__global__ void swiglu_scalar(const __nv_bfloat16* __restrict__ g, const __nv_bfloat16* __restrict__ u,
                              __nv_bfloat16* __restrict__ y, size_t n) {          // 2-byte accesses, IEEE expf and '/'
  for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x) {
    float a = __bfloat162float(g[i]), b = __bfloat162float(u[i]);
    y[i] = __float2bfloat16(a / (1.0f + expf(-a)) * b);
  }
}
__device__ __forceinline__ float silu_fast(float a) {               // exp(-a) = exp2(-a*log2 e): FMUL + MUFU.EX2
  return __fdividef(a, 1.0f + exp2f(a * -1.4426950408889634f));     // fast divide = MUFU.RCP + FMUL
}
__global__ void swiglu_vec8(const uint4* __restrict__ g, const uint4* __restrict__ u, uint4* __restrict__ y, size_t n8) {
  for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < n8; i += (size_t)gridDim.x * blockDim.x) {
    uint4 gv = g[i], uv = u[i], yv;                                  // 16-byte loads: 8 bf16 values each
    const __nv_bfloat162* g2 = reinterpret_cast<const __nv_bfloat162*>(&gv);
    const __nv_bfloat162* u2 = reinterpret_cast<const __nv_bfloat162*>(&uv);
    __nv_bfloat162* y2 = reinterpret_cast<__nv_bfloat162*>(&yv);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      float2 a = __bfloat1622float2(g2[j]), b = __bfloat1622float2(u2[j]);
      y2[j] = __floats2bfloat162_rn(silu_fast(a.x) * b.x, silu_fast(a.y) * b.y);   // one packed convert-and-store
    }
    y[i] = yv;                                                       // 16-byte store
  }
}

// ---------------------------------------------------------------- 4. row softmax, one warp per row
// warp-shuffle reductions, exp2 with scale*log2(e) folded into one FFMA, one reciprocal per row.
__global__ void softmax_warp(const float* __restrict__ x, float* __restrict__ y, int rows, int cols, float scale) {
  int row = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32, lane = threadIdx.x & 31;
  if (row >= rows) return;
  const float* xr = x + (size_t)row * cols;
  float* yr = y + (size_t)row * cols;
  const float c = scale * 1.4426950408889634f;
  float m = -INFINITY;
  for (int j = lane; j < cols; j += 32) m = fmaxf(m, xr[j]);
  for (int o = 16; o > 0; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));   // every lane gets the max
  const float mc = m * c;
  float s = 0.f;
  for (int j = lane; j < cols; j += 32) s += exp2f(fmaf(xr[j], c, -mc));               // FFMA + MUFU.EX2
  for (int o = 16; o > 0; o >>= 1) s += __shfl_xor_sync(0xffffffffu, s, o);
  const float inv = 1.0f / s;                                                            // once per row
  for (int j = lane; j < cols; j += 32) yr[j] = exp2f(fmaf(xr[j], c, -mc)) * inv;
}
// Same result with one fewer pass over x: an online (running max + rescaled sum) statistics pass with 16-byte loads,
// then one read+write pass. Requires cols % 128 == 0.
__global__ void softmax_online_vec4(const float4* __restrict__ x, float4* __restrict__ y, int rows, int cols, float scale) {
  int row = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32, lane = threadIdx.x & 31;
  if (row >= rows) return;
  const int c4 = cols / 4;
  const float4* xr = x + (size_t)row * c4;
  float4* yr = y + (size_t)row * c4;
  const float c = scale * 1.4426950408889634f;
  float m = -INFINITY, s = 0.f;
  for (int j = lane; j < c4; j += 32) {
    float4 v = xr[j];
    float mn = fmaxf(m, fmaxf(fmaxf(v.x, v.y), fmaxf(v.z, v.w))), mc = mn * c;
    s = s * exp2f((m - mn) * c) + exp2f(fmaf(v.x, c, -mc)) + exp2f(fmaf(v.y, c, -mc))
                                + exp2f(fmaf(v.z, c, -mc)) + exp2f(fmaf(v.w, c, -mc));     // rescale once per 4 values
    m = mn;
  }
  for (int o = 16; o > 0; o >>= 1) {                // combine (max, sum) pairs across the warp
    float mo = __shfl_xor_sync(0xffffffffu, m, o), so = __shfl_xor_sync(0xffffffffu, s, o), mn = fmaxf(m, mo);
    s = s * exp2f((m - mn) * c) + so * exp2f((mo - mn) * c);
    m = mn;
  }
  const float mc = m * c, inv = 1.0f / s;
  for (int j = lane; j < c4; j += 32) {
    float4 v = xr[j];
    yr[j] = make_float4(exp2f(fmaf(v.x, c, -mc)) * inv, exp2f(fmaf(v.y, c, -mc)) * inv,
                        exp2f(fmaf(v.z, c, -mc)) * inv, exp2f(fmaf(v.w, c, -mc)) * inv);
  }
}

// One DRAM read + one DRAM write: a 256-thread block owns a row of 1024*V floats and keeps it in registers (V float4 per
// thread). Reductions: warp shuffle -> 8 partials in shared memory -> every warp re-reduces the 8 partials.
template <int V>
__global__ void __launch_bounds__(256) softmax_block_regs(const float4* __restrict__ x, float4* __restrict__ y, float scale) {
  __shared__ float red[8];
  const int t = threadIdx.x, lane = t & 31, w = t >> 5;
  const float4* xr = x + (size_t)blockIdx.x * 256 * V;
  float4* yr = y + (size_t)blockIdx.x * 256 * V;
  const float c = scale * 1.4426950408889634f;
  float4 v[V];
  float m = -INFINITY;
#pragma unroll
  for (int k = 0; k < V; ++k) { v[k] = xr[k * 256 + t]; m = fmaxf(m, fmaxf(fmaxf(v[k].x, v[k].y), fmaxf(v[k].z, v[k].w))); }
  for (int o = 16; o > 0; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));
  if (lane == 0) red[w] = m;
  __syncthreads();
  m = red[lane & 7];
  for (int o = 4; o > 0; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));   // row max in every thread
  __syncthreads();
  const float mc = m * c;
  float s = 0.f;
#pragma unroll
  for (int k = 0; k < V; ++k) {
    v[k] = make_float4(exp2f(fmaf(v[k].x, c, -mc)), exp2f(fmaf(v[k].y, c, -mc)), exp2f(fmaf(v[k].z, c, -mc)), exp2f(fmaf(v[k].w, c, -mc)));
    s += (v[k].x + v[k].y) + (v[k].z + v[k].w);
  }
  for (int o = 16; o > 0; o >>= 1) s += __shfl_xor_sync(0xffffffffu, s, o);
  if (lane == 0) red[w] = s;
  __syncthreads();
  s = red[lane & 7];
  for (int o = 4; o > 0; o >>= 1) s += __shfl_xor_sync(0xffffffffu, s, o);
  const float inv = 1.0f / s;
#pragma unroll
  for (int k = 0; k < V; ++k) yr[k * 256 + t] = make_float4(v[k].x * inv, v[k].y * inv, v[k].z * inv, v[k].w * inv);
}

// ---------------------------------------------------------------- 5. register pressure: same body, three register budgets
#define ACC 64
__device__ __forceinline__ void heavy_body(const float* __restrict__ in, float* __restrict__ out, int n) {
  float acc[ACC];                                    // 64 accumulators stay live across the loop
#pragma unroll
  for (int j = 0; j < ACC; ++j) acc[j] = 0.f;
  for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) {
    float v = in[i];
#pragma unroll
    for (int j = 0; j < ACC; ++j) acc[j] = fmaf(acc[j], v, 0.001f * j);
  }
  float s = 0.f;
#pragma unroll
  for (int j = 0; j < ACC; ++j) s += acc[j];
  out[blockIdx.x * blockDim.x + threadIdx.x] = s;
}
__global__ void heavy_free(const float* __restrict__ in, float* __restrict__ out, int n) { heavy_body(in, out, n); }
__global__ void __launch_bounds__(256, 6) heavy_lb(const float* __restrict__ in, float* __restrict__ out, int n) {
  heavy_body(in, out, n);                            // 6 x 256 threads must fit an Ada SM -> <= 40 registers
}
__global__ void __maxnreg__(32) heavy_cap32(const float* __restrict__ in, float* __restrict__ out, int n) {
  heavy_body(in, out, n);
}

// ================================================================ host side
static float time_ms(void (*launch)(void*), void* ctx, int reps = 15) {
  launch(ctx); CK(cudaGetLastError()); CK(cudaDeviceSynchronize());     // warm-up
  cudaEvent_t a, b; CK(cudaEventCreate(&a)); CK(cudaEventCreate(&b));
  CK(cudaEventRecord(a));
  for (int r = 0; r < reps; ++r) launch(ctx);
  CK(cudaEventRecord(b)); CK(cudaEventSynchronize(b));
  float ms; CK(cudaEventElapsedTime(&ms, a, b));
  CK(cudaEventDestroy(a)); CK(cudaEventDestroy(b));
  return ms / reps;
}
struct Ctx { void *a, *b, *c; size_t n; int grid, block; size_t smem; };
static int sm_count() { int d, s; CK(cudaGetDevice(&d)); CK(cudaDeviceGetAttribute(&s, cudaDevAttrMultiProcessorCount, d)); return s; }

template <int K, class T> static void L_oneshot(void* p) { Ctx* c = (Ctx*)p;
  copy_oneshot<K, T><<<c->grid, c->block, c->smem>>>((T*)c->b, (const T*)c->a); }
template <class T> static void L_grid(void* p) { Ctx* c = (Ctx*)p;
  copy_gridstride<T><<<c->grid, c->block>>>((T*)c->b, (const T*)c->a, c->n); }
static void L_sw_scalar(void* p) { Ctx* c = (Ctx*)p;
  swiglu_scalar<<<c->grid, c->block>>>((const __nv_bfloat16*)c->a, (const __nv_bfloat16*)c->b, (__nv_bfloat16*)c->c, c->n); }
static void L_sw_vec(void* p) { Ctx* c = (Ctx*)p;
  swiglu_vec8<<<c->grid, c->block>>>((const uint4*)c->a, (const uint4*)c->b, (uint4*)c->c, c->n / 8); }
static void L_heavy_free(void* p) { Ctx* c = (Ctx*)p; heavy_free<<<c->grid, c->block>>>((const float*)c->a, (float*)c->b, (int)c->n); }
static void L_heavy_lb(void* p) { Ctx* c = (Ctx*)p; heavy_lb<<<c->grid, c->block>>>((const float*)c->a, (float*)c->b, (int)c->n); }
static void L_heavy_cap(void* p) { Ctx* c = (Ctx*)p; heavy_cap32<<<c->grid, c->block>>>((const float*)c->a, (float*)c->b, (int)c->n); }

template <int K, class T> static void bench_oneshot(const char* name, void* a, void* b, size_t bytes, float peak) {
  Ctx c{a, b, nullptr, bytes / sizeof(T), 0, 128, 0};
  c.grid = (int)(c.n / ((size_t)c.block * K));
  CK(cudaFuncSetAttribute(copy_oneshot<K, T>, cudaFuncAttributeMaxDynamicSharedMemorySize, 99 * 1024));
  for (int bps : {1, 2, 3, 4, 6, 12}) {                    // resident 128-thread blocks per SM we want
    c.smem = (bps == 12) ? 0 : (size_t)(100 * 1024 / bps - 1024 - 128);
    int nb = 0; CK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&nb, copy_oneshot<K, T>, c.block, c.smem));
    float ms = time_ms(L_oneshot<K, T>, &c);
    double gbs = 2.0 * bytes / (ms * 1e-3) / 1e9;
    printf("BENCH,oneshot,%s,%d,%.4f,%.1f,%.3f\n", name, (int)(K * sizeof(T)), nb * 4 / 48.0, gbs, gbs / peak);
  }
}
template <class T> static void bench_grid(const char* name, void* a, void* b, size_t bytes, float peak) {
  int sms = sm_count(), bpsm = 0;
  CK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&bpsm, copy_gridstride<T>, 256, 0));
  for (double waves : {0.125, 0.5, 1.0, 4.0, 32.0}) {     // grid size in units of "one full wave of resident blocks"
    Ctx c{a, b, nullptr, bytes / sizeof(T), (int)(waves * sms * bpsm), 256, 0};
    float ms = time_ms(L_grid<T>, &c);
    double gbs = 2.0 * bytes / (ms * 1e-3) / 1e9;
    printf("BENCH,gridstride,%s,%d,%.3f,%.1f,%.3f\n", name, (int)sizeof(T), waves, gbs, gbs / peak);
  }
}

static float bf2f(uint16_t h) { uint32_t u = (uint32_t)h << 16; float f; memcpy(&f, &u, 4); return f; }
static uint16_t f2bf(float f) { uint32_t u; memcpy(&u, &f, 4); u += 0x7fff + ((u >> 16) & 1); return (uint16_t)(u >> 16); }

static int run_check() {
  int bad = 0;
  // copies
  const size_t n = 1 << 22; std::vector<float> h(n), r(n);
  for (size_t i = 0; i < n; ++i) h[i] = (float)((i * 2654435761u) % 1000003) * 1e-3f;
  float *a, *b; CK(cudaMalloc(&a, n * 4)); CK(cudaMalloc(&b, n * 4)); CK(cudaMemcpy(a, h.data(), n * 4, cudaMemcpyHostToDevice));
  auto check_copy = [&](const char* name) {
    CK(cudaDeviceSynchronize()); CK(cudaMemcpy(r.data(), b, n * 4, cudaMemcpyDeviceToHost));
    bool ok = memcmp(r.data(), h.data(), n * 4) == 0; bad += !ok;
    printf("CHECK,%s,%s,0\n", name, ok ? "OK" : "FAIL"); CK(cudaMemset(b, 0, n * 4)); };
  copy_oneshot<1, float><<<n / 128, 128>>>(b, a); check_copy("oneshot_float_x1");
  copy_oneshot<4, float><<<n / 512, 128>>>(b, a); check_copy("oneshot_float_x4");
  copy_oneshot<2, float4><<<n / 4 / 256, 128>>>((float4*)b, (const float4*)a); check_copy("oneshot_float4_x2");
  copy_gridstride<float><<<29, 256>>>(b, a, n); check_copy("gridstride_float");
  copy_gridstride<float4><<<300, 256>>>((float4*)b, (const float4*)a, n / 4); check_copy("gridstride_float4");
  // SwiGLU (bf16)
  std::vector<uint16_t> g(n), u(n), y1(n), y2(n);
  for (size_t i = 0; i < n; ++i) { g[i] = f2bf(((float)(i % 2001) - 1000.f) * 0.006f); u[i] = f2bf(((float)(i % 977) - 488.f) * 0.004f); }
  uint16_t *dg, *du, *dy; CK(cudaMalloc(&dg, n * 2)); CK(cudaMalloc(&du, n * 2)); CK(cudaMalloc(&dy, n * 2));
  CK(cudaMemcpy(dg, g.data(), n * 2, cudaMemcpyHostToDevice)); CK(cudaMemcpy(du, u.data(), n * 2, cudaMemcpyHostToDevice));
  swiglu_scalar<<<240, 256>>>((const __nv_bfloat16*)dg, (const __nv_bfloat16*)du, (__nv_bfloat16*)dy, n);
  CK(cudaDeviceSynchronize()); CK(cudaMemcpy(y1.data(), dy, n * 2, cudaMemcpyDeviceToHost));
  swiglu_vec8<<<240, 256>>>((const uint4*)dg, (const uint4*)du, (uint4*)dy, n / 8);
  CK(cudaDeviceSynchronize()); CK(cudaMemcpy(y2.data(), dy, n * 2, cudaMemcpyDeviceToHost));
  double e1 = 0, e2 = 0;
  for (size_t i = 0; i < n; ++i) {
    double a0 = bf2f(g[i]), ref = a0 / (1.0 + std::exp(-a0)) * bf2f(u[i]), tol = 1e-2 * std::fabs(ref) + 1e-3;
    e1 = std::fmax(e1, std::fabs(bf2f(y1[i]) - ref) / tol); e2 = std::fmax(e2, std::fabs(bf2f(y2[i]) - ref) / tol);
  }
  printf("CHECK,swiglu_scalar,%s,%.3g\n", e1 <= 1 ? "OK" : "FAIL", e1); bad += e1 > 1;
  printf("CHECK,swiglu_vec8,%s,%.3g\n", e2 <= 1 ? "OK" : "FAIL", e2); bad += e2 > 1;
  // softmax
  const int rows = 333, cmax = 1024; std::vector<float> x(rows * cmax), ys(rows * cmax);
  for (int i = 0; i < rows * cmax; ++i) x[i] = (float)((i * 7919) % 2003) * 0.01f - 10.f;
  float *dx, *dys; CK(cudaMalloc(&dx, x.size() * 4)); CK(cudaMalloc(&dys, x.size() * 4));
  CK(cudaMemcpy(dx, x.data(), x.size() * 4, cudaMemcpyHostToDevice));
  auto softmax_err = [&](int cols) {      // max error relative to a 1e-5 tolerance, double-precision reference
    CK(cudaDeviceSynchronize()); CK(cudaMemcpy(ys.data(), dys, (size_t)rows * cols * 4, cudaMemcpyDeviceToHost));
    double es = 0;
    for (int rr = 0; rr < rows; ++rr) {
      double m = -1e30, s = 0; for (int j = 0; j < cols; ++j) m = std::fmax(m, 0.125 * x[rr * cols + j]);
      for (int j = 0; j < cols; ++j) s += std::exp(0.125 * x[rr * cols + j] - m);
      for (int j = 0; j < cols; ++j) { double ref = std::exp(0.125 * x[rr * cols + j] - m) / s;
        es = std::fmax(es, std::fabs(ys[rr * cols + j] - ref) / (1e-5 * ref + 1e-9)); }
    }
    return es; };
  softmax_warp<<<(rows + 7) / 8, 256>>>(dx, dys, rows, 1000, 0.125f);
  double es = softmax_err(1000);
  printf("CHECK,softmax_warp,%s,%.3g\n", es <= 1 ? "OK" : "FAIL", es); bad += es > 1;
  softmax_online_vec4<<<(rows + 7) / 8, 256>>>((const float4*)dx, (float4*)dys, rows, cmax, 0.125f);
  es = softmax_err(cmax);
  printf("CHECK,softmax_online_vec4,%s,%.3g\n", es <= 1 ? "OK" : "FAIL", es); bad += es > 1;
  softmax_block_regs<1><<<rows, 256>>>((const float4*)dx, (float4*)dys, 0.125f);
  es = softmax_err(cmax);
  printf("CHECK,softmax_block_regs,%s,%.3g\n", es <= 1 ? "OK" : "FAIL", es); bad += es > 1;
  // register budgets: all three variants must agree
  std::vector<float> o1(256 * 58 * 6), o2(o1.size()), o3(o1.size()); float* dout; CK(cudaMalloc(&dout, o1.size() * 4));
  heavy_free<<<58 * 6, 256>>>(a, dout, 1 << 20); CK(cudaMemcpy(o1.data(), dout, o1.size() * 4, cudaMemcpyDeviceToHost));
  heavy_lb<<<58 * 6, 256>>>(a, dout, 1 << 20); CK(cudaMemcpy(o2.data(), dout, o2.size() * 4, cudaMemcpyDeviceToHost));
  heavy_cap32<<<58 * 6, 256>>>(a, dout, 1 << 20); CK(cudaMemcpy(o3.data(), dout, o3.size() * 4, cudaMemcpyDeviceToHost));
  bool hok = memcmp(o1.data(), o2.data(), o1.size() * 4) == 0 && memcmp(o1.data(), o3.data(), o1.size() * 4) == 0;
  printf("CHECK,heavy_variants_agree,%s,0\n", hok ? "OK" : "FAIL"); bad += !hok;
  CK(cudaFree(a)); CK(cudaFree(b)); CK(cudaFree(dg)); CK(cudaFree(du)); CK(cudaFree(dy)); CK(cudaFree(dx)); CK(cudaFree(dys)); CK(cudaFree(dout));
  return bad;
}

static void run_occ() {   // cudaOccupancyMaxActiveBlocksPerMultiprocessor vs our calculator (test_t06_occupancy.py)
  struct K { const char* name; const void* fn; } ks[] = {
    {"copy_oneshot_f1", (const void*)copy_oneshot<1, float>}, {"heavy_free", (const void*)heavy_free},
    {"heavy_lb", (const void*)heavy_lb}, {"heavy_cap32", (const void*)heavy_cap32}, {"softmax_warp", (const void*)softmax_warp}};
  for (auto& k : ks) {
    cudaFuncAttributes at; CK(cudaFuncGetAttributes(&at, k.fn));
    CK(cudaFuncSetAttribute(k.fn, cudaFuncAttributeMaxDynamicSharedMemorySize, 99 * 1024 - (int)at.sharedSizeBytes));
    for (int t : {32, 64, 96, 128, 192, 256, 384, 512, 640, 768, 1024}) {
      if (t > at.maxThreadsPerBlock) continue;
      for (int smem : {0, 4096, 20000, 33 * 1024, 50 * 1024, 98 * 1024}) {
        int nb = -1; cudaError_t e = cudaOccupancyMaxActiveBlocksPerMultiprocessor(&nb, k.fn, t, smem);
        if (e != cudaSuccess) { cudaGetLastError(); nb = 0; }
        printf("OCC,%s,%d,%d,%d,%d,%d\n", k.name, at.numRegs, (int)at.sharedSizeBytes, t, smem, nb);
      }
    }
  }
}

static void run_bench() {
  cudaDeviceProp p; CK(cudaGetDeviceProperties(&p, 0));
  int memclk_khz = 0, busw = 0;
  CK(cudaDeviceGetAttribute(&memclk_khz, cudaDevAttrMemoryClockRate, 0));
  CK(cudaDeviceGetAttribute(&busw, cudaDevAttrGlobalMemoryBusWidth, 0));
  const float peak = 2.0f * memclk_khz * 1e3f * (busw / 8) / 1e9f;     // GB/s, DDR
  printf("INFO,%s,sms=%d,peak_GBps=%.1f,l2_MB=%.1f\n", p.name, p.multiProcessorCount, peak, p.l2CacheSize / 1048576.0);
  const size_t bytes = 128ull << 20;                                 // 128 MiB per buffer (L2 is 48 MiB)
  void *a, *b, *c; CK(cudaMalloc(&a, bytes)); CK(cudaMalloc(&b, bytes)); CK(cudaMalloc(&c, bytes));
  CK(cudaMemset(a, 1, bytes)); CK(cudaMemset(b, 2, bytes));
  bench_oneshot<1, float>("float x1", a, b, bytes, peak);
  bench_oneshot<2, float>("float x2", a, b, bytes, peak);
  bench_oneshot<4, float>("float x4", a, b, bytes, peak);
  bench_oneshot<1, float4>("float4 x1", a, b, bytes, peak);
  bench_oneshot<4, float4>("float4 x4", a, b, bytes, peak);
  bench_grid<float>("float", a, b, bytes, peak);
  bench_grid<float4>("float4", a, b, bytes, peak);
  {   // SwiGLU: 3 bf16 arrays of n elements -> 6 bytes per element
    size_t n = bytes / 2; int sms = p.multiProcessorCount, bp = 0;
    CK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&bp, swiglu_vec8, 256, 0));
    Ctx cs{a, b, c, n, sms * bp * 4, 256, 0};
    float m1 = time_ms(L_sw_scalar, &cs), m2 = time_ms(L_sw_vec, &cs);
    printf("BENCH,swiglu,scalar,2,0,%.1f,%.3f\n", 3.0 * bytes / (m1 * 1e-3) / 1e9, 3.0 * bytes / (m1 * 1e-3) / 1e9 / peak);
    printf("BENCH,swiglu,vec8,16,0,%.1f,%.3f\n", 3.0 * bytes / (m2 * 1e-3) / 1e9, 3.0 * bytes / (m2 * 1e-3) / 1e9 / peak);
  }
  {   // register budgets: same arithmetic, different caps (time in ms; occupancy from the API)
    Ctx ch{a, b, nullptr, 1 << 24, p.multiProcessorCount * 6, 256, 0};
    void (*fs[])(void*) = {L_heavy_free, L_heavy_lb, L_heavy_cap};
    const void* ks[] = {(const void*)heavy_free, (const void*)heavy_lb, (const void*)heavy_cap32};
    const char* nm[] = {"free", "launch_bounds_256_6", "maxnreg_32"};
    for (int i = 0; i < 3; ++i) {
      cudaFuncAttributes at; CK(cudaFuncGetAttributes(&at, ks[i])); int nb = 0;
      CK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&nb, ks[i], 256, 0));
      float ms = time_ms(fs[i], &ch, 5);
      printf("BENCH,regs,%s,%d,%.3f,%.3f,%d\n", nm[i], at.numRegs, nb * 8 / 48.0, ms, (int)at.localSizeBytes);
    }
  }
  {   // softmax: count the DRAM passes. "useful" bytes = one read + one write of the matrix.
    CK(cudaMemset(a, 0, bytes));
    for (int cols : {1024, 16384}) {
      struct S { float *x, *y; int rows, cols; } s{(float*)a, (float*)b, (int)(bytes / 4 / cols), cols};
      auto L1 = [](void* q) { S* s = (S*)q; softmax_warp<<<(s->rows + 7) / 8, 256>>>(s->x, s->y, s->rows, s->cols, 0.125f); };
      auto L2 = [](void* q) { S* s = (S*)q;
        softmax_online_vec4<<<(s->rows + 7) / 8, 256>>>((const float4*)s->x, (float4*)s->y, s->rows, s->cols, 0.125f); };
      auto L3 = [](void* q) { S* s = (S*)q;
        if (s->cols == 1024) softmax_block_regs<1><<<s->rows, 256>>>((const float4*)s->x, (float4*)s->y, 0.125f);
        else softmax_block_regs<16><<<s->rows, 256>>>((const float4*)s->x, (float4*)s->y, 0.125f); };
      void (*fs[])(void*) = {L1, L2, L3};
      const char* nm[] = {"3pass_warp", "2pass_online_vec4", "1pass_block_regs"};
      for (int i = 0; i < 3; ++i) {
        float ms = time_ms(fs[i], &s);
        double gbs = 2.0 * bytes / (ms * 1e-3) / 1e9;
        printf("BENCH,softmax,%s,%d,0,%.1f,%.3f\n", nm[i], cols, gbs, gbs / peak);
      }
    }
  }
  CK(cudaFree(a)); CK(cudaFree(b)); CK(cudaFree(c));
}

int main(int argc, char** argv) {
  const char* mode = argc > 1 ? argv[1] : "check";
  if (!strcmp(mode, "check")) { int bad = run_check(); printf("CHECKS_DONE,%d\n", bad); return bad ? 1 : 0; }
  if (!strcmp(mode, "occ")) { run_occ(); return 0; }
  if (!strcmp(mode, "bench")) { run_bench(); return 0; }
  fprintf(stderr, "usage: kernels check|bench|occ\n"); return 2;
}
