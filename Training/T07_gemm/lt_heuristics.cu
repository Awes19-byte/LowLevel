// lt_heuristics.cu -- ask cuBLASLt for its top-N algorithms for one GEMM, time each one, pin the winner.
// Lesson 07 (C21). Build: nvcc -O2 -arch=sm_89 lt_heuristics.cu -lcublasLt -o lt_heuristics
// Run:   ./lt_heuristics M N K [N_ALGOS=8] [WORKSPACE_MIB=32]      (column-major D[MxN] = A[MxK] * B[KxN], bf16)
#include <cublasLt.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <vector>

#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { \
  printf("CUDA error %s at line %d\n", cudaGetErrorString(e_), __LINE__); return 1; } } while (0)
#define LT(x) do { cublasStatus_t s_ = (x); if (s_ != CUBLAS_STATUS_SUCCESS) { \
  printf("cuBLASLt status %d at line %d\n", (int)s_, __LINE__); return 1; } } while (0)

// enum value -> name, copied from cublasLt.h (cublasLtMatmulTile_t / cublasLtMatmulStages_t)
static const char* TILE[] = {"undef","8x8","8x16","16x8","8x32","16x16","32x8","8x64","16x32","32x16","64x8","32x32",
  "32x64","64x32","32x128","64x64","128x32","64x128","128x64","64x256","128x128","256x64","64x512","128x256",
  "256x128","512x64","64x96","96x64","96x128","128x160","160x128","192x128","128x192","128x96","32x256","256x32"};
static const char* STAGES[] = {"undef","16x1","16x2","16x3","16x4","16x5","16x6","32x1","32x2","32x3","32x4","32x5",
  "32x6","64x1","64x2","64x3","64x4","64x5","64x6","128x1","128x2","128x3","128x4","128x5","128x6","32x10","8x4",
  "16x10","8x5","?","?","8x3","8xAUTO","16xAUTO","32xAUTO","64xAUTO","128xAUTO"};
static const char* name(const char* const* t, unsigned n, unsigned v) { return v < n ? t[v] : "?"; }

static unsigned cfg(const cublasLtMatmulAlgo_t& a, cublasLtMatmulAlgoConfigAttributes_t attr) {
  unsigned v = 0; size_t written = 0;
  cublasLtMatmulAlgoConfigGetAttribute(&a, attr, &v, sizeof(v), &written);
  return v;
}

int main(int argc, char** argv) {
  const int m = argc > 1 ? atoi(argv[1]) : 6144, n = argc > 2 ? atoi(argv[2]) : 2560;
  const int k = argc > 3 ? atoi(argv[3]) : 512, want = argc > 4 ? atoi(argv[4]) : 8;
  size_t ws_bytes = (size_t)(argc > 5 ? atoi(argv[5]) : 32) << 20;   // the heuristic only returns algos that fit
  printf("cuBLASLt version %zu, GEMM %d x %d x %d bf16, workspace %zu MiB\n", cublasLtGetVersion(), m, n, k, ws_bytes >> 20);

  std::vector<__nv_bfloat16> hA((size_t)m * k), hB((size_t)k * n);
  srand(0);
  for (auto& v : hA) v = __float2bfloat16((rand() / (float)RAND_MAX - 0.5f) * 2.f);
  for (auto& v : hB) v = __float2bfloat16((rand() / (float)RAND_MAX - 0.5f) * 2.f);
  __nv_bfloat16 *A, *B, *C; void* ws = nullptr;
  CK(cudaMalloc(&A, hA.size() * 2)); CK(cudaMalloc(&B, hB.size() * 2)); CK(cudaMalloc(&C, (size_t)m * n * 2));
  if (ws_bytes) CK(cudaMalloc(&ws, ws_bytes));
  CK(cudaMemcpy(A, hA.data(), hA.size() * 2, cudaMemcpyHostToDevice));
  CK(cudaMemcpy(B, hB.data(), hB.size() * 2, cudaMemcpyHostToDevice));

  cublasLtHandle_t lt; LT(cublasLtCreate(&lt));
  cublasLtMatmulDesc_t op; LT(cublasLtMatmulDescCreate(&op, CUBLAS_COMPUTE_32F, CUDA_R_32F));
  cublasLtMatrixLayout_t la, lb, lc;
  LT(cublasLtMatrixLayoutCreate(&la, CUDA_R_16BF, m, k, m));
  LT(cublasLtMatrixLayoutCreate(&lb, CUDA_R_16BF, k, n, k));
  LT(cublasLtMatrixLayoutCreate(&lc, CUDA_R_16BF, m, n, m));
  cublasLtMatmulPreference_t pref; LT(cublasLtMatmulPreferenceCreate(&pref));
  LT(cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &ws_bytes, sizeof(ws_bytes)));

  // 1. The heuristic: up to `want` algorithms, "ordered in increasing estimated compute time".
  std::vector<cublasLtMatmulHeuristicResult_t> res(want); int got = 0;
  LT(cublasLtMatmulAlgoGetHeuristic(lt, op, la, lb, lc, lc, pref, want, res.data(), &got));

  // 2. Time every candidate: warm the GPU to steady clocks first (laptop GPUs idle near 200 MHz), then take the
  //    median of 7 batches of 20 back-to-back launches (no host sync inside a batch).
  const float alpha = 1.f, beta = 0.f; cudaEvent_t e0, e1; CK(cudaEventCreate(&e0)); CK(cudaEventCreate(&e1));
  if (got > 0 && res[0].state == CUBLAS_STATUS_SUCCESS)
    for (int w = 0; w < 300; ++w)
      LT(cublasLtMatmul(lt, op, &alpha, A, la, B, lb, &beta, C, lc, C, lc, &res[0].algo, ws, ws_bytes, 0));
  CK(cudaDeviceSynchronize());
  int best = -1; float best_us = 1e30f;
  for (int i = 0; i < got; ++i) {
    if (res[i].state != CUBLAS_STATUS_SUCCESS) continue;
    for (int w = 0; w < 10; ++w)
      LT(cublasLtMatmul(lt, op, &alpha, A, la, B, lb, &beta, C, lc, C, lc, &res[i].algo, ws, ws_bytes, 0));
    std::vector<float> t(7);
    for (auto& ms : t) {
      CK(cudaEventRecord(e0));
      for (int r = 0; r < 20; ++r)
        LT(cublasLtMatmul(lt, op, &alpha, A, la, B, lb, &beta, C, lc, C, lc, &res[i].algo, ws, ws_bytes, 0));
      CK(cudaEventRecord(e1)); CK(cudaEventSynchronize(e1)); CK(cudaEventElapsedTime(&ms, e0, e1));
      ms /= 20.f;
    }
    std::sort(t.begin(), t.end());
    const float us = t[t.size() / 2] * 1e3f;
    printf("rank %d: algoId=%u tile=%s stages=%s splitK=%u reduction=%u swizzle=%u waves=%.2f ws=%zu  %.1f us  %.1f TFLOP/s\n",
           i, cfg(res[i].algo, CUBLASLT_ALGO_CONFIG_ID), name(TILE, 36, cfg(res[i].algo, CUBLASLT_ALGO_CONFIG_TILE_ID)),
           name(STAGES, 37, cfg(res[i].algo, CUBLASLT_ALGO_CONFIG_STAGES_ID)), cfg(res[i].algo, CUBLASLT_ALGO_CONFIG_SPLITK_NUM),
           cfg(res[i].algo, CUBLASLT_ALGO_CONFIG_REDUCTION_SCHEME), cfg(res[i].algo, CUBLASLT_ALGO_CONFIG_CTA_SWIZZLING),
           res[i].wavesCount, res[i].workspaceSize, us, 2.0 * m * n * k / (us * 1e-6) / 1e12);
    if (us < best_us) { best_us = us; best = i; }
  }
  if (best < 0) { printf("no usable algorithm\n"); return 1; }
  printf("heuristic #0 vs fastest: rank %d is fastest (%.1f us)\n", best, best_us);

  // 3. Pin: the 64-byte descriptor "can be trivially serialized and later restored for use with the same
  //    version of cuBLAS library" (cublasLt.h). Save it, reload it, and validate it with AlgoCheck.
  FILE* f = fopen("pinned_algo.bin", "wb"); fwrite(&res[best].algo, sizeof(cublasLtMatmulAlgo_t), 1, f); fclose(f);
  cublasLtMatmulAlgo_t pinned; f = fopen("pinned_algo.bin", "rb");
  if (fread(&pinned, sizeof(pinned), 1, f) != 1) { printf("read failed\n"); return 1; } fclose(f);
  cublasLtMatmulHeuristicResult_t chk;
  LT(cublasLtMatmulAlgoCheck(lt, op, la, lb, lc, lc, &pinned, &chk));
  LT(cublasLtMatmul(lt, op, &alpha, A, la, B, lb, &beta, C, lc, C, lc, &pinned, ws, ws_bytes, 0));
  CK(cudaDeviceSynchronize());
  printf("pinned algoId=%u re-loaded and validated (needs %zu bytes of workspace)\n",
         cfg(pinned, CUBLASLT_ALGO_CONFIG_ID), chk.workspaceSize);
  return 0;
}
