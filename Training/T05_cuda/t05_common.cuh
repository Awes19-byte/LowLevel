// t05_common.cuh -- helpers shared by the Lesson 05 hands-on programs (Training track, "The CUDA programming model").
// Every program prints machine-readable lines:
//   CHECK  <what> PASS|FAIL          correctness checks (the exit code is 1 if any check fails)
//   RESULT <key> <value> <unit> ...  measurements (parsed by run_all.py and test_t05_cuda.py)
//   SUMMARY PASS|FAIL
#pragma once
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <vector>
#include <cuda_runtime.h>

#define CUDA_CHECK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) {                          \
    std::fprintf(stderr, "CUDA error '%s' at %s:%d\n", cudaGetErrorString(e_), __FILE__, __LINE__);  \
    std::exit(2); } } while (0)

static int g_failures = 0;
inline void check(const char* what, bool ok) {
  std::printf("CHECK  %-40s %s\n", what, ok ? "PASS" : "FAIL");
  if (!ok) ++g_failures;
}
inline void result(const char* key, double value, const char* unit, const char* label = "") {
  std::printf("RESULT %-26s %12.4f %-8s %s\n", key, value, unit, label);
}
inline int finish() {
  std::printf("SUMMARY %s\n", g_failures ? "FAIL" : "PASS");
  return g_failures ? 1 : 0;
}

// Median time of f() in milliseconds, measured with CUDA events on stream s (after one warm-up call).
template <class F> float time_ms(F f, int reps = 15, cudaStream_t s = 0) {
  cudaEvent_t a, b;
  CUDA_CHECK(cudaEventCreate(&a)); CUDA_CHECK(cudaEventCreate(&b));
  f(); CUDA_CHECK(cudaGetLastError()); CUDA_CHECK(cudaDeviceSynchronize());
  std::vector<float> t(reps);
  for (int r = 0; r < reps; ++r) {
    CUDA_CHECK(cudaEventRecord(a, s)); f(); CUDA_CHECK(cudaEventRecord(b, s));
    CUDA_CHECK(cudaEventSynchronize(b)); CUDA_CHECK(cudaEventElapsedTime(&t[r], a, b));
  }
  CUDA_CHECK(cudaGetLastError());
  CUDA_CHECK(cudaEventDestroy(a)); CUDA_CHECK(cudaEventDestroy(b));
  std::sort(t.begin(), t.end());
  return t[reps / 2];
}

// Host wall-clock milliseconds of f() (f must synchronise itself if it launches GPU work).
template <class F> double wall_ms(F f) {
  auto t0 = std::chrono::steady_clock::now(); f();
  return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
}

inline int num_sms() {
  int d, n; CUDA_CHECK(cudaGetDevice(&d));
  CUDA_CHECK(cudaDeviceGetAttribute(&n, cudaDevAttrMultiProcessorCount, d)); return n;
}

// Deterministic pseudo-random numbers (xorshift32), so every run sees the same input.
inline unsigned xorshift(unsigned& s) { s ^= s << 13; s ^= s >> 17; s ^= s << 5; return s; }
inline float urand(unsigned& s) { return (xorshift(s) >> 8) * (1.0f / 16777216.0f); }   // [0, 1)
