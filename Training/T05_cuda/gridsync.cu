// gridsync.cu -- B8: what a grid-wide barrier costs, compared with ending the kernel and launching another.
//   * cooperative launch: every block must be resident at once (grid <= blocks/SM x SMs), checked by the runtime
//   * per-iteration cost of cg::this_grid().sync() vs one kernel launch per iteration (same tiny work)
//   nvcc -O3 -arch=sm_89 gridsync.cu -o gridsync && ./gridsync
#include <cooperative_groups.h>
#include "t05_common.cuh"
namespace cg = cooperative_groups;

__global__ void step(float* x, int n) {                         // one iteration of a tiny dependent update
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) x[i] = x[i] * 0.999f + 0.001f * x[(i + 1) % n];    // reads a neighbour: needs a grid-wide barrier
}
__global__ void persistent(float* x, float* y, int n, int iters, int do_sync) {
  cg::grid_group g = cg::this_grid();
  for (int it = 0; it < iters; ++it) {
    const float* src = (it & 1) ? y : x; float* dst = (it & 1) ? x : y;
    for (int i = g.thread_rank(); i < n; i += g.size()) dst[i] = src[i] * 0.999f + 0.001f * src[(i + 1) % n];
    if (do_sync) g.sync();                                       // every thread of every block waits here
  }
}

int main() {
  const int T = 256, sms = num_sms();
  int per_sm = 0; CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&per_sm, persistent, T, 0));
  const int G = per_sm * sms, n = G * T, iters = 2000;
  float *x, *y; CUDA_CHECK(cudaMalloc(&x, n * 4)); CUDA_CHECK(cudaMalloc(&y, n * 4));
  CUDA_CHECK(cudaMemset(x, 0, n * 4)); CUDA_CHECK(cudaMemset(y, 0, n * 4));
  auto coop = [&](int grid, int sync, int it) {
    int nn = n, ii = it, ss = sync; void* args[] = {&x, &y, &nn, &ii, &ss};
    return cudaLaunchCooperativeKernel((void*)persistent, grid, T, args, 0, 0);
  };
  cudaError_t too_big = coop(G + sms, 1, 1);                     // more blocks than can be co-resident
  check("oversized cooperative launch is refused", too_big == cudaErrorCooperativeLaunchTooLarge);
  (void)cudaGetLastError();                                      // clear the (non-sticky) launch error
  float t_sync = time_ms([&] { CUDA_CHECK(coop(G, 1, iters)); }, 5);
  float t_nosync = time_ms([&] { CUDA_CHECK(coop(G, 0, iters)); }, 5);
  float t_launch = time_ms([&] { for (int it = 0; it < iters; ++it) step<<<G, T>>>(x, n); }, 5);
  check("kernels ran", cudaGetLastError() == cudaSuccess);
  result("coresident_blocks", G, "blocks", "max cooperative grid = blocks/SM x SMs");
  result("gridsync_us", (t_sync - t_nosync) * 1e3 / iters, "us", "cost of one grid.sync() (sync minus no-sync)");
  result("iter_gridsync_us", t_sync * 1e3 / iters, "us", "one iteration inside a persistent kernel, with grid.sync()");
  result("iter_relaunch_us", t_launch * 1e3 / iters, "us", "one iteration as its own kernel launch (stream-ordered)");
  CUDA_CHECK(cudaFree(x)); CUDA_CHECK(cudaFree(y));
  return finish();
}
