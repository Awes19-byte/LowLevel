// unified.cu -- B19: unified (managed) memory and GPU page faults.
// The same read kernel over 256 MiB, four ways:
//   device   : cudaMalloc (the baseline)
//   faulting : cudaMallocManaged, last touched by the CPU -> the GPU faults, the driver migrates pages on demand
//   prefetch : same, but cudaMemPrefetchAsync moves everything to the GPU first (bulk DMA)
//   ping-pong: every "step" the CPU peeks at one float per 64 KiB (logging, a .item(), a debug check) ->
//              those pages move back to the CPU and the next GPU pass faults them in again
//   nvcc -O3 -arch=sm_89 unified.cu -o unified && ./unified
#include <cmath>
#include "t05_common.cuh"

__global__ void sum_read(const float* __restrict__ x, size_t n, double* out) {
  float acc = 0.f;                                   // per-thread partial: ~750 ones, exact in float
  for (size_t i = blockIdx.x * size_t(blockDim.x) + threadIdx.x; i < n; i += size_t(blockDim.x) * gridDim.x) acc += x[i];
  atomicAdd(out, double(acc));                       // a float total would round away low bits above 2^24
}
__global__ void scale(float* x, size_t n, float a) {
  for (size_t i = blockIdx.x * size_t(blockDim.x) + threadIdx.x; i < n; i += size_t(blockDim.x) * gridDim.x) x[i] *= a;
}

int main() {
  int dev = 0, cma = 0; CUDA_CHECK(cudaDeviceGetAttribute(&cma, cudaDevAttrConcurrentManagedAccess, dev));
  if (!cma) { std::printf("no concurrentManagedAccess on this platform: on-demand paging unavailable\n"); return finish(); }
  const size_t n = size_t(64) << 20, bytes = n * 4;             // 256 MiB
  const int G = num_sms() * 6, T = 256;
  float *d, *m; double* out; CUDA_CHECK(cudaMalloc(&d, bytes)); CUDA_CHECK(cudaMallocManaged(&m, bytes)); CUDA_CHECK(cudaMallocManaged(&out, sizeof(double)));
  CUDA_CHECK(cudaMemset(d, 0, bytes));
  auto host_touch_all = [&] { for (size_t i = 0; i < n; ++i) m[i] = 1.0f; };   // CPU writes: pages now live in host RAM
  auto gpu_read = [&](const float* p) { *out = 0.0; sum_read<<<G, T>>>(p, n, out); CUDA_CHECK(cudaDeviceSynchronize()); };

  gpu_read(d);
  std::vector<double> t_dev, t_fault, t_pref, t_after;
  for (int r = 0; r < 3; ++r) {
    t_dev.push_back(wall_ms([&] { gpu_read(d); }));
    host_touch_all();
    t_fault.push_back(wall_ms([&] { gpu_read(m); }));             // page faults + on-demand migration
    check("faulting read sums correctly", *out == double(n));
    host_touch_all();
    t_pref.push_back(wall_ms([&] {
#if CUDART_VERSION >= 13000
      cudaMemLocation loc{}; loc.type = cudaMemLocationTypeDevice; loc.id = dev;
      CUDA_CHECK(cudaMemPrefetchAsync(m, bytes, loc, 0, 0));
#else
      CUDA_CHECK(cudaMemPrefetchAsync(m, bytes, dev, 0));
#endif
      CUDA_CHECK(cudaDeviceSynchronize()); }));
    t_after.push_back(wall_ms([&] { gpu_read(m); }));             // resident now: as fast as device memory
  }
  auto med = [](std::vector<double> v) { std::sort(v.begin(), v.end()); return v[v.size() / 2]; };
  // reference: an explicit copy of the same bytes from pinned host memory
  float* pin; CUDA_CHECK(cudaMallocHost(&pin, bytes)); for (size_t i = 0; i < n; ++i) pin[i] = 1.0f;
  std::vector<double> t_cp;
  for (int r = 0; r < 3; ++r) t_cp.push_back(wall_ms([&] { CUDA_CHECK(cudaMemcpy(d, pin, bytes, cudaMemcpyHostToDevice)); }));
  CUDA_CHECK(cudaFreeHost(pin));
  // ping-pong: 5 steps of {GPU scales the buffer; CPU reads one float per 64 KiB page}
  const size_t stride = (64 << 10) / 4;
  double sink = 0;
  auto step_pingpong = [&] { scale<<<G, T>>>(m, n, 1.0f); CUDA_CHECK(cudaDeviceSynchronize());
                             for (size_t i = 0; i < n; i += stride) sink += m[i]; };
  auto step_device = [&] { scale<<<G, T>>>(d, n, 1.0f); CUDA_CHECK(cudaDeviceSynchronize()); };
  step_pingpong(); step_device();
  std::vector<double> t_pp, t_dd;
  for (int r = 0; r < 5; ++r) { t_pp.push_back(wall_ms(step_pingpong)); t_dd.push_back(wall_ms(step_device)); }
  check("ping-pong steps ran", sink > 0);
  result("read_device_ms", med(t_dev), "ms", "cudaMalloc, 256 MiB read");
  result("read_faulting_ms", med(t_fault), "ms", "managed, pages on the host: faults + on-demand migration");
  result("prefetch_ms", med(t_pref), "ms", "cudaMemPrefetchAsync of 256 MiB to the GPU");
  result("read_after_prefetch_ms", med(t_after), "ms", "managed, already resident on the GPU");
  result("memcpy_pinned_bw", bytes / (med(t_cp) * 1e6), "GB/s", "explicit cudaMemcpy H2D from pinned memory (reference)");
  result("fault_bw", bytes / (med(t_fault) * 1e6), "GB/s", "effective bandwidth of fault-driven migration");
  result("prefetch_bw", bytes / (med(t_pref) * 1e6), "GB/s", "effective bandwidth of a bulk prefetch");
  result("step_device_ms", med(t_dd), "ms", "scale 256 MiB in device memory");
  result("step_pingpong_ms", med(t_pp), "ms", "same step on managed memory + CPU peeks at 1 float per 64 KiB");
  CUDA_CHECK(cudaFree(d)); CUDA_CHECK(cudaFree(m)); CUDA_CHECK(cudaFree(out));
  return finish();
}
