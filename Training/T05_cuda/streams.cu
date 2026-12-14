// streams.cu -- B7: streams, events, the default stream and pinned memory.
//  (1) default-stream semantics with two 1-SM "spin" kernels on streams s1 and s2 and a tiny kernel between them:
//      legacy default stream + blocking streams      -> the tiny kernel waits for s1, s2 waits for it: SERIAL
//      legacy default stream + cudaStreamNonBlocking -> no implicit sync: the spins OVERLAP
//      per-thread default stream (cudaStreamPerThread) -> no implicit sync with s1/s2: OVERLAP
//  (2) H2D copy + compute pipeline in chunks: pinned vs pageable host memory, 1 stream vs 4 streams
//  (3) cudaStreamWaitEvent: a GPU-side dependency between streams; the host never blocks
//   nvcc -O3 -arch=sm_89 streams.cu -o streams && ./streams
#include <cmath>
#include <cstring>
#include "t05_common.cuh"

__global__ void spin(long long cycles) { const long long t0 = clock64(); while (clock64() - t0 < cycles) { } }
__global__ void tiny() {}
__global__ void work(float* x, int n, int reps) {                 // compute on one chunk: reps FMAs per element
  for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += blockDim.x * gridDim.x) {
    float v = x[i];
    for (int r = 0; r < reps; ++r) v = fmaf(v, 1.0000001f, 1e-7f);
    x[i] = v;
  }
}
__global__ void fill(float* x, int n, float v, long long delay) {
  if (delay) { const long long t0 = clock64(); while (clock64() - t0 < delay) { } }
  for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += blockDim.x * gridDim.x) x[i] = v;
}
__global__ void all_equal(const float* x, int n, float v, int* bad) {
  for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += blockDim.x * gridDim.x) if (x[i] != v) atomicAdd(bad, 1);
}

int main() {
  int khz; CUDA_CHECK(cudaDeviceGetAttribute(&khz, cudaDevAttrClockRate, 0));
  const long long cyc = (long long)khz * 30;                       // ~30 ms of spinning at the reported clock
  // ---------- (1) default-stream semantics ----------
  auto trio = [&](unsigned flags, cudaStream_t middle, bool with_middle) {
    cudaStream_t s1, s2; CUDA_CHECK(cudaStreamCreateWithFlags(&s1, flags)); CUDA_CHECK(cudaStreamCreateWithFlags(&s2, flags));
    spin<<<1, 32, 0, s1>>>(cyc / 10); CUDA_CHECK(cudaDeviceSynchronize());   // warm-up
    double ms = wall_ms([&] {
      spin<<<1, 32, 0, s1>>>(cyc);
      if (with_middle) tiny<<<1, 1, 0, middle>>>();
      spin<<<1, 32, 0, s2>>>(cyc);
      CUDA_CHECK(cudaDeviceSynchronize());
    });
    CUDA_CHECK(cudaStreamDestroy(s1)); CUDA_CHECK(cudaStreamDestroy(s2));
    return ms;
  };
  const double t_ctrl = trio(cudaStreamDefault, 0, false);
  const double t_legacy = trio(cudaStreamDefault, cudaStreamLegacy, true);
  const double t_nonblk = trio(cudaStreamNonBlocking, cudaStreamLegacy, true);
  const double t_ptds = trio(cudaStreamDefault, cudaStreamPerThread, true);
  result("spin_alone_ms", t_ctrl, "ms", "two spins on two blocking streams, nothing between (they overlap)");
  result("legacy_blocking_ms", t_legacy, "ms", "tiny kernel on the LEGACY default stream between them");
  result("legacy_nonblocking_ms", t_nonblk, "ms", "same, but s1/s2 created with cudaStreamNonBlocking");
  result("per_thread_default_ms", t_ptds, "ms", "tiny kernel on cudaStreamPerThread instead");

  // ---------- (2) copy/compute overlap ----------
  const int chunks = 8, chunk_n = 4 << 20;                         // 8 x 16 MiB
  const size_t chunk_b = size_t(chunk_n) * 4, total_b = chunk_b * chunks;
  float *pinned, *pageable, *dev;
  CUDA_CHECK(cudaMallocHost(&pinned, total_b));                    // page-locked: the DMA engine can read it directly
  pageable = static_cast<float*>(std::malloc(total_b));
  CUDA_CHECK(cudaMalloc(&dev, total_b));
  for (size_t i = 0; i < total_b / 4; ++i) pinned[i] = pageable[i] = 1.0f;
  const int sms = num_sms();
  // calibrate the kernel so one chunk of compute takes about as long as one chunk of copy
  float t_copy = time_ms([&] { CUDA_CHECK(cudaMemcpyAsync(dev, pinned, chunk_b, cudaMemcpyHostToDevice)); }, 5);
  float t_k64 = time_ms([&] { work<<<sms * 6, 256>>>(dev, chunk_n, 64); }, 5);
  const int reps = std::max(8, int(64 * t_copy / t_k64));
  cudaStream_t st[4]; for (auto& x : st) CUDA_CHECK(cudaStreamCreateWithFlags(&x, cudaStreamNonBlocking));
  auto pipeline = [&](const float* host, int nstreams) {
    return wall_ms([&] {
      for (int c = 0; c < chunks; ++c) {
        cudaStream_t s = st[c % nstreams];
        CUDA_CHECK(cudaMemcpyAsync(dev + size_t(c) * chunk_n, host + size_t(c) * chunk_n, chunk_b, cudaMemcpyHostToDevice, s));
        work<<<sms * 6, 256, 0, s>>>(dev + size_t(c) * chunk_n, chunk_n, reps);
      }
      CUDA_CHECK(cudaDeviceSynchronize());
    });
  };
  pipeline(pinned, 4);                                             // warm-up
  double p1 = pipeline(pinned, 1), p4 = pipeline(pinned, 4), g1 = pipeline(pageable, 1), g4 = pipeline(pageable, 4);
  std::vector<float> back(16);
  CUDA_CHECK(cudaMemcpy(back.data(), dev + size_t(chunks - 1) * chunk_n, 64, cudaMemcpyDeviceToHost));
  float want = 1.0f; for (int r = 0; r < reps; ++r) want = fmaf(want, 1.0000001f, 1e-7f);
  check("pipeline computes the right values", std::fabs(back[3] - want) < 1e-6f);
  double bw_pin = total_b / (time_ms([&] { CUDA_CHECK(cudaMemcpyAsync(dev, pinned, total_b, cudaMemcpyHostToDevice)); }, 5) * 1e6);
  double bw_page = total_b / (wall_ms([&] { CUDA_CHECK(cudaMemcpy(dev, pageable, total_b, cudaMemcpyHostToDevice)); }) * 1e6);
  result("h2d_pinned", bw_pin, "GB/s", "128 MiB from page-locked memory");
  result("h2d_pageable", bw_page, "GB/s", "128 MiB from malloc'd memory (staged through a pinned bounce buffer)");
  result("chunk_copy_ms", t_copy, "ms", "one 16 MiB chunk, pinned");
  result("pipe_pinned_1stream", p1, "ms", "copy, compute, copy, compute ... in one stream");
  result("pipe_pinned_4streams", p4, "ms", "chunk c on stream c % 4: copy of c+1 overlaps compute of c");
  result("pipe_pageable_1stream", g1, "ms", "pageable source, one stream");
  result("pipe_pageable_4streams", g4, "ms", "pageable source, four streams");

  // ---------- (2b) what pageable memory really costs: the HOST thread blocks ----------
  // The stream is busy with a ~30 ms kernel. A pinned cudaMemcpyAsync just enqueues and returns; a pageable one
  // may first wait for the stream and stage the data through a bounce buffer (H2D), and a D2H into pageable
  // memory cannot return before the bytes have landed. Meanwhile the CPU cannot enqueue the next kernels.
  auto host_block = [&](void* dst, const void* src, cudaMemcpyKind kind) {
    spin<<<1, 32, 0, st[0]>>>(cyc);
    double ms = wall_ms([&] { CUDA_CHECK(cudaMemcpyAsync(dst, src, chunk_b, kind, st[0])); });
    CUDA_CHECK(cudaDeviceSynchronize());
    return ms;
  };
  result("block_h2d_pinned_ms", host_block(dev, pinned, cudaMemcpyHostToDevice), "ms", "host time inside cudaMemcpyAsync, H2D, pinned");
  result("block_h2d_pageable_ms", host_block(dev, pageable, cudaMemcpyHostToDevice), "ms", "same, pageable source");
  result("block_d2h_pinned_ms", host_block(pinned, dev, cudaMemcpyDeviceToHost), "ms", "D2H into pinned memory");
  result("block_d2h_pageable_ms", host_block(pageable, dev, cudaMemcpyDeviceToHost), "ms", "D2H into pageable memory");

  // ---------- (3) events: GPU-side ordering across streams ----------
  cudaStream_t prod = st[0], cons = st[1]; cudaEvent_t ready; int* bad;
  CUDA_CHECK(cudaEventCreateWithFlags(&ready, cudaEventDisableTiming)); CUDA_CHECK(cudaMalloc(&bad, 4));
  CUDA_CHECK(cudaMemset(dev, 0, chunk_b)); CUDA_CHECK(cudaMemset(bad, 0, 4)); CUDA_CHECK(cudaDeviceSynchronize());
  double enqueue = wall_ms([&] {
    fill<<<sms * 6, 256, 0, prod>>>(dev, chunk_n, 7.0f, cyc / 3);   // slow producer (~10 ms)
    CUDA_CHECK(cudaEventRecord(ready, prod));
    CUDA_CHECK(cudaStreamWaitEvent(cons, ready, 0));               // consumer stream waits ON THE GPU
    all_equal<<<sms * 6, 256, 0, cons>>>(dev, chunk_n, 7.0f, bad);
  });
  CUDA_CHECK(cudaDeviceSynchronize());
  int nbad = -1; CUDA_CHECK(cudaMemcpy(&nbad, bad, 4, cudaMemcpyDeviceToHost));
  check("consumer saw all producer writes (cudaStreamWaitEvent)", nbad == 0);
  result("enqueue_ms", enqueue, "ms", "host time to enqueue producer + event + wait + consumer (~10 ms of GPU work)");
  CUDA_CHECK(cudaFreeHost(pinned)); std::free(pageable); CUDA_CHECK(cudaFree(dev)); CUDA_CHECK(cudaFree(bad));
  return finish();
}
