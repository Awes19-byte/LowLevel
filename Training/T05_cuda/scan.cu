// scan.cu -- R13: prefix sum (scan), from one warp to 16M elements.
//   * warp scan (__shfl_up_sync) -> block scan (warp totals in shared memory) -> device-wide scan with
//     REDUCE-THEN-SCAN: (K1) every tile reduces to one total, (K2) one block scans the totals,
//     (K3) every tile scans itself again, starting from its offset. Traffic: read n twice, write n once = 3n.
//   * cub::DeviceScan::InclusiveSum: single pass with "decoupled look-back" (read n, write n = 2n).
//   nvcc -O3 -arch=sm_89 scan.cu -o scan && ./scan
#include <cub/cub.cuh>
#include "t05_common.cuh"
#include "t05_scan.cuh"

constexpr int T = 256, ITEMS = 4, TILE = T * ITEMS;      // each block owns 1,024 consecutive ints

// Load this thread's ITEMS consecutive values (16-byte load when the tile is full).
__device__ __forceinline__ void load_items(const int* in, int n, int base, int (&x)[ITEMS]) {
  const int i0 = base + threadIdx.x * ITEMS;
  if (base + TILE <= n) { int4 q = reinterpret_cast<const int4*>(in + i0)[0]; x[0] = q.x; x[1] = q.y; x[2] = q.z; x[3] = q.w; }
  else for (int k = 0; k < ITEMS; ++k) x[k] = (i0 + k < n) ? in[i0 + k] : 0;
}
__global__ void tile_reduce(const int* in, int n, int* sums) {                      // K1
  int x[ITEMS]; load_items(in, n, blockIdx.x * TILE, x);
  int total; block_incl_scan(x[0] + x[1] + x[2] + x[3], &total);
  if (threadIdx.x == 0) sums[blockIdx.x] = total;
}
__global__ void scan_sums(int* sums, int nb) {                                      // K2: one block, exclusive, in place
  const int per = (nb + blockDim.x - 1) / blockDim.x, i0 = threadIdx.x * per;
  int run = 0;
  for (int k = 0; k < per; ++k) if (i0 + k < nb) run += sums[i0 + k];               // this thread's chunk total
  int carry = block_incl_scan(run) - run;                                           // exclusive prefix of chunk totals
  for (int k = 0; k < per; ++k) if (i0 + k < nb) { int v = sums[i0 + k]; sums[i0 + k] = carry; carry += v; }
}
__global__ void tile_scan_add(const int* in, int* out, int n, const int* offsets) {  // K3
  const int base = blockIdx.x * TILE;
  int x[ITEMS]; load_items(in, n, base, x);
  for (int k = 1; k < ITEMS; ++k) x[k] += x[k - 1];                                 // sequential scan of my 4
  const int excl = block_incl_scan(x[ITEMS - 1]) - x[ITEMS - 1] + offsets[blockIdx.x];
  const int i0 = base + threadIdx.x * ITEMS;
  if (base + TILE <= n) reinterpret_cast<int4*>(out + i0)[0] = make_int4(x[0] + excl, x[1] + excl, x[2] + excl, x[3] + excl);
  else for (int k = 0; k < ITEMS; ++k) if (i0 + k < n) out[i0 + k] = x[k] + excl;
}
void scan_rts(const int* in, int* out, int n, int* sums) {
  const int nb = (n + TILE - 1) / TILE;
  tile_reduce<<<nb, T>>>(in, n, sums);
  scan_sums<<<1, 1024>>>(sums, nb);
  tile_scan_add<<<nb, T>>>(in, out, n, sums);
}
__global__ void one_warp_scan(const int* in, int* out) { out[threadIdx.x] = warp_incl_scan(in[threadIdx.x]); }

int main() {
  bool ok_all = true;
  // 1) one warp
  { std::vector<int> h(32), o(32); for (int i = 0; i < 32; ++i) h[i] = i + 1;
    int *d, *e; CUDA_CHECK(cudaMalloc(&d, 128)); CUDA_CHECK(cudaMalloc(&e, 128));
    CUDA_CHECK(cudaMemcpy(d, h.data(), 128, cudaMemcpyHostToDevice));
    one_warp_scan<<<1, 32>>>(d, e); CUDA_CHECK(cudaMemcpy(o.data(), e, 128, cudaMemcpyDeviceToHost));
    bool ok = true; for (int i = 0; i < 32; ++i) ok &= o[i] == (i + 1) * (i + 2) / 2;
    check("warp scan of 1..32", ok); CUDA_CHECK(cudaFree(d)); CUDA_CHECK(cudaFree(e)); }

  // 2) device-wide scans: a ragged size (tests the partial last tile) and 16M (timed)
  for (int n : {1000003, 1 << 24}) {
    std::vector<int> h(n), o(n); unsigned s = 17u;
    for (auto& v : h) v = int(xorshift(s) & 3);
    std::vector<long long> ref(n); long long acc = 0; for (int i = 0; i < n; ++i) ref[i] = (acc += h[i]);
    int *in, *out, *sums; CUDA_CHECK(cudaMalloc(&in, size_t(n) * 4)); CUDA_CHECK(cudaMalloc(&out, size_t(n) * 4));
    CUDA_CHECK(cudaMalloc(&sums, size_t(n / TILE + 2) * 4));
    CUDA_CHECK(cudaMemcpy(in, h.data(), size_t(n) * 4, cudaMemcpyHostToDevice));
    auto same = [&] { CUDA_CHECK(cudaMemcpy(o.data(), out, size_t(n) * 4, cudaMemcpyDeviceToHost));
      for (int i = 0; i < n; ++i) if (o[i] != ref[i]) return false; return true; };
    float t_rts = time_ms([&] { scan_rts(in, out, n, sums); });
    char lab[64]; std::snprintf(lab, sizeof lab, "reduce-then-scan, n = %d", n); check(lab, same()); ok_all &= same();
    size_t tb = 0; cub::DeviceScan::InclusiveSum(nullptr, tb, in, out, n);
    void* tmp; CUDA_CHECK(cudaMalloc(&tmp, tb));
    CUDA_CHECK(cudaMemset(out, 0, size_t(n) * 4));
    float t_cub = time_ms([&] { cub::DeviceScan::InclusiveSum(tmp, tb, in, out, n); });
    std::snprintf(lab, sizeof lab, "cub::DeviceScan::InclusiveSum, n = %d", n); check(lab, same());
    float t_copy = time_ms([&] { CUDA_CHECK(cudaMemcpyAsync(out, in, size_t(n) * 4, cudaMemcpyDeviceToDevice)); });
    if (n == (1 << 24)) {
      const double gb = double(n) * 4 / 1e6;                     // "GB/s" = input bytes per second
      result("scan_rts", gb / t_rts, "GB/s", "my reduce-then-scan (3 kernels, 3n traffic)");
      result("scan_cub", gb / t_cub, "GB/s", "CUB decoupled look-back (1 pass, 2n traffic)");
      result("copy_d2d", gb / t_copy, "GB/s", "cudaMemcpy device-to-device of the same bytes");
      result("scan_rts_ms", t_rts, "ms", "16M ints"); result("scan_cub_ms", t_cub, "ms", "16M ints");
    }
    CUDA_CHECK(cudaFree(in)); CUDA_CHECK(cudaFree(out)); CUDA_CHECK(cudaFree(sums)); CUDA_CHECK(cudaFree(tmp));
  }
  return finish();
}
