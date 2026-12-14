// warp.cu -- B9: warp-level primitives.
//   * warp sum with __shfl_down_sync (result in lane 0) and __shfl_xor_sync (butterfly: every lane gets it)
//   * cooperative_groups::reduce and the single-instruction integer __reduce_add_sync (sm_80+)
//   * vote: __ballot_sync + __popc, __any_sync, __all_sync
//   * warp-aggregated atomics: one atomicAdd per warp instead of 32 (stream compaction)
//   nvcc -O3 -arch=sm_89 warp.cu -o warp && ./warp
#include <cmath>
#include <cooperative_groups.h>
#include <cooperative_groups/reduce.h>
#include "t05_common.cuh"
namespace cg = cooperative_groups;

constexpr unsigned FULL = 0xffffffffu;   // all 32 lanes take part (every lane named here must execute the call)

__device__ __forceinline__ float warp_sum_down(float v) {      // 5 steps; only lane 0 ends with the full sum
  for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(FULL, v, off);
  return v;
}
__device__ __forceinline__ float warp_sum_xor(float v) {       // butterfly; all 32 lanes end with the same bits
  for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(FULL, v, off);
  return v;
}

__global__ void k_reduce(const float* in, const int* iin, float* o_down, float* o_xor, float* o_cg, int* o_int, int* o_agree) {
  const int t = blockIdx.x * blockDim.x + threadIdx.x, lane = threadIdx.x & 31, w = t >> 5;
  const float v = in[t];
  const float a = warp_sum_down(v);
  const float b = warp_sum_xor(v);
  auto tile = cg::tiled_partition<32>(cg::this_thread_block());
  const float c = cg::reduce(tile, v, cg::plus<float>());
  const int r = __reduce_add_sync(FULL, iin[t]);                // integer add in ONE instruction (CC >= 8.0)
  const int agree = __all_sync(FULL, b == __shfl_sync(FULL, b, 0));   // did every lane get identical bits?
  if (lane == 0) { o_down[w] = a; o_xor[w] = b; o_cg[w] = c; o_int[w] = r; o_agree[w] = agree; }
}

__global__ void k_vote(const float* in, int* o_pos, int* o_anyneg, int* o_allsmall) {
  const int t = blockIdx.x * blockDim.x + threadIdx.x, lane = threadIdx.x & 31, w = t >> 5;
  const float v = in[t];
  const unsigned m = __ballot_sync(FULL, v > 0.5f);             // bit i = predicate of lane i
  const int any_neg = __any_sync(FULL, v < 0.0f);
  const int all_small = __all_sync(FULL, v < 1.0f);
  if (lane == 0) { o_pos[w] = __popc(m); o_anyneg[w] = any_neg; o_allsmall[w] = all_small; }
}

// Keep the elements > thr. Naive: every kept lane does its own atomicAdd on one global counter.
__global__ void compact_naive(const float* in, int n, float thr, float* out, int* counter) {
  const int t = blockIdx.x * blockDim.x + threadIdx.x;
  if (t < n && in[t] > thr) out[atomicAdd(counter, 1)] = in[t];
}
// Warp-aggregated: ballot -> the leader reserves popc(mask) slots with ONE atomic -> broadcast the base ->
// each kept lane writes at base + (number of kept lanes below it).
__global__ void compact_warp(const float* in, int n, float thr, float* out, int* counter) {
  const int t = blockIdx.x * blockDim.x + threadIdx.x, lane = threadIdx.x & 31;
  const bool keep = t < n && in[t] > thr;                       // out-of-range lanes still vote (no early return)
  const unsigned m = __ballot_sync(FULL, keep);
  if (m == 0) return;                                           // warp-uniform exit: the whole warp leaves together
  const int leader = __ffs(m) - 1;
  int base = 0;
  if (lane == leader) base = atomicAdd(counter, __popc(m));
  base = __shfl_sync(FULL, base, leader);
  if (keep) out[base + __popc(m & ((1u << lane) - 1u))] = in[t];
}

int main() {
  const int n = 1 << 24, T = 256, B = n / T, W = n / 32;
  std::vector<float> h(n); std::vector<int> hi(n);
  unsigned s = 7u;
  for (int i = 0; i < n; ++i) { h[i] = urand(s); hi[i] = int(xorshift(s) % 1000); }
  float *in, *od, *ox, *oc, *out; int *iin, *oi, *oa, *cnt;
  CUDA_CHECK(cudaMalloc(&in, n * 4)); CUDA_CHECK(cudaMalloc(&iin, n * 4)); CUDA_CHECK(cudaMalloc(&out, n * 4));
  CUDA_CHECK(cudaMalloc(&od, W * 4)); CUDA_CHECK(cudaMalloc(&ox, W * 4)); CUDA_CHECK(cudaMalloc(&oc, W * 4));
  CUDA_CHECK(cudaMalloc(&oi, W * 4)); CUDA_CHECK(cudaMalloc(&oa, W * 4)); CUDA_CHECK(cudaMalloc(&cnt, 4));
  CUDA_CHECK(cudaMemcpy(in, h.data(), n * 4, cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(iin, hi.data(), n * 4, cudaMemcpyHostToDevice));

  k_reduce<<<B, T>>>(in, iin, od, ox, oc, oi, oa); CUDA_CHECK(cudaDeviceSynchronize());
  std::vector<float> rd(W), rx(W), rc(W); std::vector<int> ri(W), ra(W);
  CUDA_CHECK(cudaMemcpy(rd.data(), od, W * 4, cudaMemcpyDeviceToHost)); CUDA_CHECK(cudaMemcpy(rx.data(), ox, W * 4, cudaMemcpyDeviceToHost));
  CUDA_CHECK(cudaMemcpy(rc.data(), oc, W * 4, cudaMemcpyDeviceToHost)); CUDA_CHECK(cudaMemcpy(ri.data(), oi, W * 4, cudaMemcpyDeviceToHost));
  CUDA_CHECK(cudaMemcpy(ra.data(), oa, W * 4, cudaMemcpyDeviceToHost));
  bool ok_d = true, ok_x = true, ok_c = true, ok_i = true, ok_a = true; int bitdiff = 0;
  for (int w = 0; w < W; ++w) {
    double ref = 0; long long iref = 0;
    for (int l = 0; l < 32; ++l) { ref += h[w * 32 + l]; iref += hi[w * 32 + l]; }
    ok_d &= std::fabs(rd[w] - ref) <= 1e-5 * std::fabs(ref) + 1e-6;
    ok_x &= std::fabs(rx[w] - ref) <= 1e-5 * std::fabs(ref) + 1e-6;
    ok_c &= std::fabs(rc[w] - ref) <= 1e-5 * std::fabs(ref) + 1e-6;
    ok_i &= ri[w] == iref; ok_a &= ra[w] == 1; bitdiff += rd[w] != rx[w];
  }
  check("warp sum, __shfl_down_sync", ok_d); check("warp sum, __shfl_xor_sync", ok_x);
  check("cg::reduce(tile32, plus)", ok_c); check("__reduce_add_sync (int, exact)", ok_i);
  check("butterfly: all lanes bit-identical", ok_a);
  result("down_vs_xor_bitdiff", 100.0 * bitdiff / W, "%", "lane 0 pairs the same values in both trees, so 0% differ");

  int *opos, *oneg, *osm; CUDA_CHECK(cudaMalloc(&opos, W * 4)); CUDA_CHECK(cudaMalloc(&oneg, W * 4)); CUDA_CHECK(cudaMalloc(&osm, W * 4));
  k_vote<<<B, T>>>(in, opos, oneg, osm); CUDA_CHECK(cudaDeviceSynchronize());
  std::vector<int> rp(W), rn(W), rs(W);
  CUDA_CHECK(cudaMemcpy(rp.data(), opos, W * 4, cudaMemcpyDeviceToHost)); CUDA_CHECK(cudaMemcpy(rn.data(), oneg, W * 4, cudaMemcpyDeviceToHost));
  CUDA_CHECK(cudaMemcpy(rs.data(), osm, W * 4, cudaMemcpyDeviceToHost));
  bool ok_v = true;
  for (int w = 0; w < W; ++w) { int c = 0; for (int l = 0; l < 32; ++l) c += h[w * 32 + l] > 0.5f; ok_v &= rp[w] == c && rn[w] == 0 && rs[w] == 1; }
  check("ballot+popc, any, all", ok_v);

  // stream compaction: same kept set, two atomic strategies
  const float thr = 0.25f; int kept_ref = 0; for (float v : h) kept_ref += v > thr;
  auto run = [&](bool agg) {
    CUDA_CHECK(cudaMemset(cnt, 0, 4));
    if (agg) compact_warp<<<B, T>>>(in, n, thr, out, cnt); else compact_naive<<<B, T>>>(in, n, thr, out, cnt);
  };
  float t_naive = time_ms([&] { run(false); }), t_warp = time_ms([&] { run(true); });
  for (bool agg : {false, true}) {
    run(agg); int k = 0; CUDA_CHECK(cudaMemcpy(&k, cnt, 4, cudaMemcpyDeviceToHost));
    std::vector<float> o(k > 0 ? k : 1); CUDA_CHECK(cudaMemcpy(o.data(), out, size_t(k) * 4, cudaMemcpyDeviceToHost));
    double sum = 0, ref = 0; for (int i = 0; i < k; ++i) sum += o[i]; for (float v : h) if (v > thr) ref += v;
    check(agg ? "compaction, warp-aggregated atomic" : "compaction, one atomic per lane",
          k == kept_ref && std::fabs(sum - ref) <= 1e-6 * ref);
  }
  result("compact_naive_ms", t_naive, "ms", "atomicAdd(counter, 1): nvcc 12.4 already emits VOTE+POPC+1 ATOM per warp");
  result("compact_warp_ms", t_warp, "ms", "one atomicAdd(counter, popc(ballot)) per warp");
  return finish();
}
