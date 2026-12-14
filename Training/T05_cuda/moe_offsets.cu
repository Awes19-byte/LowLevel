// moe_offsets.cu -- R13 / B10: the prefix sum inside every MoE layer, at Kolibri-1's shapes.
// One GPU, one layer, one micro-batch: T = 3 x 16,384 = 49,152 tokens, top-k = 6, E = 384 routed experts
//   -> M = 294,912 (token, expert) assignments. Before the grouped GEMM, copies must be expert-contiguous:
//   (1) histogram of expert ids: shared-memory INTEGER atomics -> exact, order-free counts
//   (2) exclusive scan of the 384 counts -> offsets (each expert's first row in the grouped GEMM)
//   (3a) scatter with an atomic cursor per expert: fast, but the order INSIDE a segment changes run to run
//   (3b) stable radix sort by expert id (cub::DeviceRadixSort::SortPairs): same segments, fixed order
//   nvcc -O3 -arch=sm_89 moe_offsets.cu -o moe_offsets && ./moe_offsets
#include <set>
#include <cub/cub.cuh>
#include "t05_common.cuh"
#include "t05_scan.cuh"

constexpr int TOK = 3 * 16384, K = 6, E = 384, M = TOK * K;

__global__ void histogram(const int* eid, int m, int* counts) {
  __shared__ int h[E];
  for (int i = threadIdx.x; i < E; i += blockDim.x) h[i] = 0;
  __syncthreads();
  for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < m; i += blockDim.x * gridDim.x) atomicAdd(&h[eid[i]], 1);
  __syncthreads();
  for (int i = threadIdx.x; i < E; i += blockDim.x) if (h[i]) atomicAdd(&counts[i], h[i]);   // one global atomic per bin per block
}
__global__ void offsets_from_counts(const int* counts, int* offsets) {   // ONE block of E = 384 threads (12 warps)
  const int c = counts[threadIdx.x];
  int total; const int incl = block_incl_scan(c, &total);
  offsets[threadIdx.x] = incl - c;                                       // exclusive prefix sum
  if (threadIdx.x == 0) offsets[E] = total;
}
__global__ void scatter_atomic(const int* eid, int m, const int* offsets, int* cursor, int* perm) {
  for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < m; i += blockDim.x * gridDim.x) {
    const int e = eid[i];
    perm[offsets[e] + atomicAdd(&cursor[e], 1)] = i;                     // slot order = arrival order
  }
}
__global__ void iota(int* v, int m) { for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < m; i += blockDim.x * gridDim.x) v[i] = i; }

int main() {
  // routing: each token picks 6 distinct experts (uniform here; EQB keeps Kolibri close to balanced)
  std::vector<int> h(M); unsigned s = 2026u;
  for (int t = 0; t < TOK; ++t)
    for (int j = 0; j < K; ++j) {
      int e; bool dup;
      do { e = int(xorshift(s) % E); dup = false; for (int q = 0; q < j; ++q) dup |= h[t * K + q] == e; } while (dup);
      h[t * K + j] = e;
    }
  std::vector<int> cref(E, 0), oref(E + 1, 0), pref(M);
  for (int e : h) ++cref[e];
  for (int e = 0; e < E; ++e) oref[e + 1] = oref[e] + cref[e];
  { std::vector<int> cur(oref.begin(), oref.end() - 1); for (int i = 0; i < M; ++i) pref[cur[h[i]]++] = i; }  // stable

  int *eid, *counts, *offsets, *cursor, *perm, *keys_out, *vals_in;
  CUDA_CHECK(cudaMalloc(&eid, M * 4)); CUDA_CHECK(cudaMalloc(&counts, E * 4)); CUDA_CHECK(cudaMalloc(&offsets, (E + 1) * 4));
  CUDA_CHECK(cudaMalloc(&cursor, E * 4)); CUDA_CHECK(cudaMalloc(&perm, M * 4));
  CUDA_CHECK(cudaMalloc(&keys_out, M * 4)); CUDA_CHECK(cudaMalloc(&vals_in, M * 4));
  CUDA_CHECK(cudaMemcpy(eid, h.data(), M * 4, cudaMemcpyHostToDevice));
  const int G = num_sms() * 4, Tb = 256;
  iota<<<G, Tb>>>(vals_in, M);

  float t_hist = time_ms([&] { CUDA_CHECK(cudaMemsetAsync(counts, 0, E * 4)); histogram<<<G, Tb>>>(eid, M, counts); });
  float t_scan = time_ms([&] { offsets_from_counts<<<1, E>>>(counts, offsets); });
  std::vector<int> c(E), o(E + 1), p(M);
  CUDA_CHECK(cudaMemcpy(c.data(), counts, E * 4, cudaMemcpyDeviceToHost));
  CUDA_CHECK(cudaMemcpy(o.data(), offsets, (E + 1) * 4, cudaMemcpyDeviceToHost));
  check("histogram == CPU (exact integer counts)", c == cref);
  check("exclusive scan -> offsets == CPU", o == oref);

  auto run_atomic = [&] { CUDA_CHECK(cudaMemsetAsync(cursor, 0, E * 4)); scatter_atomic<<<G, Tb>>>(eid, M, offsets, cursor, perm); };
  size_t tb = 0; cub::DeviceRadixSort::SortPairs(nullptr, tb, eid, keys_out, vals_in, perm, M, 0, 9);  // 384 < 2^9
  void* tmp; CUDA_CHECK(cudaMalloc(&tmp, tb));
  auto run_sort = [&] { cub::DeviceRadixSort::SortPairs(tmp, tb, eid, keys_out, vals_in, perm, M, 0, 9); };
  float t_atomic = time_ms(run_atomic), t_sort = time_ms(run_sort);

  std::set<unsigned long long> h_atomic, h_sort;
  auto digest = [&] { CUDA_CHECK(cudaMemcpy(p.data(), perm, M * 4, cudaMemcpyDeviceToHost));
    unsigned long long x = 1469598103934665603ull; for (int v : p) { x ^= unsigned(v); x *= 1099511628211ull; } return x; };
  bool grouped = true;
  for (int r = 0; r < 5; ++r) {
    run_atomic(); h_atomic.insert(digest());
    std::vector<int> seen(M, 0);
    for (int e = 0; e < E; ++e) for (int q = oref[e]; q < oref[e + 1]; ++q) { grouped &= h[p[q]] == e; seen[p[q]]++; }
    for (int v : seen) grouped &= v == 1;
    run_sort(); h_sort.insert(digest());
  }
  check("atomic scatter: every segment holds exactly its expert's rows", grouped);
  check("radix-sort scatter == stable CPU order", p == pref);

  // what a host round trip costs (e.g. counts.tolist() to size an all-to-all), even on an idle GPU
  std::vector<double> rt(21);
  for (auto& v : rt) v = wall_ms([&] { CUDA_CHECK(cudaMemcpy(c.data(), counts, E * 4, cudaMemcpyDeviceToHost)); });
  std::sort(rt.begin(), rt.end());

  result("assignments", M, "rows", "49,152 tokens x top-6");
  result("rows_per_expert", double(M) / E, "rows", "average; with EP8 a GPU receives ~6,144 per local expert");
  result("hist_us", t_hist * 1e3, "us", "shared-memory int atomics");
  result("scan384_us", t_scan * 1e3, "us", "one block, 12 warps");
  result("scatter_atomic_us", t_atomic * 1e3, "us", "atomic cursor per expert");
  result("radix_sort_us", t_sort * 1e3, "us", "stable, deterministic");
  result("d2h_roundtrip_us", rt[10] * 1e3, "us", "1.5 KB cudaMemcpy D2H on an idle GPU (median)");
  result("distinct_perm_atomic", double(h_atomic.size()), "of 5", "segment-internal order changes");
  result("distinct_perm_sort", double(h_sort.size()), "of 5", "fixed order");
  check("stable sort is bitwise reproducible", h_sort.size() == 1);
  return finish();
}
