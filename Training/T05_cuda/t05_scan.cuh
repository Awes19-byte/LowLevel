// t05_scan.cuh -- warp- and block-level inclusive scans (prefix sums) built on __shfl_up_sync.
#pragma once
#include <cuda_runtime.h>

constexpr unsigned SCAN_FULL = 0xffffffffu;

// Hillis-Steele inside one warp: 5 steps; after step k each lane holds the sum of the 2^k values ending at it.
__device__ __forceinline__ int warp_incl_scan(int v) {
  const int lane = threadIdx.x & 31;
  for (int off = 1; off < 32; off <<= 1) {
    const int u = __shfl_up_sync(SCAN_FULL, v, off);   // value from lane - off (lanes < off get their own value back)
    if (lane >= off) v += u;
  }
  return v;
}

// Inclusive scan of one int per thread across the whole block (blockDim.x a multiple of 32, <= 1024).
// 1) each warp scans its 32 values; 2) lane 31 publishes the warp total; 3) warp 0 scans the totals;
// 4) every warp adds the total of the warps before it. *total (optional) receives the block sum.
__device__ __forceinline__ int block_incl_scan(int v, int* total = nullptr) {
  __shared__ int warp_tot[32];
  const int lane = threadIdx.x & 31, wid = threadIdx.x >> 5, nw = blockDim.x >> 5;
  v = warp_incl_scan(v);
  if (lane == 31) warp_tot[wid] = v;
  __syncthreads();
  if (wid == 0) {
    int w = lane < nw ? warp_tot[lane] : 0;
    w = warp_incl_scan(w);
    if (lane < nw) warp_tot[lane] = w;
  }
  __syncthreads();
  if (wid > 0) v += warp_tot[wid - 1];
  if (total) *total = warp_tot[nw - 1];
  __syncthreads();                                      // warp_tot is reused by the next call
  return v;
}
