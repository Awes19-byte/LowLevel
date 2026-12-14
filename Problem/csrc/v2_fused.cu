// v2_fused: attention in one kernel with online softmax. S and P never go to global memory.
//
// One block computes O for kBlockM = 64 query rows of one (batch, head). It loads that Q tile into
// shared memory once, then walks the keys in tiles of kBlockN = 64 rows. For each key tile t:
//
//   K_t, V_t -> shared memory            16-byte loads, coalesced, kept in the input type
//   S_t   = scale * Q K_t^T              64 x 64, fp32, in registers
//   m_new = max(m, rowmax(S_t))          m, l: running row max and row sum, fp32, in registers
//   alpha = exp(m - m_new)               how much the earlier terms must shrink
//   P_t   = exp(S_t - m_new)             fp32, passed to the other threads through shared memory
//   l     = alpha * l + rowsum(P_t)
//   O     = alpha * O + P_t V_t          fp32, in registers
//   m     = m_new
//
// and finally writes O / l. Guide section 0.3 explains why this equals softmax(S) V.
//
// Input types, as in v1: fp16, bf16, fp8 e4m3 and fp8 e5m2 (q, k and v all the same type). Tiles stay
// in the input type in shared memory, so fp8 tiles take half the space of fp16 ones, and values are
// converted to fp32 when they are read, two per conversion. All the math is fp32. o has the input's
// type, except for fp8 inputs, where it is fp16 (see v1_naive.cu). Head dimension: 64 or 128.
//
// Thread layout: 16 x 16 threads. Thread (tx, ty) owns
//   - the S and P entries at tile rows ty + 16*r (r < 4) and key columns tx + 16*c (c < 4),
//   - the O entries at the same 4 rows and the D/16 consecutive columns starting at tx * D/16.
// Owning the same rows in both keeps each row's m and l in that thread's registers. The 16 threads
// that share a row form one half-warp, so a row max or a row sum takes 4 shuffles.
//
// CUDA cores only. Left for later versions, on purpose:
//   v3  tensor cores (mma.sync) for both matmuls
//   v4  cp.async: load tile t+1 while computing tile t (here loading and computing alternate)
//   v5  XOR swizzle (here shared-memory rows are padded instead; see kPadBytes)
//   v6  skipping key tiles the causal mask hides entirely (here they are computed, then masked,
//       so causal takes about as long as non-causal)
//   v7  exp2f with log2(e) folded into the scale, tuned tile sizes
//
// One call launches 1 kernel: `ncu -c 1`.

#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>

#include <cmath>
#include <cstdint>

namespace {

constexpr int kBlockM = 64;    // query rows per block
constexpr int kBlockN = 64;    // keys per tile
constexpr int kThreadsX = 16;  // threads along the key (and output-column) direction: one half-warp
constexpr int kThreadsY = 16;  // threads along the query direction
constexpr int kThreads = kThreadsX * kThreadsY;
constexpr int kRowsPerThread = kBlockM / kThreadsY;  // 4
constexpr int kColsPerThread = kBlockN / kThreadsX;  // 4
// Extra bytes after each row of Q, K and V in shared memory. Without them, the 16 key rows a
// half-warp reads in the S loop sit 64 to 256 bytes apart, in the same banks: up to an 8-way bank
// conflict on every K read. 16 bytes moves each row to the next group of 4 banks. Set it to 0 and
// compare `l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_ld.sum` in ncu.
constexpr int kPadBytes = 16;
// Floats between two rows of P in shared memory. The 16 extra floats put the two half-warps of a
// warp, which write P rows r and r + 1, in different banks.
constexpr int kPRowStride = kBlockN + 16;
constexpr int kMaxGridY = 65535;  // hardware limit for gridDim.y

static_assert(kThreadsX == 16, "row reductions use the 16 lanes of a half-warp");
static_assert(kBlockM % kThreadsY == 0 && kBlockN % kThreadsX == 0, "tiles must split evenly");
static_assert(kBlockN % 4 == 0, "the PV loop reads P four columns at a time");
static_assert(kPadBytes % 16 == 0, "rows must stay 16-byte aligned for vector loads");

// Where each tile lives in dynamic shared memory, in bytes.
template <typename T, int D>
struct SmemLayout {
    static constexpr int kRowBytes = D * static_cast<int>(sizeof(T));  // one row of Q, K or V
    static constexpr int kRowStride = kRowBytes + kPadBytes;          // bytes between two rows
    static constexpr int kQ = 0;
    static constexpr int kK = kQ + kBlockM * kRowStride;
    static constexpr int kV = kK + kBlockN * kRowStride;
    static constexpr int kP = kV + kBlockN * kRowStride;
    static constexpr int kBytes = kP + kBlockM * kPRowStride * static_cast<int>(sizeof(float));
    static_assert(kRowBytes % 16 == 0, "a row must be a whole number of 16-byte chunks");

    // Blocks that fit in one SM's 100 KiB of shared memory (the driver reserves 1 KiB per block),
    // capped at 2. It is also the register target in __launch_bounds__: 2 blocks of 256 threads
    // leave 128 registers per thread, 1 block leaves 255. fp16 and bf16 at D=128 need 71 KiB, so
    // only 1 block fits and capping their registers at 128 would only add spills.
    static constexpr int kBlocksPerSm = 2 * (kBytes + 1024) <= 100 * 1024 ? 2 : 1;
};

// N values of T moved by one vector instruction (N * sizeof(T) = 4, 8 or 16 bytes).
template <typename T, int N>
struct alignas(N * sizeof(T)) Pack {
    T v[N];
};

// Two consecutive values of each input type, converted to fp32 (2-byte aligned pointers).
// Explicit intrinsics, because PyTorch compiles with __CUDA_NO_HALF_CONVERSIONS__ and friends.
__device__ __forceinline__ float2 to_float2(const __half* p) {
    return __half22float2(*reinterpret_cast<const __half2*>(p));
}
__device__ __forceinline__ float2 to_float2(const __nv_bfloat16* p) {
    return __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(p));
}
// fp8 x2 -> fp16 x2 is exact and one instruction on sm_89; fp16 -> fp32 is exact too.
__device__ __forceinline__ float2 to_float2(const __nv_fp8_e4m3* p) {
    const auto pair = *reinterpret_cast<const __nv_fp8x2_storage_t*>(p);
    return __half22float2(__half2(__nv_cvt_fp8x2_to_halfraw2(pair, __NV_E4M3)));
}
__device__ __forceinline__ float2 to_float2(const __nv_fp8_e5m2* p) {
    const auto pair = *reinterpret_cast<const __nv_fp8x2_storage_t*>(p);
    return __half22float2(__half2(__nv_cvt_fp8x2_to_halfraw2(pair, __NV_E5M2)));
}

template <typename T>
__device__ __forceinline__ T from_float(float x);
template <>
__device__ __forceinline__ __half from_float<__half>(float x) { return __float2half(x); }
template <>
__device__ __forceinline__ __nv_bfloat16 from_float<__nv_bfloat16>(float x) { return __float2bfloat16(x); }

// Max and sum over the 16 lanes of a half-warp (lanes 0-15 or 16-31); every lane gets the result.
__device__ __forceinline__ float half_warp_max(float x) {
#pragma unroll
    for (int offset = 8; offset > 0; offset >>= 1) x = fmaxf(x, __shfl_xor_sync(0xffffffffu, x, offset));
    return x;
}
__device__ __forceinline__ float half_warp_sum(float x) {
#pragma unroll
    for (int offset = 8; offset > 0; offset >>= 1) x += __shfl_xor_sync(0xffffffffu, x, offset);
    return x;
}

__device__ __forceinline__ float component(const float4& f, int i) {
    return i == 0 ? f.x : i == 1 ? f.y : i == 2 ? f.z : f.w;
}

template <typename T>
__device__ __forceinline__ const T* smem_row(const unsigned char* tile, int row_stride, int row) {
    return reinterpret_cast<const T*>(tile + row * row_stride);
}

// Copies rows [row0, row0 + kRows) of one head ([n, D] in global memory) to a shared-memory tile.
// The rows are contiguous in global memory, so consecutive threads read consecutive 16-byte chunks:
// fully coalesced. Rows past the end of the sequence are filled with zeros, never left uninitialized
// (0 * NaN would poison O).
template <typename T, int D, int kRows>
__device__ __forceinline__ void load_tile(const T* __restrict__ src, int row0, int n, unsigned char* dst) {
    using Layout = SmemLayout<T, D>;
    constexpr int kChunksPerRow = Layout::kRowBytes / 16;
    constexpr int kChunks = kRows * kChunksPerRow;
    const int tid = threadIdx.y * kThreadsX + threadIdx.x;
#pragma unroll
    for (int step = 0; step < (kChunks + kThreads - 1) / kThreads; ++step) {
        const int idx = tid + step * kThreads;
        if (kChunks % kThreads != 0 && idx >= kChunks) break;
        const int row = idx / kChunksPerRow;
        const int chunk = idx % kChunksPerRow;
        uint4 value = make_uint4(0u, 0u, 0u, 0u);
        if (row0 + row < n) {
            value = reinterpret_cast<const uint4*>(src + static_cast<int64_t>(row0 + row) * D)[chunk];
        }
        *reinterpret_cast<uint4*>(dst + row * Layout::kRowStride + chunk * 16) = value;
    }
}

template <typename T, typename OutT, int D>
__global__ void __launch_bounds__(kThreads, SmemLayout<T, D>::kBlocksPerSm)
    myfa_v2_kernel(const T* __restrict__ q, const T* __restrict__ k, const T* __restrict__ v,
                   OutT* __restrict__ o, int n, float scale, bool causal) {
    using Layout = SmemLayout<T, D>;
    constexpr int kVec = 16 / static_cast<int>(sizeof(T));  // values per 16-byte shared-memory load
    constexpr int kOutCols = D / kThreadsX;                   // O columns per thread: 8 (D=128) or 4
    static_assert(kOutCols % 2 == 0, "values are converted in pairs");

    extern __shared__ __align__(16) unsigned char smem[];
    unsigned char* q_s = smem + Layout::kQ;
    unsigned char* k_s = smem + Layout::kK;
    unsigned char* v_s = smem + Layout::kV;
    float* p_s = reinterpret_cast<float*>(smem + Layout::kP);

    const int tx = threadIdx.x;
    const int ty = threadIdx.y;
    const int q0 = blockIdx.x * kBlockM;
    const int64_t head_offset = static_cast<int64_t>(blockIdx.y) * n * D;  // blockIdx.y = b * H + h
    q += head_offset;
    k += head_offset;
    v += head_offset;
    o += head_offset;

    // Q is loaded once and reused for every key tile. The first __syncthreads in the loop makes it visible.
    load_tile<T, D, kBlockM>(q, q0, n, q_s);

    float row_max[kRowsPerThread];
    float row_sum[kRowsPerThread];
    float acc[kRowsPerThread][kOutCols];
#pragma unroll
    for (int r = 0; r < kRowsPerThread; ++r) {
        row_max[r] = -INFINITY;
        row_sum[r] = 0.0f;
#pragma unroll
        for (int c = 0; c < kOutCols; ++c) acc[r][c] = 0.0f;
    }

    for (int kv0 = 0; kv0 < n; kv0 += kBlockN) {
        __syncthreads();  // every thread is done reading the previous K, V and P tiles
        load_tile<T, D, kBlockN>(k, kv0, n, k_s);
        load_tile<T, D, kBlockN>(v, kv0, n, v_s);
        __syncthreads();  // the new tiles are visible to every thread

        // 1. S = Q K^T for this thread's 4 x 4 entries, 16 bytes of Q and K per shared-memory load.
        float s[kRowsPerThread][kColsPerThread] = {};
        // Unrolled by 2, not fully: full unrolling lets the compiler hoist later loads early, which
        // costs registers, and under a 128-register cap that ends in spills.
#pragma unroll 2
        for (int k0 = 0; k0 < D; k0 += kVec) {
            Pack<T, kVec> q_pack[kRowsPerThread];
            Pack<T, kVec> k_pack[kColsPerThread];
#pragma unroll
            for (int r = 0; r < kRowsPerThread; ++r) {
                q_pack[r] = *reinterpret_cast<const Pack<T, kVec>*>(
                    smem_row<T>(q_s, Layout::kRowStride, ty + kThreadsY * r) + k0);
            }
#pragma unroll
            for (int c = 0; c < kColsPerThread; ++c) {
                k_pack[c] = *reinterpret_cast<const Pack<T, kVec>*>(
                    smem_row<T>(k_s, Layout::kRowStride, tx + kThreadsX * c) + k0);
            }
#pragma unroll
            for (int e = 0; e < kVec; e += 2) {
                float2 qf[kRowsPerThread];
                float2 kf[kColsPerThread];
#pragma unroll
                for (int r = 0; r < kRowsPerThread; ++r) qf[r] = to_float2(&q_pack[r].v[e]);
#pragma unroll
                for (int c = 0; c < kColsPerThread; ++c) kf[c] = to_float2(&k_pack[c].v[e]);
#pragma unroll
                for (int r = 0; r < kRowsPerThread; ++r) {
#pragma unroll
                    for (int c = 0; c < kColsPerThread; ++c) {
                        s[r][c] = fmaf(qf[r].x, kf[c].x, s[r][c]);
                        s[r][c] = fmaf(qf[r].y, kf[c].y, s[r][c]);
                    }
                }
            }
        }

        // 2. Online softmax, row by row. The masks: keys past the end of the sequence, and the causal mask.
#pragma unroll
        for (int r = 0; r < kRowsPerThread; ++r) {
            const int i = q0 + ty + kThreadsY * r;
            float tile_max = -INFINITY;
#pragma unroll
            for (int c = 0; c < kColsPerThread; ++c) {
                const int j = kv0 + tx + kThreadsX * c;
                const bool visible = j < n && (!causal || j <= i);
                s[r][c] = visible ? s[r][c] * scale : -INFINITY;
                tile_max = fmaxf(tile_max, s[r][c]);
            }
            tile_max = half_warp_max(tile_max);
            // Finite from the first tile on: tiles are visited from key 0, which every row can see.
            // (A row that had seen only masked keys would get exp(-inf + inf) = NaN here.)
            const float m_new = fmaxf(row_max[r], tile_max);
            const float alpha = expf(row_max[r] - m_new);  // 0 on the first tile, where row_max = -inf
            float tile_sum = 0.0f;
#pragma unroll
            for (int c = 0; c < kColsPerThread; ++c) {
                const float p = expf(s[r][c] - m_new);  // masked entries: exp(-inf) = 0
                tile_sum += p;
                p_s[(ty + kThreadsY * r) * kPRowStride + tx + kThreadsX * c] = p;
            }
            row_sum[r] = alpha * row_sum[r] + half_warp_sum(tile_sum);
            row_max[r] = m_new;
#pragma unroll
            for (int c = 0; c < kOutCols; ++c) acc[r][c] *= alpha;
        }
        __syncthreads();  // P is complete: each thread needs the P entries the other 15 threads of its rows wrote

        // 3. O += P V for this thread's 4 rows x kOutCols columns. P is read 4 keys at a time (float4).
#pragma unroll 4
        for (int j0 = 0; j0 < kBlockN; j0 += 4) {
            float4 p4[kRowsPerThread];
#pragma unroll
            for (int r = 0; r < kRowsPerThread; ++r) {
                p4[r] = *reinterpret_cast<const float4*>(&p_s[(ty + kThreadsY * r) * kPRowStride + j0]);
            }
#pragma unroll
            for (int jj = 0; jj < 4; ++jj) {
                const auto v_pack = *reinterpret_cast<const Pack<T, kOutCols>*>(
                    smem_row<T>(v_s, Layout::kRowStride, j0 + jj) + tx * kOutCols);
                float vf[kOutCols];
#pragma unroll
                for (int e = 0; e < kOutCols; e += 2) {
                    const float2 pair = to_float2(&v_pack.v[e]);
                    vf[e] = pair.x;
                    vf[e + 1] = pair.y;
                }
#pragma unroll
                for (int r = 0; r < kRowsPerThread; ++r) {
                    const float p = component(p4[r], jj);
#pragma unroll
                    for (int c = 0; c < kOutCols; ++c) acc[r][c] = fmaf(p, vf[c], acc[r][c]);
                }
            }
        }
    }

    // 4. O = acc / l, one vector store per row (coalesced: the 16 threads of a row write consecutive chunks).
#pragma unroll
    for (int r = 0; r < kRowsPerThread; ++r) {
        const int i = q0 + ty + kThreadsY * r;
        if (i >= n) continue;  // padding rows of the last query tile
        const float inv_sum = 1.0f / row_sum[r];
        Pack<OutT, kOutCols> out;
#pragma unroll
        for (int c = 0; c < kOutCols; ++c) out.v[c] = from_float<OutT>(acc[r][c] * inv_sum);
        *reinterpret_cast<Pack<OutT, kOutCols>*>(o + static_cast<int64_t>(i) * D + tx * kOutCols) = out;
    }
}

template <typename T, typename OutT, int D>
void launch(const torch::Tensor& q, const torch::Tensor& k, const torch::Tensor& v, torch::Tensor& o, bool causal) {
    constexpr int smem_bytes = SmemLayout<T, D>::kBytes;
    static_assert(smem_bytes <= 101376, "more than the 99 KiB of shared memory a block can have on sm_89");
    const int n = static_cast<int>(q.size(2));
    const unsigned heads = static_cast<unsigned>(q.size(0) * q.size(1));
    const float scale = 1.0f / std::sqrt(static_cast<float>(D));

    auto* kernel = &myfa_v2_kernel<T, OutT, D>;
    // A kernel must opt in to more than 48 KiB of dynamic shared memory.
    C10_CUDA_CHECK(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, smem_bytes));
    const dim3 grid((n + kBlockM - 1) / kBlockM, heads);
    kernel<<<grid, dim3(kThreadsX, kThreadsY), smem_bytes, at::cuda::getCurrentCUDAStream()>>>(
        static_cast<const T*>(q.data_ptr()), static_cast<const T*>(k.data_ptr()),
        static_cast<const T*>(v.data_ptr()), static_cast<OutT*>(o.data_ptr()), n, scale, causal);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

template <typename T, typename OutT>
void launch_for_head_dim(const torch::Tensor& q, const torch::Tensor& k, const torch::Tensor& v,
                         torch::Tensor& o, bool causal) {
    if (q.size(3) == 64) {
        launch<T, OutT, 64>(q, k, v, o, causal);
    } else {
        launch<T, OutT, 128>(q, k, v, o, causal);
    }
}

}  // namespace

torch::Tensor forward(torch::Tensor q, torch::Tensor k, torch::Tensor v, bool causal) {
    const auto dtype = q.scalar_type();
    const bool is_fp8 = dtype == torch::kFloat8_e4m3fn || dtype == torch::kFloat8_e5m2;
    TORCH_CHECK(dtype == torch::kHalf || dtype == torch::kBFloat16 || is_fp8,
                "q, k, v must be fp16, bf16, float8_e4m3fn or float8_e5m2, got ", dtype);
    for (const auto& t : {q, k, v}) {
        TORCH_CHECK(t.is_cuda(), "q, k, v must be CUDA tensors");
        TORCH_CHECK(t.scalar_type() == dtype, "q, k, v must have the same dtype, got ", q.scalar_type(), ", ",
                    k.scalar_type(), ", ", v.scalar_type());
        TORCH_CHECK(t.dim() == 4 && t.is_contiguous(), "q, k, v must be contiguous [B, H, N, d]");
    }
    TORCH_CHECK(k.sizes() == q.sizes() && v.sizes() == q.sizes(), "q, k, v must have the same shape");
    TORCH_CHECK(q.size(3) == 64 || q.size(3) == 128, "head dimension must be 64 or 128, got ", q.size(3));
    TORCH_CHECK(q.size(0) * q.size(1) <= kMaxGridY, "B * H must be <= ", kMaxGridY, " (grid limit), got ",
                q.size(0) * q.size(1));
    const at::cuda::OptionalCUDAGuard device_guard(q.device());

    // fp8 has too few bits for the output: fp16 instead (see the top of the file).
    auto o = torch::empty_like(q, q.options().dtype(is_fp8 ? torch::kHalf : dtype));
    if (o.numel() == 0) return o;

    switch (dtype) {
        case torch::kHalf:
            launch_for_head_dim<__half, __half>(q, k, v, o, causal);
            break;
        case torch::kBFloat16:
            launch_for_head_dim<__nv_bfloat16, __nv_bfloat16>(q, k, v, o, causal);
            break;
        case torch::kFloat8_e4m3fn:  // PyTorch's e4m3fn is NVIDIA's e4m3: max 448, no infinities
            launch_for_head_dim<__nv_fp8_e4m3, __half>(q, k, v, o, causal);
            break;
        case torch::kFloat8_e5m2:
            launch_for_head_dim<__nv_fp8_e5m2, __half>(q, k, v, o, causal);
            break;
        default:
            TORCH_CHECK(false, "unreachable: dtype checked above");
    }
    return o;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("forward", &forward, "v2_fused attention: forward(q, k, v, causal) -> o", py::arg("q"), py::arg("k"),
          py::arg("v"), py::arg("causal"));
}
