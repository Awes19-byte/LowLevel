// v3_mma: v2's algorithm with both matmuls on tensor cores (mma.sync). P never leaves the registers.
//
// Same math as v2 (online softmax, guide section 0.3); what changes is who multiplies. One block computes O
// for kBlockM = 64 query rows of one (batch, head) with 4 warps, and each warp owns 16 of those rows from
// start to end: their Q fragments, S and P, running max m and sum l, and O accumulators all stay in that
// warp's registers. For each key tile t (kBlockN = 64 keys):
//
//   K_t, V_t -> shared memory           as in v2: 16-byte loads, rows padded by 16 bytes
//   S   = Q K_t^T     (16 x 64 a warp)   mma; K fragments read with ldmatrix
//   online softmax on S, in registers    the 4 threads that share a row are a quad: 2 shuffles
//   O  += P V_t       (16 x D a warp)    mma; P comes straight from S's registers, V with ldmatrix.trans
//
// The tensor-core instruction, mma.sync.m16n8kK:  D (16 x 8, fp32) = A (16 x K) * B (K x 8) + C (16 x 8, fp32).
// One instruction always consumes 32 bytes of each row of A and each column of B: K = 16 for fp16 and bf16,
// K = 32 for fp8. So the Q K^T loop is the same code for every input type, counted in bytes.
//
// Input types (q, k and v all the same):
//   fp16, bf16       both matmuls on the m16n8k16 instruction of that type. P is rounded to that type before
//                    P V, as in SDPA. o has the input type.
//   fp8 e4m3, e5m2   Q K^T on the fp8 tensor cores (m16n8k32): Q and K stay fp8 from global memory to the
//                    tensor core, at twice the fp16 rate. Measured: they don't keep full fp32 precision while
//                    accumulating (about 2^-12 relative), so the error is 1.3-3x v2's, still within 1.4e-3.
//                    V is widened to fp16 (exactly) while it is copied to shared memory, and P V runs in fp16
//                    as for fp16 inputs: P in fp8 measured 7e-3 (non-causal) to 5e-2 (causal). o is fp16.
//                    How these were measured: guide section 0.4.
// Head dimension: 64 or 128.
//
// Fragment layouts (PTX ISA, "Warp-level matrix fragment mma.m16n8k16" and "...m16n8k32"). In a warp,
// lane = 4 * g + c, with g = lane / 4 (0..7) and c = lane % 4. Each thread holds
//   accumulator C, D (16 x 8 fp32)   rows g and g + 8, columns 2c and 2c + 1               4 floats
//   A (16 rows x 32 bytes)           rows g and g + 8, bytes 4c..4c+3 and 16+4c..16+4c+3   4 registers
//   B (32 bytes x 8 columns)         column g, bytes 4c..4c+3 and 16+4c..16+4c+3            2 registers
// The accumulators of two neighbouring 16 x 8 tiles of S, rounded to 16 bits, have exactly the layout of one
// 16 x 16 A fragment. That is why P can feed the second mma without going through shared memory
// (the FlashAttention-2 trick; v2 had to pass P through shared memory).
//
// ldmatrix.x4 loads four 8 x 8 matrices of 16-bit values (8 rows of 16 bytes each) from shared memory; thread
// t gives the address of row t % 8 of matrix t / 8 and receives, from each matrix, bytes 4c..4c+3 of row g:
// the A and B layouts above. With .trans it receives a column pair instead, which turns the row-major V tile
// into B fragments of P V (16-bit values only, hence fp16 V for fp8 inputs).
//
// Left for later versions, as in v2:
//   v4  cp.async: load tile t+1 while computing tile t (here loading and computing still alternate)
//   v5  XOR swizzle (here rows are padded, which also makes every ldmatrix conflict-free)
//   v6  skipping key tiles the causal mask hides entirely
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
#include <type_traits>

namespace {

constexpr int kBlockM = 64;               // query rows per block
constexpr int kBlockN = 64;               // keys per tile
constexpr int kWarps = 4;
constexpr int kThreads = kWarps * 32;
constexpr int kRowsPerWarp = 16;          // one mma tile tall
constexpr int kSTiles = kBlockN / 8;      // a warp's S (16 x 64) is 8 accumulator tiles of 16 x 8
constexpr int kPadBytes = 16;             // after each shared-memory row, as in v2 (see SmemLayout)
constexpr int kMaxGridY = 65535;          // hardware limit for gridDim.y

static_assert(kBlockM == kWarps * kRowsPerWarp, "each warp owns 16 query rows");
static_assert(kSTiles % 2 == 0 && kBlockN % 16 == 0, "S tiles are read in pairs; P V steps over 16 keys");
static_assert(kPadBytes % 16 == 0, "rows must stay 16-byte aligned for ldmatrix and vector stores");

template <typename T>
constexpr bool kIsFp8 = std::is_same_v<T, __nv_fp8_e4m3> || std::is_same_v<T, __nv_fp8_e5m2>;

// Where each tile lives in dynamic shared memory, in bytes.
//
// Q is needed in shared memory only until each warp has copied its fragments into registers, so K_s
// reuses Q_s's space: shared memory per block is K + V, not Q + K + V. With 16 bytes of padding, the 8 rows
// one ldmatrix reads (row stride 272, 144 or 80 bytes) start in 8 different groups of 4 banks: no conflicts.
template <typename T, int D>
struct SmemLayout {
    using PV = std::conditional_t<kIsFp8<T>, __half, T>;                // type of P and V in P V
    static constexpr int kQKRowBytes = D * static_cast<int>(sizeof(T));    // one row of Q or K
    static constexpr int kVRowBytes = D * static_cast<int>(sizeof(PV));    // one row of V in shared memory
    static constexpr int kQKStride = kQKRowBytes + kPadBytes;
    static constexpr int kVStride = kVRowBytes + kPadBytes;
    static constexpr int kQ = 0;
    static constexpr int kK = 0;                                           // same space as Q (see above)
    static constexpr int kV = (kBlockM > kBlockN ? kBlockM : kBlockN) * kQKStride;
    static constexpr int kBytes = kV + kBlockN * kVStride;
    static_assert(kQKRowBytes % 32 == 0, "one mma consumes 32 bytes of each row");
    static_assert(kVRowBytes % 32 == 0, "P V reads V 16 columns at a time");

    // Blocks that fit in one SM's 100 KiB of shared memory (the driver reserves 1 KiB per block), at most 4.
    // It is the register target of __launch_bounds__: the compiler keeps registers low enough for that many
    // blocks to run together. The cap of 4 keeps that target at 128 registers or more (65,536 registers per
    // SM / (4 blocks * 128 threads)); below that, the 16 x 128 O accumulator alone would cause spills.
    // fp16 d=128: 2 blocks (228 registers), fp8 d=128: 3 (168), d=64: 4 (128).
    static constexpr int kBlocksPerSm = (100 * 1024) / (kBytes + 1024) < 4 ? (100 * 1024) / (kBytes + 1024) : 4;
};

// ------------------------------------------------------------------------------------------------ tensor cores

// d += a * b for one 16 x 8 output tile. a: 16 rows x 32 bytes, b: 32 bytes x 8 columns (layouts at the top).
template <typename T>
__device__ __forceinline__ void mma_16x8x32bytes(float (&d)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
    if constexpr (std::is_same_v<T, __half>) {
        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                     : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
                     : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
    } else if constexpr (std::is_same_v<T, __nv_bfloat16>) {
        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                     : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
                     : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
    } else if constexpr (std::is_same_v<T, __nv_fp8_e4m3>) {
        // fp8 tensor cores: sm_89 and later.
        asm volatile("mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                     : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
                     : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
    } else {
        static_assert(std::is_same_v<T, __nv_fp8_e5m2>, "unsupported mma input type");
        asm volatile("mma.sync.aligned.m16n8k32.row.col.f32.e5m2.e5m2.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                     : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
                     : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
    }
}

// Four 8 x 8 matrices of 16-bit values from shared memory; this thread gives the address of row lane % 8 of
// matrix lane / 8 (each row: 16 contiguous, 16-byte-aligned bytes).
__device__ __forceinline__ void ldmatrix_x4(uint32_t (&r)[4], const unsigned char* row) {
    const auto addr = static_cast<uint32_t>(__cvta_generic_to_shared(row));
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
                 : "r"(addr));
}
__device__ __forceinline__ void ldmatrix_x4_trans(uint32_t (&r)[4], const unsigned char* row) {
    const auto addr = static_cast<uint32_t>(__cvta_generic_to_shared(row));
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
                 : "r"(addr));
}

// ------------------------------------------------------------------------------------------------ conversions
// Explicit intrinsics, because PyTorch compiles with __CUDA_NO_HALF_CONVERSIONS__ and friends.

// Two fp32 values rounded into one register of two 16-bit values, lo in the low half (an A fragment register).
template <typename T>
__device__ __forceinline__ uint32_t pack2(float lo, float hi) {
    if constexpr (std::is_same_v<T, __half>) {
        const __half2 h = __floats2half2_rn(lo, hi);
        return *reinterpret_cast<const uint32_t*>(&h);
    } else {
        static_assert(std::is_same_v<T, __nv_bfloat16>, "P is fp16 or bf16");
        const __nv_bfloat162 h = __floats2bfloat162_rn(lo, hi);
        return *reinterpret_cast<const uint32_t*>(&h);
    }
}

template <typename T>
__device__ __forceinline__ void store2(T* dst, float lo, float hi) {
    if constexpr (std::is_same_v<T, __half>) {
        *reinterpret_cast<__half2*>(dst) = __floats2half2_rn(lo, hi);
    } else {
        static_assert(std::is_same_v<T, __nv_bfloat16>, "o is fp16 or bf16");
        *reinterpret_cast<__nv_bfloat162*>(dst) = __floats2bfloat162_rn(lo, hi);
    }
}

// 16 fp8 values (one 16-byte load) -> 16 fp16 values (two 16-byte stores). Exact: every fp8 value is an fp16
// value. One instruction per pair on sm_89.
template <typename T>
__device__ __forceinline__ void fp8x16_to_half(const uint4& in, uint4& lo, uint4& hi) {
    constexpr __nv_fp8_interpretation_t kKind = std::is_same_v<T, __nv_fp8_e4m3> ? __NV_E4M3 : __NV_E5M2;
    const auto* pairs = reinterpret_cast<const __nv_fp8x2_storage_t*>(&in);
    uint32_t out[8];
#pragma unroll
    for (int p = 0; p < 8; ++p) {
        const __half2_raw h = __nv_cvt_fp8x2_to_halfraw2(pairs[p], kKind);
        out[p] = static_cast<uint32_t>(h.x) | (static_cast<uint32_t>(h.y) << 16);
    }
    lo = make_uint4(out[0], out[1], out[2], out[3]);
    hi = make_uint4(out[4], out[5], out[6], out[7]);
}

// ------------------------------------------------------------------------------------------------ loading

// Copies rows [row0, row0 + kRows) of one head ([n, D] in global memory, type Src) to a shared-memory tile of
// type Dst: Dst = Src, or fp16 for fp8 V. 16-byte loads, consecutive threads on consecutive chunks (coalesced);
// the loop is unrolled, so all of a thread's loads are in flight together. Rows past the end of the sequence
// are filled with zeros, never left uninitialized (0 * NaN would poison O).
template <typename Src, typename Dst, int D, int kRows>
__device__ __forceinline__ void load_tile(const Src* __restrict__ src, int row0, int n, unsigned char* dst,
                                          int dst_stride) {
    constexpr int kChunksPerRow = D * static_cast<int>(sizeof(Src)) / 16;
    constexpr int kChunks = kRows * kChunksPerRow;
    constexpr int kWiden = static_cast<int>(sizeof(Dst) / sizeof(Src));  // 1, or 2 for fp8 -> fp16
    static_assert(kChunks % kThreads == 0, "every thread copies the same number of chunks");
    static_assert(kWiden == 1 || (kIsFp8<Src> && std::is_same_v<Dst, __half>), "only fp8 -> fp16 widens");
#pragma unroll
    for (int step = 0; step < kChunks / kThreads; ++step) {
        const int idx = threadIdx.x + step * kThreads;
        const int row = idx / kChunksPerRow;
        const int chunk = idx % kChunksPerRow;
        uint4 value = make_uint4(0u, 0u, 0u, 0u);
        if (row0 + row < n) {
            value = reinterpret_cast<const uint4*>(src + static_cast<int64_t>(row0 + row) * D)[chunk];
        }
        unsigned char* out = dst + row * dst_stride + chunk * 16 * kWiden;
        if constexpr (kWiden == 1) {
            *reinterpret_cast<uint4*>(out) = value;
        } else {
            uint4 lo, hi;
            fp8x16_to_half<Src>(value, lo, hi);
            reinterpret_cast<uint4*>(out)[0] = lo;
            reinterpret_cast<uint4*>(out)[1] = hi;
        }
    }
}

// Max and sum over the 4 lanes of a quad (the 4 threads holding one row of an accumulator tile).
__device__ __forceinline__ float quad_max(float x) {
    x = fmaxf(x, __shfl_xor_sync(0xffffffffu, x, 1));
    return fmaxf(x, __shfl_xor_sync(0xffffffffu, x, 2));
}
__device__ __forceinline__ float quad_sum(float x) {
    x += __shfl_xor_sync(0xffffffffu, x, 1);
    return x + __shfl_xor_sync(0xffffffffu, x, 2);
}

// ------------------------------------------------------------------------------------------------ the kernel

template <typename T, typename OutT, int D>
__global__ void __launch_bounds__(kThreads, SmemLayout<T, D>::kBlocksPerSm)
    myfa_v3_kernel(const T* __restrict__ q, const T* __restrict__ k, const T* __restrict__ v,
                   OutT* __restrict__ o, int n, float scale, bool causal) {
    using Layout = SmemLayout<T, D>;
    using PV = typename Layout::PV;
    constexpr int kQKSteps = Layout::kQKRowBytes / 32;  // mma steps along d for Q K^T: 8 (fp16, d=128) or 4
    constexpr int kOTiles = D / 8;                       // a warp's O (16 x D) is D/8 accumulator tiles of 16 x 8

    extern __shared__ __align__(16) unsigned char smem[];
    unsigned char* q_s = smem + Layout::kQ;
    unsigned char* k_s = smem + Layout::kK;
    unsigned char* v_s = smem + Layout::kV;

    const int warp = threadIdx.x / 32;
    const int lane = threadIdx.x % 32;
    const int g = lane / 4;  // this thread's rows in every accumulator tile: g and g + 8
    const int c = lane % 4;  // and its columns: 2c and 2c + 1
    const int q0 = blockIdx.x * kBlockM;
    const int64_t head_offset = static_cast<int64_t>(blockIdx.y) * n * D;  // blockIdx.y = b * H + h
    q += head_offset;
    k += head_offset;
    v += head_offset;
    o += head_offset;

    // Rows and byte offsets this lane gives to ldmatrix.x4. A-style (Q and V): matrices ordered
    // (rows 0-7, bytes 0-15), (rows 8-15, bytes 0-15), (rows 0-7, bytes 16-31), (rows 8-15, bytes 16-31).
    // B-style (K): (keys 0-7, bytes 0-15), (keys 0-7, bytes 16-31), (keys 8-15, bytes 0-15), (keys 8-15, bytes 16-31),
    // i.e. the two B registers of key tile nt, then the two of key tile nt + 1.
    const int a_row = (lane & 7) + ((lane >> 3) & 1) * 8;
    const int a_byte = (lane >> 4) * 16;
    const int b_row = (lane & 7) + (lane >> 4) * 8;
    const int b_byte = ((lane >> 3) & 1) * 16;

    // 1. Q tile -> shared memory -> this warp's A fragments, kept in registers for the whole kernel.
    load_tile<T, T, D, kBlockM>(q, q0, n, q_s, Layout::kQKStride);
    __syncthreads();
    uint32_t q_frag[kQKSteps][4];
#pragma unroll
    for (int kc = 0; kc < kQKSteps; ++kc) {
        ldmatrix_x4(q_frag[kc], q_s + (warp * kRowsPerWarp + a_row) * Layout::kQKStride + kc * 32 + a_byte);
    }

    // Running state of this thread's two rows (r = 0: row g, r = 1: row g + 8 of the warp's 16).
    // row_sum is the sum over this thread's columns only; the quad adds its 4 partial sums at the end.
    float row_max[2] = {-INFINITY, -INFINITY};
    float row_sum[2] = {0.0f, 0.0f};
    float acc[kOTiles][4];
#pragma unroll
    for (int ot = 0; ot < kOTiles; ++ot) {
#pragma unroll
        for (int e = 0; e < 4; ++e) acc[ot][e] = 0.0f;
    }

    for (int kv0 = 0; kv0 < n; kv0 += kBlockN) {
        __syncthreads();  // every warp is done reading Q_s (first tile) or the previous K_s and V_s
        load_tile<T, T, D, kBlockN>(k, kv0, n, k_s, Layout::kQKStride);
        load_tile<T, PV, D, kBlockN>(v, kv0, n, v_s, Layout::kVStride);
        __syncthreads();  // the new tiles are visible to every warp

        // 2. S = Q K^T: 16 x 64 for this warp, in 8 accumulator tiles. One ldmatrix.x4 gives the B fragments
        //    of two key tiles.
        float s[kSTiles][4];
#pragma unroll
        for (int nt = 0; nt < kSTiles; ++nt) {
#pragma unroll
            for (int e = 0; e < 4; ++e) s[nt][e] = 0.0f;
        }
#pragma unroll
        for (int kc = 0; kc < kQKSteps; ++kc) {
#pragma unroll
            for (int nt = 0; nt < kSTiles; nt += 2) {
                uint32_t b[4];
                ldmatrix_x4(b, k_s + (nt * 8 + b_row) * Layout::kQKStride + kc * 32 + b_byte);
                mma_16x8x32bytes<T>(s[nt], q_frag[kc], b[0], b[1]);
                mma_16x8x32bytes<T>(s[nt + 1], q_frag[kc], b[2], b[3]);
            }
        }

        // 3. Online softmax on this thread's 2 rows x 16 columns (s[nt][2r] and s[nt][2r + 1]).
#pragma unroll
        for (int r = 0; r < 2; ++r) {
            const int i = q0 + warp * kRowsPerWarp + g + 8 * r;
            float tile_max = -INFINITY;
#pragma unroll
            for (int nt = 0; nt < kSTiles; ++nt) {
#pragma unroll
                for (int e = 0; e < 2; ++e) {
                    const int j = kv0 + nt * 8 + 2 * c + e;
                    const bool visible = j < n && (!causal || j <= i);
                    float& x = s[nt][2 * r + e];
                    x = visible ? x * scale : -INFINITY;
                    tile_max = fmaxf(tile_max, x);
                }
            }
            tile_max = quad_max(tile_max);
            // Finite from the first tile on: tiles are visited from key 0, which every row can see.
            const float m_new = fmaxf(row_max[r], tile_max);
            const float alpha = expf(row_max[r] - m_new);  // 0 on the first tile, where row_max = -inf
            float tile_sum = 0.0f;
#pragma unroll
            for (int nt = 0; nt < kSTiles; ++nt) {
#pragma unroll
                for (int e = 0; e < 2; ++e) {
                    float& x = s[nt][2 * r + e];
                    x = expf(x - m_new);  // now P; masked entries: exp(-inf) = 0
                    tile_sum += x;
                }
            }
            row_sum[r] = alpha * row_sum[r] + tile_sum;
            row_max[r] = m_new;
#pragma unroll
            for (int ot = 0; ot < kOTiles; ++ot) {
                acc[ot][2 * r] *= alpha;
                acc[ot][2 * r + 1] *= alpha;
            }
        }

        // 4. O += P V. For 16 keys at a time, P's two accumulator tiles, rounded to 16 bits, are the A
        //    fragment; one ldmatrix.x4.trans gives the B fragments of two 8-column tiles of V.
#pragma unroll
        for (int kk = 0; kk < kBlockN / 16; ++kk) {
            const uint32_t p_frag[4] = {
                pack2<PV>(s[2 * kk][0], s[2 * kk][1]),          // row g,     keys 16kk + 2c, +1
                pack2<PV>(s[2 * kk][2], s[2 * kk][3]),          // row g + 8, same keys
                pack2<PV>(s[2 * kk + 1][0], s[2 * kk + 1][1]),  // row g,     keys 16kk + 8 + 2c, +1
                pack2<PV>(s[2 * kk + 1][2], s[2 * kk + 1][3]),  // row g + 8, same keys
            };
#pragma unroll
            for (int ot = 0; ot < kOTiles; ot += 2) {
                uint32_t b[4];
                ldmatrix_x4_trans(b, v_s + (kk * 16 + a_row) * Layout::kVStride + ot * 16 + a_byte);
                mma_16x8x32bytes<PV>(acc[ot], p_frag, b[0], b[1]);
                mma_16x8x32bytes<PV>(acc[ot + 1], p_frag, b[2], b[3]);
            }
        }
    }

    // 5. O = acc / l. Each thread writes 2 values per accumulator tile and row (4 bytes).
#pragma unroll
    for (int r = 0; r < 2; ++r) {
        const float l = quad_sum(row_sum[r]);  // all 4 lanes take part, even for padding rows
        const int i = q0 + warp * kRowsPerWarp + g + 8 * r;
        if (i >= n) continue;  // padding rows of the last query tile
        const float inv_l = 1.0f / l;
        OutT* out_row = o + static_cast<int64_t>(i) * D;
#pragma unroll
        for (int ot = 0; ot < kOTiles; ++ot) {
            store2<OutT>(out_row + ot * 8 + 2 * c, acc[ot][2 * r] * inv_l, acc[ot][2 * r + 1] * inv_l);
        }
    }
}

// ------------------------------------------------------------------------------------------------ host side

template <typename T, typename OutT, int D>
void launch(const torch::Tensor& q, const torch::Tensor& k, const torch::Tensor& v, torch::Tensor& o, bool causal) {
    constexpr int smem_bytes = SmemLayout<T, D>::kBytes;
    static_assert(smem_bytes <= 101376, "more than the 99 KiB of shared memory a block can have on sm_89");
    const int n = static_cast<int>(q.size(2));
    const unsigned heads = static_cast<unsigned>(q.size(0) * q.size(1));
    const float scale = 1.0f / std::sqrt(static_cast<float>(D));

    auto* kernel = &myfa_v3_kernel<T, OutT, D>;
    // A kernel must opt in to more than 48 KiB of dynamic shared memory (none of these needs it today,
    // but tile-size experiments will).
    C10_CUDA_CHECK(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, smem_bytes));
    const dim3 grid((n + kBlockM - 1) / kBlockM, heads);
    kernel<<<grid, kThreads, smem_bytes, at::cuda::getCurrentCUDAStream()>>>(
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
    m.def("forward", &forward, "v3_mma attention: forward(q, k, v, causal) -> o", py::arg("q"), py::arg("k"),
          py::arg("v"), py::arg("causal"));
}
