// v1_naive: attention in three kernels, with the full N x N score matrix in HBM.
//
//   S = scale * Q K^T   myfa_v1_scores_kernel    [B, H, N, N] fp32
//   P = softmax(S)      myfa_v1_softmax_kernel   in place, one block per row
//   O = P V             myfa_v1_pv_kernel        [B, H, N, d]
//
// Input types: fp16, bf16, fp8 e4m3 and fp8 e5m2 (q, k and v all the same type). Every value is
// converted to fp32 when it is loaded, so all the math is fp32 whatever the input type.
// o has the input's type, except for fp8 inputs: fp8 has too few bits to hold the result
// (3 mantissa bits for e4m3), so o is fp16. FlashAttention-3's FP8 mode also returns 16-bit outputs.
// The fp8 values are used as they are, with no per-tensor scale factors.
//
// Deliberately simple: one thread per output element, no shared-memory tiling, no tensor cores.
// It is the correctness baseline for later versions and the "before" picture in the profiles:
// S costs B*H*N*N*4 bytes (1 GiB at B=1, H=16, N=4096), written once and read three times.
// One call launches 3 kernels, so use `ncu -c 3` to profile all of them.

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

// Loads and stores for each supported type. Explicit intrinsics, because PyTorch compiles with
// __CUDA_NO_HALF_CONVERSIONS__ and __CUDA_NO_BFLOAT16_CONVERSIONS__ (guide section 4.3).
__device__ __forceinline__ float to_float(__half x) { return __half2float(x); }
__device__ __forceinline__ float to_float(__nv_bfloat16 x) { return __bfloat162float(x); }
// fp8 -> fp16 is exact (every fp8 value is an fp16 value); on sm_89 it is one hardware instruction.
__device__ __forceinline__ float to_float(__nv_fp8_e4m3 x) {
    return __half2float(__half(__nv_cvt_fp8_to_halfraw(x.__x, __NV_E4M3)));
}
__device__ __forceinline__ float to_float(__nv_fp8_e5m2 x) {
    return __half2float(__half(__nv_cvt_fp8_to_halfraw(x.__x, __NV_E5M2)));
}

template <typename T>
__device__ __forceinline__ T from_float(float x);
template <>
__device__ __forceinline__ __half from_float<__half>(float x) { return __float2half(x); }
template <>
__device__ __forceinline__ __nv_bfloat16 from_float<__nv_bfloat16>(float x) { return __float2bfloat16(x); }

constexpr int kScoresTile = 16;      // scores kernel: 16 x 16 threads per block
constexpr int kSoftmaxThreads = 256;  // softmax kernel: one block of 256 threads per row
constexpr int kPvCols = 32;           // pv kernel: 32 output columns (one warp) x 8 rows per block
constexpr int kPvRows = 8;
constexpr int kMaxGridYZ = 65535;     // hardware limit for gridDim.y and gridDim.z

// S[bh, i, j] = scale * dot(Q[bh, i, :], K[bh, j, :]), or -inf where the causal mask hides j > i.
// Grid (key blocks, query blocks, B*H); x -> key j, y -> query i.
// Uncoalesced on purpose: the 16 threads of a row read 16 different K rows, d*sizeof(T) bytes apart.
template <typename T>
__global__ void myfa_v1_scores_kernel(const T* __restrict__ q, const T* __restrict__ k,
                                      float* __restrict__ s, int n, int d, float scale, bool causal) {
    const int j = blockIdx.x * blockDim.x + threadIdx.x;
    const int i = blockIdx.y * blockDim.y + threadIdx.y;
    const int64_t bh = blockIdx.z;
    if (i >= n || j >= n) return;

    float score = -INFINITY;
    if (!causal || j <= i) {
        const T* q_row = q + (bh * n + i) * d;
        const T* k_row = k + (bh * n + j) * d;
        float acc = 0.0f;
        for (int c = 0; c < d; ++c) {
            acc += to_float(q_row[c]) * to_float(k_row[c]);
        }
        score = acc * scale;
    }
    // 64-bit index: B*H*N*N passes 2^31 at, for example, B*H = 32 and N = 8192.
    s[(bh * n + i) * n + j] = score;
}

struct MaxOp {
    __device__ float operator()(float a, float b) const { return fmaxf(a, b); }
};

struct SumOp {
    __device__ float operator()(float a, float b) const { return a + b; }
};

// Reduce one value per thread to one value for the whole block, returned to every thread.
// Warp shuffles first, then one partial per warp through shared memory. blockDim.x % 32 == 0.
template <typename Op>
__device__ float block_reduce(float value, Op op, float identity, float* smem /* 32 floats */) {
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    for (int offset = 16; offset > 0; offset >>= 1) {
        value = op(value, __shfl_xor_sync(0xffffffffu, value, offset));
    }
    if (lane == 0) smem[warp] = value;
    __syncthreads();
    if (warp == 0) {
        value = lane < static_cast<int>(blockDim.x >> 5) ? smem[lane] : identity;
        for (int offset = 16; offset > 0; offset >>= 1) {
            value = op(value, __shfl_xor_sync(0xffffffffu, value, offset));
        }
        if (lane == 0) smem[0] = value;
    }
    __syncthreads();
    const float result = smem[0];
    __syncthreads();  // smem is reused by the next reduction
    return result;
}

// P[bh, i, :] = exp(S - max) / sum(exp(S - max)), in place. Masked -inf entries become exactly 0.
// Every row has a finite maximum: the diagonal is never masked. Grid (N, B*H).
__global__ void myfa_v1_softmax_kernel(float* __restrict__ s, int n) {
    __shared__ float smem[32];
    float* row = s + (static_cast<int64_t>(blockIdx.y) * n + blockIdx.x) * n;

    float row_max = -INFINITY;
    for (int j = threadIdx.x; j < n; j += blockDim.x) row_max = fmaxf(row_max, row[j]);
    row_max = block_reduce(row_max, MaxOp{}, -INFINITY, smem);

    float row_sum = 0.0f;
    for (int j = threadIdx.x; j < n; j += blockDim.x) row_sum += expf(row[j] - row_max);
    row_sum = block_reduce(row_sum, SumOp{}, 0.0f, smem);

    const float inv_sum = 1.0f / row_sum;
    for (int j = threadIdx.x; j < n; j += blockDim.x) row[j] = expf(row[j] - row_max) * inv_sum;
}

// O[bh, i, c] = sum_j P[bh, i, j] * V[bh, j, c], accumulated in fp32.
// Grid (column blocks, query blocks, B*H); x -> output column c, y -> query i.
// A warp shares one i: it reads one P value (broadcast) and 32 consecutive V columns (coalesced).
template <typename T, typename OutT>
__global__ void myfa_v1_pv_kernel(const float* __restrict__ p, const T* __restrict__ v,
                                  OutT* __restrict__ o, int n, int d, bool causal) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    const int i = blockIdx.y * blockDim.y + threadIdx.y;
    const int64_t bh = blockIdx.z;
    if (i >= n || c >= d) return;

    const float* p_row = p + (bh * n + i) * n;
    const T* v_head = v + bh * n * d;
    const int j_end = causal ? i + 1 : n;  // P is exactly 0 past the diagonal
    float acc = 0.0f;
    for (int j = 0; j < j_end; ++j) {
        acc += p_row[j] * to_float(v_head[static_cast<int64_t>(j) * d + c]);
    }
    o[(bh * n + i) * d + c] = from_float<OutT>(acc);
}

// The three launches for one input type T, writing o as OutT.
template <typename T, typename OutT>
void launch(const torch::Tensor& q, const torch::Tensor& k, const torch::Tensor& v, torch::Tensor& s,
            torch::Tensor& o, bool causal) {
    const int n = static_cast<int>(q.size(2));
    const int d = static_cast<int>(q.size(3));
    const unsigned bh = static_cast<unsigned>(q.size(0) * q.size(1));
    const float scale = 1.0f / std::sqrt(static_cast<float>(d));
    const cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    // data_ptr() without a type: the dtype was checked in forward().
    const auto* q_ptr = static_cast<const T*>(q.data_ptr());
    const auto* k_ptr = static_cast<const T*>(k.data_ptr());
    const auto* v_ptr = static_cast<const T*>(v.data_ptr());
    auto* o_ptr = static_cast<OutT*>(o.data_ptr());
    float* s_ptr = s.data_ptr<float>();

    const dim3 scores_grid((n + kScoresTile - 1) / kScoresTile, (n + kScoresTile - 1) / kScoresTile, bh);
    myfa_v1_scores_kernel<T><<<scores_grid, dim3(kScoresTile, kScoresTile), 0, stream>>>(
        q_ptr, k_ptr, s_ptr, n, d, scale, causal);
    C10_CUDA_KERNEL_LAUNCH_CHECK();

    myfa_v1_softmax_kernel<<<dim3(n, bh), kSoftmaxThreads, 0, stream>>>(s_ptr, n);
    C10_CUDA_KERNEL_LAUNCH_CHECK();

    const dim3 pv_grid((d + kPvCols - 1) / kPvCols, (n + kPvRows - 1) / kPvRows, bh);
    myfa_v1_pv_kernel<T, OutT><<<pv_grid, dim3(kPvCols, kPvRows), 0, stream>>>(s_ptr, v_ptr, o_ptr, n, d, causal);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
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
    const at::cuda::OptionalCUDAGuard device_guard(q.device());

    const int64_t B = q.size(0), H = q.size(1), N = q.size(2);
    TORCH_CHECK(B * H <= kMaxGridYZ, "B * H must be <= ", kMaxGridYZ, " (grid limit), got ", B * H);
    TORCH_CHECK((N + kScoresTile - 1) / kScoresTile <= kMaxGridYZ && (N + kPvRows - 1) / kPvRows <= kMaxGridYZ,
                "sequence length too long for this version's grid, got N = ", N);

    // fp8 has too few bits for the output: fp16 instead (see the top of the file).
    auto o = torch::empty_like(q, q.options().dtype(is_fp8 ? torch::kHalf : dtype));
    if (o.numel() == 0) return o;
    // The N x N matrix this version materializes, and every later version avoids.
    auto s = torch::empty({B, H, N, N}, q.options().dtype(torch::kFloat));

    switch (dtype) {
        case torch::kHalf:
            launch<__half, __half>(q, k, v, s, o, causal);
            break;
        case torch::kBFloat16:
            launch<__nv_bfloat16, __nv_bfloat16>(q, k, v, s, o, causal);
            break;
        case torch::kFloat8_e4m3fn:  // PyTorch's e4m3fn is NVIDIA's e4m3: max 448, no infinities
            launch<__nv_fp8_e4m3, __half>(q, k, v, s, o, causal);
            break;
        case torch::kFloat8_e5m2:
            launch<__nv_fp8_e5m2, __half>(q, k, v, s, o, causal);
            break;
        default:
            TORCH_CHECK(false, "unreachable: dtype checked above");
    }
    return o;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("forward", &forward, "v1_naive attention: forward(q, k, v, causal) -> o", py::arg("q"), py::arg("k"),
          py::arg("v"), py::arg("causal"));
}
