// transpose.cu -- R13 / B5: shared-memory transpose, the 32-way bank-conflict trap, the [32][33] padding fix
// and an XOR swizzle. Every variant is checked element by element against the input.
//   nvcc -O3 -arch=sm_89 transpose.cu -o transpose && ./transpose
#include "t05_common.cuh"

constexpr int TILE = 32, ROWS = 8;   // block = 32 x 8 threads; each thread moves TILE/ROWS = 4 elements

// Reference: same tile-shaped indexing, but a plain copy (both sides coalesced). This is the speed of light.
__global__ void copy_tile(float* __restrict__ out, const float* __restrict__ in, int n) {
  int x = blockIdx.x * TILE + threadIdx.x, y = blockIdx.y * TILE + threadIdx.y;
  for (int j = 0; j < TILE; j += ROWS) out[(y + j) * n + x] = in[(y + j) * n + x];
}

// Naive: reads are coalesced (x walks along a row), writes jump n floats between neighbouring lanes.
__global__ void transpose_naive(float* __restrict__ out, const float* __restrict__ in, int n) {
  int x = blockIdx.x * TILE + threadIdx.x, y = blockIdx.y * TILE + threadIdx.y;
  for (int j = 0; j < TILE; j += ROWS) out[x * n + (y + j)] = in[(y + j) * n + x];
}

// Stage a 32x32 tile in shared memory so that BOTH global accesses are row-wise (coalesced).
// The shared-memory column read tile[threadIdx.x][...] has a stride of 32 + PAD words:
//   PAD = 0 -> every lane hits the same bank (32-way conflict); PAD = 1 -> stride 33, gcd(33, 32) = 1, conflict-free.
template <int PAD>
__global__ void transpose_smem(float* __restrict__ out, const float* __restrict__ in, int n) {
  __shared__ float tile[TILE][TILE + PAD];
  int x = blockIdx.x * TILE + threadIdx.x, y = blockIdx.y * TILE + threadIdx.y;
  for (int j = 0; j < TILE; j += ROWS) tile[threadIdx.y + j][threadIdx.x] = in[(y + j) * n + x];
  __syncthreads();                                              // whole tile loaded before anyone reads it
  x = blockIdx.y * TILE + threadIdx.x; y = blockIdx.x * TILE + threadIdx.y;   // swap block coordinates
  for (int j = 0; j < TILE; j += ROWS) out[(y + j) * n + x] = tile[threadIdx.x][threadIdx.y + j];
}

// Swizzle instead of padding: element (r, c) is stored at column c ^ r. A row write and a column read both
// touch 32 different banks, and the tile keeps its dense 32 x 32 shape (no wasted column).
__global__ void transpose_swizzle(float* __restrict__ out, const float* __restrict__ in, int n) {
  __shared__ float tile[TILE][TILE];
  int x = blockIdx.x * TILE + threadIdx.x, y = blockIdx.y * TILE + threadIdx.y;
  for (int j = 0; j < TILE; j += ROWS) { int r = threadIdx.y + j; tile[r][threadIdx.x ^ r] = in[(y + j) * n + x]; }
  __syncthreads();
  x = blockIdx.y * TILE + threadIdx.x; y = blockIdx.x * TILE + threadIdx.y;
  for (int j = 0; j < TILE; j += ROWS) { int r = threadIdx.x, c = threadIdx.y + j; out[(y + j) * n + x] = tile[r][c ^ r]; }
}

int main() {
  const int n = 4096;                                            // 64 MiB per matrix: larger than the 48 MB L2
  const size_t N = size_t(n) * n, bytes = N * sizeof(float);
  std::vector<float> h(N), o(N);
  unsigned s = 1234u;
  for (auto& v : h) v = float(xorshift(s) % 100000);
  float *din, *dout;
  CUDA_CHECK(cudaMalloc(&din, bytes)); CUDA_CHECK(cudaMalloc(&dout, bytes));
  CUDA_CHECK(cudaMemcpy(din, h.data(), bytes, cudaMemcpyHostToDevice));
  dim3 grid(n / TILE, n / TILE), block(TILE, ROWS);

  struct V { const char* key; const char* label; void (*k)(float*, const float*, int); bool transposes; };
  const V vs[] = {
    {"copy",     "tile-shaped copy (speed of light)", copy_tile, false},
    {"naive",    "naive transpose (strided writes)",  transpose_naive, true},
    {"smem32",   "smem tile[32][32] (32-way conflicts)", transpose_smem<0>, true},
    {"smem33",   "smem tile[32][33] (padded)",        transpose_smem<1>, true},
    {"swizzle",  "smem XOR swizzle (c ^ r)",          transpose_swizzle, true},
  };
  for (const V& v : vs) {
    CUDA_CHECK(cudaMemset(dout, 0, bytes));
    float ms = time_ms([&] { v.k<<<grid, block>>>(dout, din, n); });
    CUDA_CHECK(cudaMemcpy(o.data(), dout, bytes, cudaMemcpyDeviceToHost));
    bool ok = true;
    for (int c = 0; c < n && ok; ++c)
      for (int r = 0; r < n; ++r) {
        float want = v.transposes ? h[size_t(r) * n + c] : h[size_t(c) * n + r];
        if (o[size_t(c) * n + r] != want) { ok = false; break; }
      }
    check(v.label, ok);
    result(v.key, 2.0 * bytes / ms / 1e6, "GB/s", v.label);
  }
  CUDA_CHECK(cudaFree(din)); CUDA_CHECK(cudaFree(dout));
  return finish();
}
