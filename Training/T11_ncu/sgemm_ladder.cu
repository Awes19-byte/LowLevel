// Lesson 11 - an SGEMM optimisation ladder to profile with Nsight Compute.
// FP32, row-major, C = A*B, N x N (N a multiple of 64). Five rungs, then cuBLAS (TF32 off) as the measured ceiling.
// Build:  nvcc -O3 -arch=sm_89 -lineinfo sgemm_ladder.cu -lcublas -o sgemm_ladder
// Run:    ./sgemm_ladder [N]            (default N = 4096)
// Profile one rung (needs GPU performance counters, see README):
//   ncu -k regex:regblock_vec -c 1 --set full --import-source yes -o rung5 ./sgemm_ladder 2048
#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <vector>
#include <cublas_v2.h>
#define CK(x) do{cudaError_t e=(x); if(e!=cudaSuccess){printf("CUDA error %s line %d\n",cudaGetErrorString(e),__LINE__);exit(2);}}while(0)

// 1) naive: threadIdx.x walks ROWS of C, so neighbouring lanes read A rows N floats apart (uncoalesced)
__global__ void naive(int N, const float* A, const float* B, float* C){
  int row = blockIdx.x*blockDim.x + threadIdx.x, col = blockIdx.y*blockDim.y + threadIdx.y;
  if(row<N && col<N){ float s=0; for(int k=0;k<N;k++) s += A[row*N+k]*B[k*N+col]; C[row*N+col]=s; }
}
// 2) coalesced: threadIdx.x walks COLUMNS, so B and C accesses are contiguous across a warp
__global__ void coalesced(int N, const float* A, const float* B, float* C){
  int col = blockIdx.x*blockDim.x + threadIdx.x, row = blockIdx.y*blockDim.y + threadIdx.y;
  if(row<N && col<N){ float s=0; for(int k=0;k<N;k++) s += A[row*N+k]*B[k*N+col]; C[row*N+col]=s; }
}
// 3) shared-memory tiling: a 32x32 block stages 32x32 tiles of A and B and reuses each value 32 times
template<int TS>
__global__ void tiled(int N, const float* __restrict__ A, const float* __restrict__ B, float* __restrict__ C){
  __shared__ float As[TS][TS], Bs[TS][TS];
  int tx=threadIdx.x, ty=threadIdx.y, row=blockIdx.y*TS+ty, col=blockIdx.x*TS+tx;
  float s=0;
  for(int t=0;t<N;t+=TS){
    As[ty][tx]=A[row*N + t+tx]; Bs[ty][tx]=B[(t+ty)*N + col];
    __syncthreads();
#pragma unroll
    for(int k=0;k<TS;k++) s += As[ty][k]*Bs[k][tx];
    __syncthreads();
  }
  C[row*N+col]=s;
}
// 4) 2D register blocking: a block computes 64x64 of C with 256 threads, each thread a 4x4 micro-tile
constexpr int BM=64, BN=64, BK=16, TM=4, TN=4;
__global__ void __launch_bounds__(256) regblock(int N, const float* __restrict__ A, const float* __restrict__ B, float* __restrict__ C){
  __shared__ float As[BK][BM];   // A tile stored k-major so the inner loop reads contiguous m
  __shared__ float Bs[BK][BN];
  int tid=threadIdx.x, tr=tid/16, tc=tid%16;
  int rowBase=blockIdx.y*BM, colBase=blockIdx.x*BN;
  float acc[TM][TN]={0};
  for(int t=0;t<N;t+=BK){
    for(int i=tid;i<BM*BK;i+=256){ int m=i/BK, k=i%BK; As[k][m]=A[(rowBase+m)*N + t+k]; }
    for(int i=tid;i<BK*BN;i+=256){ int k=i/BN, n=i%BN; Bs[k][n]=B[(t+k)*N + colBase+n]; }
    __syncthreads();
#pragma unroll
    for(int k=0;k<BK;k++){
      float a[TM], b[TN];
#pragma unroll
      for(int i=0;i<TM;i++) a[i]=As[k][tr*TM+i];
#pragma unroll
      for(int j=0;j<TN;j++) b[j]=Bs[k][tc*TN+j];
#pragma unroll
      for(int i=0;i<TM;i++)
#pragma unroll
        for(int j=0;j<TN;j++) acc[i][j]+=a[i]*b[j];          // 16 FMAs per 8 shared loads
    }
    __syncthreads();
  }
#pragma unroll
  for(int i=0;i<TM;i++)
#pragma unroll
    for(int j=0;j<TN;j++) C[(rowBase+tr*TM+i)*N + colBase+tc*TN+j]=acc[i][j];
}
// 5) the same tiling, vectorised: one 16-byte global load per thread per tile (LDG.E.128),
//    16-byte shared loads in the inner loop (LDS.128) and 16-byte stores of C (STG.E.128)
__global__ void __launch_bounds__(256) regblock_vec(int N, const float* __restrict__ A, const float* __restrict__ B, float* __restrict__ C){
  __shared__ __align__(16) float As[BK][BM];
  __shared__ __align__(16) float Bs[BK][BN];
  int tid=threadIdx.x, tr=tid/16, tc=tid%16;
  int rowBase=blockIdx.y*BM, colBase=blockIdx.x*BN;
  int am=tid/4, ak=(tid%4)*4;          // A tile 64x16 = 256 float4: row am, columns ak..ak+3
  int bk=tid/16, bn=(tid%16)*4;        // B tile 16x64 = 256 float4: row bk, columns bn..bn+3
  float acc[TM][TN]={0};
  for(int t=0;t<N;t+=BK){
    float4 va = *reinterpret_cast<const float4*>(&A[(rowBase+am)*N + t+ak]);
    As[ak+0][am]=va.x; As[ak+1][am]=va.y; As[ak+2][am]=va.z; As[ak+3][am]=va.w;   // transpose into k-major
    *reinterpret_cast<float4*>(&Bs[bk][bn]) = *reinterpret_cast<const float4*>(&B[(t+bk)*N + colBase+bn]);
    __syncthreads();
#pragma unroll
    for(int k=0;k<BK;k++){
      float4 a = *reinterpret_cast<const float4*>(&As[k][tr*TM]);
      float4 b = *reinterpret_cast<const float4*>(&Bs[k][tc*TN]);
      float av[4]={a.x,a.y,a.z,a.w}, bv[4]={b.x,b.y,b.z,b.w};
#pragma unroll
      for(int i=0;i<TM;i++)
#pragma unroll
        for(int j=0;j<TN;j++) acc[i][j]+=av[i]*bv[j];
    }
    __syncthreads();
  }
#pragma unroll
  for(int i=0;i<TM;i++)
    *reinterpret_cast<float4*>(&C[(rowBase+tr*TM+i)*N + colBase+tc*TN]) = make_float4(acc[i][0],acc[i][1],acc[i][2],acc[i][3]);
}

template<class F> float timeit(F f,int reps){ cudaEvent_t a,b; cudaEventCreate(&a); cudaEventCreate(&b); f(); CK(cudaDeviceSynchronize());
  cudaEventRecord(a); for(int r=0;r<reps;r++) f(); cudaEventRecord(b); cudaEventSynchronize(b); float ms; cudaEventElapsedTime(&ms,a,b); return ms/reps; }

int main(int argc, char** argv){
  const int N = argc>1 ? atoi(argv[1]) : 4096;
  if(N%64){ printf("N must be a multiple of 64\n"); return 2; }
  size_t bytes=(size_t)N*N*4; double flops=2.0*N*N*(double)N;
  std::vector<float> hA(N*(size_t)N), hB(N*(size_t)N), hC(N*(size_t)N), hR(N*(size_t)N);
  for(size_t i=0;i<hA.size();i++){ hA[i]=(float)((i*7)%13)/13.f-0.5f; hB[i]=(float)((i*11)%17)/17.f-0.5f; }
  float *A,*B,*C,*R; CK(cudaMalloc(&A,bytes)); CK(cudaMalloc(&B,bytes)); CK(cudaMalloc(&C,bytes)); CK(cudaMalloc(&R,bytes));
  CK(cudaMemcpy(A,hA.data(),bytes,cudaMemcpyHostToDevice)); CK(cudaMemcpy(B,hB.data(),bytes,cudaMemcpyHostToDevice));
  cublasHandle_t h; cublasCreate(&h); cublasSetMathMode(h, CUBLAS_PEDANTIC_MATH); const float one=1.f, zero=0.f;
  // row-major C = A*B  <=>  column-major C^T = B^T * A^T
  float tc=timeit([&]{cublasSgemm(h,CUBLAS_OP_N,CUBLAS_OP_N,N,N,N,&one,B,N,A,N,&zero,R,N);},10);
  CK(cudaMemcpy(hR.data(),R,bytes,cudaMemcpyDeviceToHost));
  // CSV: RUNG,name,ms,GFLOP/s,pct_of_cublas,maxdiff
  auto report=[&](const char* name,float ms){ CK(cudaMemcpy(hC.data(),C,bytes,cudaMemcpyDeviceToHost)); double md=0;
    for(size_t i=0;i<hC.size();i+=4099) md=fmax(md,fabs(hC[i]-hR[i]));
    printf("RUNG,%s,%.4f,%.0f,%.1f,%.2e\n",name,ms,flops/ms/1e6,100.0*tc/ms,md); };
  printf("CEIL,cublas_sgemm,%.4f,%.0f,100.0,0\n",tc,flops/tc/1e6);
  CK(cudaMemset(C,0,bytes)); report("1_naive",        timeit([&]{naive<<<dim3(N/32,N/32),dim3(32,32)>>>(N,A,B,C);},1));
  CK(cudaMemset(C,0,bytes)); report("2_coalesced",    timeit([&]{coalesced<<<dim3(N/32,N/32),dim3(32,32)>>>(N,A,B,C);},2));
  CK(cudaMemset(C,0,bytes)); report("3_smem_tiled",   timeit([&]{tiled<32><<<dim3(N/32,N/32),dim3(32,32)>>>(N,A,B,C);},3));
  CK(cudaMemset(C,0,bytes)); report("4_reg_blocked",  timeit([&]{regblock<<<dim3(N/BN,N/BM),256>>>(N,A,B,C);},5));
  CK(cudaMemset(C,0,bytes)); report("5_vectorised",   timeit([&]{regblock_vec<<<dim3(N/BN,N/BM),256>>>(N,A,B,C);},5));
  CK(cudaGetLastError());
  return 0;
}
