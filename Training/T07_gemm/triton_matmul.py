"""Tiled GEMM in Triton: C[M,N] = A[M,K] @ B[K,N], bf16/fp16 in, fp32 accumulate, input dtype out.

What the kernel shows (Lesson 07):
  * one Triton "program" = one CTA computing one BLOCK_M x BLOCK_N output tile;
  * the K loop streams BLOCK_K-wide slabs of A and B; `num_stages` tells Triton how many
    slabs to keep in flight in shared memory (software pipelining with cp.async on sm_80+);
  * tl.dot lowers to tensor-core MMA instructions (mma.sync on Ampere/Ada, wgmma on Hopper,
    tcgen05 on Blackwell), so tile sizes are multiples of the instruction shape (16);
  * GROUP_M re-orders the tiles so neighbouring programs share A row-panels in L2;
  * masks make arbitrary M, N, K correct (edge tiles are partially wasted work).
"""
import torch
import triton
import triton.language as tl

# Shared-memory cost per stage = (BLOCK_M + BLOCK_N) * BLOCK_K * 2 bytes (bf16).
# All configs fit the 99 KiB per-block limit of the RTX 4080 Laptop GPU (sm_89).
CONFIGS = [
    triton.Config({"BLOCK_M": 128, "BLOCK_N": 128, "BLOCK_K": 32, "GROUP_M": 8}, num_stages=4, num_warps=4),
    triton.Config({"BLOCK_M": 128, "BLOCK_N": 256, "BLOCK_K": 32, "GROUP_M": 8}, num_stages=3, num_warps=8),
    triton.Config({"BLOCK_M": 64, "BLOCK_N": 128, "BLOCK_K": 32, "GROUP_M": 8}, num_stages=4, num_warps=4),
    triton.Config({"BLOCK_M": 128, "BLOCK_N": 64, "BLOCK_K": 64, "GROUP_M": 8}, num_stages=3, num_warps=4),
    triton.Config({"BLOCK_M": 64, "BLOCK_N": 64, "BLOCK_K": 64, "GROUP_M": 8}, num_stages=3, num_warps=4),
]


@triton.jit
def matmul_kernel(a_ptr, b_ptr, c_ptr, M, N, K,
                  stride_am, stride_ak, stride_bk, stride_bn, stride_cm, stride_cn,
                  BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr,
                  GROUP_M: tl.constexpr):
    pid = tl.program_id(0)
    num_pid_m = tl.cdiv(M, BLOCK_M)
    num_pid_n = tl.cdiv(N, BLOCK_N)
    # L2-friendly order: walk GROUP_M tile-rows down a column of tiles, then move right.
    num_pid_in_group = GROUP_M * num_pid_n
    group_id = pid // num_pid_in_group
    first_pid_m = group_id * GROUP_M
    group_size_m = min(num_pid_m - first_pid_m, GROUP_M)
    pid_m = first_pid_m + ((pid % num_pid_in_group) % group_size_m)
    pid_n = (pid % num_pid_in_group) // group_size_m

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_k = tl.arange(0, BLOCK_K)
    a_ptrs = a_ptr + offs_m[:, None] * stride_am + offs_k[None, :] * stride_ak
    b_ptrs = b_ptr + offs_k[:, None] * stride_bk + offs_n[None, :] * stride_bn

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)        # the accumulator tile (registers here)
    for k in range(0, tl.cdiv(K, BLOCK_K)):                     # the K loop
        k_left = K - k * BLOCK_K
        a = tl.load(a_ptrs, mask=(offs_m[:, None] < M) & (offs_k[None, :] < k_left), other=0.0)
        b = tl.load(b_ptrs, mask=(offs_k[:, None] < k_left) & (offs_n[None, :] < N), other=0.0)
        acc = tl.dot(a, b, acc)                                  # tensor-core MMA, fp32 accumulate
        a_ptrs += BLOCK_K * stride_ak
        b_ptrs += BLOCK_K * stride_bk

    c = acc.to(c_ptr.dtype.element_ty)                          # epilogue: convert (fuse bias/act here)
    c_ptrs = c_ptr + offs_m[:, None] * stride_cm + offs_n[None, :] * stride_cn
    tl.store(c_ptrs, c, mask=(offs_m[:, None] < M) & (offs_n[None, :] < N))


# Same kernel, wrapped in the autotuner: the first call for each (M, N, K) times every config.
matmul_autotuned = triton.autotune(configs=CONFIGS, key=["M", "N", "K"])(matmul_kernel)


def matmul(a: torch.Tensor, b: torch.Tensor, config: "triton.Config | None" = None) -> torch.Tensor:
    """a: [M, K], b: [K, N] (any strides), same dtype. config=None -> autotuned launch."""
    assert a.ndim == 2 and b.ndim == 2 and a.shape[1] == b.shape[0], (a.shape, b.shape)
    assert a.dtype == b.dtype and a.is_cuda and b.is_cuda
    M, K = a.shape
    N = b.shape[1]
    c = torch.empty((M, N), device=a.device, dtype=a.dtype)
    args = (a, b, c, M, N, K, a.stride(0), a.stride(1), b.stride(0), b.stride(1), c.stride(0), c.stride(1))
    if config is None:
        grid = lambda meta: (triton.cdiv(M, meta["BLOCK_M"]) * triton.cdiv(N, meta["BLOCK_N"]),)
        matmul_autotuned[grid](*args)
    else:
        kw = config.kwargs
        grid = (triton.cdiv(M, kw["BLOCK_M"]) * triton.cdiv(N, kw["BLOCK_N"]),)
        matmul_kernel[grid](*args, **kw, num_warps=config.num_warps, num_stages=config.num_stages)
    return c


def best_config() -> "triton.Config | None":
    """Config the autotuner picked for the most recent autotuned launch."""
    return getattr(matmul_autotuned, "best_config", None)


def smem_bytes(cfg: "triton.Config", elem_bytes: int = 2) -> int:
    """Operand ring size: stages x (BLOCK_M + BLOCK_N) x BLOCK_K x bytes (ignores epilogue scratch)."""
    kw = cfg.kwargs
    return cfg.num_stages * (kw["BLOCK_M"] + kw["BLOCK_N"]) * kw["BLOCK_K"] * elem_bytes
