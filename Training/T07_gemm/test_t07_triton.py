"""GPU tests: the Triton tiled GEMM is correct for odd shapes, strided inputs and every autotune config."""
import pytest
import torch

triton = pytest.importorskip("triton")
from triton_matmul import CONFIGS, best_config, matmul, smem_bytes  # noqa: E402

cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA GPU")


def _ref(a, b):
    return (a.float() @ b.float())


@cuda
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("M,N,K", [(67, 45, 93), (128, 256, 64), (300, 129, 517), (1, 64, 2048)])
def test_fixed_config_matches_reference(M, N, K, dtype):
    torch.manual_seed(0)
    a = torch.randn(M, K, device="cuda", dtype=dtype)
    b = torch.randn(K, N, device="cuda", dtype=dtype)
    out = matmul(a, b, config=CONFIGS[-1])                       # 64x64x64 tile, masks on every edge
    torch.testing.assert_close(out.float(), _ref(a, b), rtol=2e-2, atol=2e-1)


@cuda
@pytest.mark.parametrize("cfg", CONFIGS, ids=lambda c: "x".join(str(c.kwargs[k]) for k in ("BLOCK_M", "BLOCK_N", "BLOCK_K")))
def test_every_config_is_correct_and_fits_smem(cfg):
    assert smem_bytes(cfg) <= 99 * 1024                          # sm_89 per-block limit
    torch.manual_seed(1)
    a = torch.randn(192, 320, device="cuda", dtype=torch.bfloat16)
    b = torch.randn(320, 200, device="cuda", dtype=torch.bfloat16)
    torch.testing.assert_close(matmul(a, b, config=cfg).float(), _ref(a, b), rtol=2e-2, atol=2e-1)


@cuda
def test_transposed_operand_and_autotune():
    torch.manual_seed(2)
    a = torch.randn(256, 512, device="cuda", dtype=torch.bfloat16)
    w = torch.randn(384, 512, device="cuda", dtype=torch.bfloat16)   # nn.Linear weight layout [out, in]
    out = matmul(a, w.t())                                            # strided B, autotuned launch
    torch.testing.assert_close(out.float(), _ref(a, w.t()), rtol=2e-2, atol=2e-1)
    assert best_config() in CONFIGS
