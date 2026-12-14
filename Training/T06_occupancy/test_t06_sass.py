"""Lesson 06: what the SASS says - vector loads, fast math, packed bf16, conversions, spills, tensor-core instructions.
CUDA snippets need nvcc (sm_89); the Triton part cross-compiles for sm_89/sm_90/sm_100 without those GPUs."""
import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(__file__))
import sass_probe as S                                   # noqa: E402

needs_nvcc = pytest.mark.skipif(not S.nvcc_available(), reason="needs nvcc")


@pytest.fixture(scope="module")
def snip():
    funcs, ptxas = S.cuda_snippets("sm_89")
    return {k: [o for o in v if o not in ("NOP", "BRA")] for k, v in funcs.items()}, S.ptxas_usage(ptxas)


def has(ops, prefix):
    return any(o.startswith(prefix) for o in ops)


@needs_nvcc
def test_vector_width_is_visible(snip):
    f, _ = snip
    assert "LDG.E.128" in f["k_load128"] and "STG.E.128" in f["k_load128"]
    assert "LDG.E" in f["k_load32"] and not has(f["k_load32"], "LDG.E.128")


@needs_nvcc
def test_exp2_and_fast_division(snip):
    f, _ = snip
    assert "MUFU.EX2" in f["k_exp2f_folded"] and not has(f["k_exp2f_folded"], "FFMA.RM")   # no range reduction
    assert has(f["k_expf"], "FFMA.RM") and "MUFU.EX2" in f["k_expf"]                       # IEEE expf adds it
    assert len(f["k_exp2f_folded"]) < len(f["k_expf"])
    assert "MUFU.RCP" in f["k_fdividef"] and not has(f["k_fdividef"], "CALL")
    assert has(f["k_div"], "CALL") and len(f["k_div"]) > 4 * len(f["k_fdividef"])          # IEEE '/' has a slow path


@needs_nvcc
def test_packed_bf16_conversions_and_shuffles(snip):
    f, _ = snip
    assert f["k_bf16x2"].count("HFMA2.BF16_V2") == 1 and f["k_bf16_scalar"].count("HFMA2.BF16_V2") == 2
    assert "DMUL" in f["k_double_literal"] and "F2F.F64.F32" in f["k_double_literal"]      # 1.1 is a double
    assert not has(f["k_float_literal"], "DMUL") and not has(f["k_float_literal"], "F2F")
    assert f["k_warp_sum"].count("SHFL.BFLY") == 5                                         # log2(32) steps


@needs_nvcc
def test_local_memory_without_spills(snip):
    f, usage = snip
    regs, st, ld, stack = usage["k_dynamic_index"]
    assert st == 0 and ld == 0 and stack >= 512                       # ptxas says "0 bytes spill" ...
    assert has(f["k_dynamic_index"], "STL") and has(f["k_dynamic_index"], "LDL")   # ... but SASS uses local memory


@needs_nvcc
def test_register_caps_cause_spills():
    _, ptxas = S.cuda_snippets("sm_89", "kernels.cu", extra=("-lineinfo",))
    u = {k: v for k, v in S.ptxas_usage(ptxas).items() if "heavy" in k}
    free = next(v for k, v in u.items() if "heavy_free" in k)
    lb = next(v for k, v in u.items() if "heavy_lb" in k)
    cap = next(v for k, v in u.items() if "heavy_cap32" in k)
    assert free[1] == 0 and free[0] > 64
    assert lb[0] <= 40 and lb[1] > 0                                   # __launch_bounds__(256, 6) on Ada
    assert cap[0] == 32 and cap[1] > lb[1]                             # __maxnreg__(32)


def test_tensor_core_instructions_per_architecture():
    expect = {(89, "bf16"): "HMMA.16816.F32.BF16", (90, "bf16"): "HGMMA.64", (100, "bf16"): "UTCHMMA",
              (89, "fp8e4nv"): "QMMA.16832.F32.E4M3.E4M3", (90, "fp8e4nv"): "QGMMA.64", (100, "fp8e4nv"): "UTCQMMA"}
    for (cap, dt), op in expect.items():
        r = S.triton_mma(cap, dt)
        assert op in r["mma"], (cap, dt, r["mma"])
        assert 0 < r["regs"] <= 255


def test_triton_vectorizes_only_with_alignment():
    unknown = S.triton_mma(89, "bf16", aligned=False)["global_mem"]
    aligned = S.triton_mma(89, "bf16", aligned=True)["global_mem"]
    assert "LDG.E.U16" in unknown and not any(".128" in k for k in unknown)
    assert any(k.startswith("LDGSTS") and k.endswith(".128") for k in aligned)            # cp.async, 16 bytes
