"""The numbers Lesson 09 prints come from these formulas (the widget mirrors them in JS)."""
import pytest

import kolibri_ledger as k


def test_t09_shapes_and_canonical_numbers():
    assert k.R == 294912                                        # routed rows per GPU per layer (R19/T23)
    assert k.LOGITS * 2 / 1e9 == pytest.approx(12.58, abs=0.01)  # 12.6 GB bf16 logits per micro-step (C10)
    assert k.LOGITS * 4 / 1e9 == pytest.approx(25.17, abs=0.01)
    assert k.HEAD_FWD_FLOPS == pytest.approx(3.22e13, rel=1e-3)
    assert k.ADAMW_BYTES_PER_PARAM == 28


def test_t09_ledger_totals():
    swa_e, swa_f = k.ledger(set(), False), k.ledger(k.ALL, False)
    glb_e, glb_f = k.ledger(set(), True), k.ledger(k.ALL, True)
    assert swa_e["bytes"] / 1e9 == pytest.approx(64.1, abs=0.1)
    assert swa_f["bytes"] / 1e9 == pytest.approx(20.9, abs=0.1)
    assert glb_e["bytes"] / 1e9 == pytest.approx(57.5, abs=0.1)
    assert (swa_e["kernels"], swa_f["kernels"]) == (84, 16)
    assert swa_e["t_compute"] * 1e3 == pytest.approx(12.36, abs=0.01)
    assert swa_f["t_compute"] * 1e3 == pytest.approx(6.43, abs=0.01)
    assert swa_f["t_comm"] * 1e3 == pytest.approx(2.17, abs=0.01)   # 2 x 0.975 GB at 900 GB/s
    assert glb_f["t_compute"] * 1e3 == pytest.approx(12.88, abs=0.01)


def test_t09_expert_gemms_match_lesson07():
    rows = {n: t for n, _, _, t, _ in k.ledger(k.ALL)["rows"]}
    assert (rows["expert gate/up (grouped GEMM)"] + rows["expert down (grouped GEMM)"]) * 1e3 == pytest.approx(1.61, abs=0.01)


def test_t09_qk_norm_is_the_biggest_eager_glue_in_swa_layers():
    rows = {n: (b, t, bd) for n, _, b, t, bd in k.ledger(set())["rows"]}
    glue = {n: v for n, v in rows.items() if v[2] == "memory"}
    assert max(glue, key=lambda n: glue[n][0]) == "QK-norm + RoPE"
    assert rows["QK-norm + RoPE"][1] > rows["QKV projection (GEMM)"][1]       # 2.5 ms of glue > 1.25 ms of GEMM


def test_t09_shared_expert_overlap_hides_about_0p3_ms():
    a, b = k.ledger(k.ALL, overlap_shared=False), k.ledger(k.ALL, overlap_shared=True)
    assert (a["total"] - b["total"]) * 1e3 == pytest.approx(0.29, abs=0.01)
