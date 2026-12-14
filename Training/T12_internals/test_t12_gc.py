"""GC: freeze removes setup objects from collections; the any-rank pause probability."""
import pytest

from gc_demo import p_any_rank, pause_ms


def test_freeze_hides_setup_objects_from_collection():
    a = pause_ms(200_000, freeze=False)
    b = pause_ms(200_000, freeze=True)
    assert a["tracked"] >= 400_000 and a["frozen"] == 0
    assert b["frozen"] >= 400_000 and b["tracked"] < a["tracked"] // 10


def test_any_rank_probability():
    assert p_any_rank(0.001, 768) == pytest.approx(0.536, abs=1e-3)
    assert p_any_rank(0.01, 768) == pytest.approx(0.9996, abs=1e-4)
