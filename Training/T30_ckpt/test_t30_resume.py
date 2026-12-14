"""Bitwise resume across a real process restart, with negative controls.

Run A trains 6 steps straight. Run B trains 3 steps, saves with DCP and its processes exit. A new set of
processes (different init seed, scrambled RNG) loads the checkpoint and trains 3 more steps. With the full
state, every loss and every parameter must equal run A bit for bit. Forgetting any single piece of state
(LR scheduler, data cursor, RNG, router bias) must break that equality: the test proves the test works.
"""
import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from ckpt_lib import ALL_PARTS            # noqa: E402
from experiments import run_resume        # noqa: E402


@pytest.fixture(scope="module")
def result():
    return run_resume(("full",) + ALL_PARTS)


def test_full_state_resumes_bitwise(result):
    res, raw = result
    assert res["full"]
    assert raw["full"]["step"] == 6


@pytest.mark.parametrize("forgotten", ALL_PARTS)
def test_forgetting_any_piece_breaks_it(result, forgotten):
    res, _ = result
    assert not res[forgotten], f"resume should NOT be bitwise when '{forgotten}' is not restored"
