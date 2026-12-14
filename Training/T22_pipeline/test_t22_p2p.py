"""Tests for the hand-written 1F1B pipeline over gloo point-to-point (F18)."""
import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from p2p_pipeline import launch  # noqa: E402


@pytest.mark.parametrize("p,m", [(2, 4), (3, 6), (4, 3)])
def test_t22_batched_p2p_pipeline_matches_reference(p, m):
    launch(p, m, "batched")            # every rank exits 0 only if its grads match the 1-process model


def test_t22_even_odd_ordering_avoids_deadlock():
    launch(4, 8, "evenodd")


def test_t22_naive_blocking_order_deadlocks():
    launch(2, 4, "naive", timeout_s=3)  # ranks exit 0 only if they got stuck (gloo timeout)
