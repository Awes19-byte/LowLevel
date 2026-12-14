"""Cross-replica fingerprints catch a single flipped bit on one data-parallel replica."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from ckpt_lib import run_ranks       # noqa: E402
from experiments import sdc_check    # noqa: E402


def test_one_ulp_flip_is_caught():
    res = run_ranks(sdc_check, 4)
    for r in res:
        assert r["clean"] == []                              # healthy replicas are bit-identical
    assert res[1]["replicate_ranks"] == [1, 3]
    assert res[1]["dirty"] == [1] and res[3]["dirty"] == [1]  # index 1 in group {1, 3} = global rank 3
    assert res[0]["dirty"] == [] and res[2]["dirty"] == []    # the other replica pair is unaffected
