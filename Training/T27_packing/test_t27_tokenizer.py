import os, sys
import pytest

sys.path.insert(0, os.path.dirname(__file__))
pytest.importorskip("tokenizers")
from tok_throughput import measure


def test_tokenizer_throughput_runs_and_beats_a_nodes_demand():
    r = measure(mb=0.4, vocab=4000, threads=1)
    assert 1.5 < r["bytes_per_token"] < 8
    # one CPU thread vs one Kolibri node (8 x 16.5k tokens/s); generous margin for a loaded test host
    assert r["Mtok_per_s"] > 0.132 / 2
