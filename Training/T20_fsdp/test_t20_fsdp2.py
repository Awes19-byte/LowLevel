"""Tests for the FSDP2 (fully_shard) CPU example: placements, mixed-precision dtypes, and three
gradient-accumulation recipes on an HSDP mesh, all equal to a single-process reference.

Run from the project root:
    /home/o-mahfoudhi/anaconda3/envs/Experiment/bin/python -m pytest Training/T20_fsdp -q
"""
import os
import sys

import pytest
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from fsdp2_cpu_example import launch           # noqa: E402
from minimal_fsdp import train_reference       # noqa: E402


@pytest.fixture(scope="module")
def res():
    return launch(world=4)


def test_placements_fsdp_and_hsdp(res):
    d = res["dtypes_fsdp"]
    assert d["placements"] == "(Shard(dim=0),)"
    assert d["full"] == (20, 12) and d["local"] == (5, 12)          # dim-0 shard: 5 whole rows per rank
    assert res["hsdp_placements"] == "(Replicate(), Shard(dim=0))"


def test_mixed_precision_policy_dtypes(res):
    d = res["dtypes_fsdp"]
    assert d["unsharded"] == torch.bfloat16 and d["out"] == torch.bfloat16   # bf16 all-gather + compute
    assert d["inp"] == torch.bfloat16                                         # cast_forward_inputs=True
    assert d["sharded"] == torch.float32 and d["grad"] == torch.float32       # fp32 master shard + grad


@pytest.mark.parametrize("key", ["fsdp", "hsdp_sync", "hsdp_kolibri", "hsdp_nosync"])
def test_every_recipe_matches_reference(res, key):
    _, ref = train_reference(steps=3)
    for got, want in zip(res[key], ref):
        torch.testing.assert_close(got, want, rtol=1e-5, atol=2e-6)
