"""DCP resharding: a checkpoint saved by 2 FSDP2 ranks loads bitwise into 4 ranks (FSDP-4 and HSDP 2x2),
and exports to a single torch.save file."""
import os
import sys

import pytest
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from ckpt_lib import run_ranks            # noqa: E402
from experiments import load_four, save_two   # noqa: E402


@pytest.fixture(scope="module")
def runs(tmp_path_factory):
    ckpt = str(tmp_path_factory.mktemp("ckpt") / "step3")
    two = run_ranks(save_two, 2, ckpt)
    four = run_ranks(load_four, 4, ckpt)
    return ckpt, two, four


@pytest.mark.parametrize("layout", ["fsdp4", "hsdp2x2"])
def test_params_and_optimizer_reshard_bitwise(runs, layout):
    _, two, four = runs
    ref, got = two[0], four[0][layout]
    for k in ref["params"]:
        assert torch.equal(ref["params"][k], got["params"][k]), k
    for (m1, v1), (m2, v2) in zip(ref["optim"], got["optim"]):
        assert torch.equal(m1, m2) and torch.equal(v1, v2)
    assert got["step"] == ref["step"] == 3


def test_new_layouts_shard_as_expected(runs):
    _, _, four = runs
    assert four[0]["fsdp4"]["placements"] == "(Shard(dim=0),)" and four[0]["fsdp4"]["local_rows"] == 2
    assert four[0]["hsdp2x2"]["placements"] == "(Replicate(), Shard(dim=0))"
    assert four[0]["hsdp2x2"]["local_rows"] == 4                         # 8 experts / 2 shards


def test_continuing_on_a_new_layout_is_close_not_bitwise(runs):
    """Same global batch, different split and reduction tree: equal to rounding, not bit for bit."""
    _, two, four = runs
    g2 = [sum(r["next_losses"][i] for r in two) / 2 for i in range(4)]     # global mean loss per micro-step
    for layout in ("fsdp4", "hsdp2x2"):
        g4 = [sum(r[layout]["next_losses"][i] for r in four) / 4 for i in range(4)]
        for x, y in zip(g2, g4):
            torch.testing.assert_close(x, y, rtol=1e-5, atol=1e-6)
        for k, v in two[0]["next_params"].items():
            torch.testing.assert_close(four[0][layout]["next_params"][k], v, rtol=1e-4, atol=1e-5)


def test_export_to_single_file(runs, tmp_path):
    from torch.distributed.checkpoint.format_utils import dcp_to_torch_save
    ckpt, two, _ = runs
    out = str(tmp_path / "full.pt")
    dcp_to_torch_save(ckpt, out)                                         # no process group needed
    sd = torch.load(out, weights_only=False)
    model = sd["app"]["model"]
    for k, v in two[0]["params"].items():
        assert torch.equal(model[k], v), k
