"""dcp.async_save: training is blocked only for staging; the checkpoint is a consistent snapshot even
though training keeps changing the weights while the background writer runs."""
import os
import sys

import pytest
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from ckpt_lib import run_ranks                                  # noqa: E402
from experiments import async_save_check, gpu_stager_check     # noqa: E402


def test_async_save_snapshot_and_blocking_time(tmp_path):
    r = run_ranks(async_save_check, 2, str(tmp_path / "async"))[0]
    assert r["snapshot_ok"]                     # state at save time, not a mix of old and new weights
    assert r["t_block_big"] < r["t_total_big"]  # the caller got control back before the write finished


@pytest.mark.skipif(not torch.cuda.is_available(), reason="DefaultStager's async staging needs CUDA")
def test_default_stager_on_gpu(tmp_path):
    r = run_ranks(gpu_stager_check, 1, str(tmp_path / "gpu"), backend="cpu:gloo,cuda:nccl")[0]
    assert r["type"] == "AsyncSaveResponse"     # staging_completion + upload_completion futures
    assert r["snapshot_ok"] and r["weights_moved_after"]
    assert r["t_return"] <= r["t_staged"] <= r["t_done"]
