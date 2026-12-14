"""Meta-device init: Kolibri skeleton for free, eager equivalence, FSDP2 on meta (gloo, 2 CPU ranks)."""
from meta_init import fsdp_meta, kolibri_skeleton, meta_matches_eager


def test_kolibri_skeleton_on_meta_is_free_and_exact():
    k = kolibri_skeleton()
    assert k["params"] == 78_103_074_560                   # official total
    assert k["bytes_allocated"] == 0
    assert round(k["fp32_GB"], 1) == 312.4 and round(k["per_gpu_shard_params_128way"] / 1e9, 2) == 0.61


def test_meta_then_init_equals_eager():
    assert meta_matches_eager(seed=0)


def test_fsdp2_meta_materialises_only_local_shards():
    res = fsdp_meta(world=2)
    for r in res:
        assert r["is_meta"] and r["local_shape"] == (32, 32) and r["global_shape"] == (64, 32)
        assert r["local_numel"] * 2 == r["global_numel"]
        assert r["naive_shards_identical"]                 # CPU DTensor has no RNG tracker: the pitfall
        assert r["exact_matches_reference"]                # the per-parameter seeded fix
