"""Top-level YAML backend configuration and migration contracts."""

import pytest

from fsdp_turbo.fsdp_turbo_config import load_config_from_yaml
from fsdp_turbo.ops import registry


@pytest.mark.parametrize(
    "content,expected",
    [
        ("", {}),
        (
            "ops:\n  mhc_post: eager\n  mhc_pre_sinkhorn_premix: null",
            {"mhc_post": "eager", "mhc_pre_sinkhorn_premix": None},
        ),
        ("ops:\n  mhc_post: tilelang", {"mhc_post": "tilelang"}),
    ],
)
def test_load_config_from_yaml_preserves_ops_without_setting_dispatch(tmp_path, monkeypatch, content, expected):
    selected = {"mhc_post": "eager"}
    monkeypatch.setattr(registry, "_OPS_BACKEND_CONFIG", selected)
    cached = {}
    monkeypatch.setattr(registry, "_CALLABLE_CACHE", cached)
    path = tmp_path / "config.yaml"
    path.write_text(content, encoding="utf-8")
    assert load_config_from_yaml(path).ops == expected
    assert registry._OPS_BACKEND_CONFIG is selected
    assert registry._CALLABLE_CACHE is cached


@pytest.mark.parametrize(
    "content,message",
    [
        ("ops: null", "must be a dict"),
        ("ops:\n  unknown_op: eager", "Unknown ops operator"),
        ("ops:\n  mhc_post: invalid", "must be one of"),
        ("model:\n  ops:\n    mhc_post: eager", "top-level YAML"),
        ("model:\n  use_fused_mhc: true", "have been removed"),
        ("model:\n  tilekernels:\n    tilekernels_mhc_post: true", "have been removed"),
        ("model:\n  use_triton_inplace_rope: false", "have been removed"),
        ("model:\n  use_fused_partial_rotary: false", "have been removed"),
        ("model:\n  use_deepgemm_wo_a: false", "have been removed"),
        ("model:\n  use_fused_vision_flash_attn: false", "have been removed"),
    ],
)
def test_load_config_from_yaml_rejects_invalid_and_removed_ops(tmp_path, content, message):
    path = tmp_path / "config.yaml"
    path.write_text(content, encoding="utf-8")
    with pytest.raises(ValueError, match=message):
        load_config_from_yaml(path)
