"""Top-level YAML backend configuration and migration contracts."""

import pytest

from fsdp_turbo.fsdp_turbo_config import OpsConfig, OpsPolicyConfig, load_config_from_yaml
from fsdp_turbo.ops import registry


@pytest.mark.parametrize(
    "content,expected",
    [
        ("", {}),
        (
            "ops:\n  mhc_post: eager\n  mhc_pre_sinkhorn_premix: null\n  sqrtsoftplus_router: tilekernels",
            {"mhc_post": "eager", "mhc_pre_sinkhorn_premix": None, "sqrtsoftplus_router": "tilekernels"},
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
    assert load_config_from_yaml(path).ops == OpsConfig(**expected)
    assert registry._OPS_BACKEND_CONFIG is selected
    assert registry._CALLABLE_CACHE is cached


@pytest.mark.parametrize(
    "content,message",
    [
        ("ops: null", "must be an OpsConfig"),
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


@pytest.mark.parametrize(
    "option,target", [("use_fused_clipped_swiglu", "ops.clipped_swiglu"), ("use_fused_rmsnorm", "ops.rms_norm")]
)
@pytest.mark.parametrize("value", ["true", "false"])
def test_v4_loader_rejects_obsolete_model_options(tmp_path, option, target, value):
    path = tmp_path / "config.yaml"
    path.write_text(f"model:\n  {option}: {value}\n", encoding="utf-8")
    with pytest.raises(ValueError, match=target):
        load_config_from_yaml(path, model_option_migrations={option: target})


def test_other_models_keep_clipped_swiglu_boolean(tmp_path):
    path = tmp_path / "config.yaml"
    path.write_text("model:\n  use_fused_clipped_swiglu: true\n", encoding="utf-8")
    assert load_config_from_yaml(path).model.use_fused_clipped_swiglu is True


def test_v4_backend_yaml_load_does_not_set_dispatch(tmp_path, monkeypatch):
    selected = {"rms_norm": "eager"}
    monkeypatch.setattr(registry, "_OPS_BACKEND_CONFIG", selected)
    path = tmp_path / "config.yaml"
    path.write_text("ops:\n  clipped_swiglu: ascendc\n  rms_norm: ascendc\n", encoding="utf-8")
    config = load_config_from_yaml(path)
    assert config.ops == OpsConfig(clipped_swiglu="ascendc", rms_norm="ascendc")
    assert registry._OPS_BACKEND_CONFIG is selected


def test_configured_fallback_is_opt_in(monkeypatch):
    monkeypatch.setattr(registry, "_BACKEND_REGISTRY", {"mhc_post": {"eager": {"*": lambda: 7}}})
    monkeypatch.setattr(registry, "_OPS_BACKEND_CONFIG", {})
    monkeypatch.setattr(registry, "_CALLABLE_CACHE", {})
    registry.set_ops_backend_config(OpsConfig(mhc_post="ascendc"))
    with pytest.raises(RuntimeError, match="Fallback is disabled"):
        registry.dispatch_op("mhc_post")
    registry.set_ops_backend_config(OpsConfig(mhc_post="ascendc", config=OpsPolicyConfig(enable_fallback=["mhc_post"])))
    assert registry.dispatch_op("mhc_post") == 7
    registry.set_ops_backend_config(OpsConfig(mhc_post="ascendc"))
    with pytest.raises(RuntimeError, match="Fallback is disabled"):
        registry.dispatch_op("mhc_post")


def test_setter_replaces_configuration_and_clears_cache(monkeypatch):
    monkeypatch.setattr(registry, "_OPS_BACKEND_CONFIG", None)
    monkeypatch.setattr(registry, "_CALLABLE_CACHE", {"mhc_post": {"*": lambda: 0}})
    ops = OpsConfig(mhc_post="eager", config=OpsPolicyConfig(enable_fallback=["mhc_post"]))
    registry.set_ops_backend_config(ops)
    assert registry._OPS_BACKEND_CONFIG is ops
    assert not registry._CALLABLE_CACHE
    assert registry._OPS_BACKEND_CONFIG.config.enable_fallback == ["mhc_post"]
    registry.set_ops_backend_config({"rms_norm": "eager"})
    assert registry._OPS_BACKEND_CONFIG.mhc_post is None
    assert registry._OPS_BACKEND_CONFIG.rms_norm == "eager"
    assert registry._OPS_BACKEND_CONFIG.config.enable_fallback == []


@pytest.mark.parametrize("ops", [None, OpsConfig(), OpsConfig(mhc_post=None)])
def test_unconfigured_operator_falls_back_without_allowlist(monkeypatch, ops):
    monkeypatch.setattr(registry, "_BACKEND_REGISTRY", {"mhc_post": {"eager": {"*": lambda: 7}}})
    monkeypatch.setattr(registry, "_OPS_BACKEND_CONFIG", ops)
    monkeypatch.setattr(registry, "_CALLABLE_CACHE", {})
    assert registry.dispatch_op("mhc_post") == 7
    assert registry.dispatch_op("mhc_post") == 7
