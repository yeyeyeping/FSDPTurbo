# Copyright (c) 2026, Huawei Technologies Co., Ltd. All rights reserved.
"""MoonEP must reject the configurations it cannot honour, at validation time.

Every case here was checked by building the configuration and seeing what
validation did, not by reading it. Expert FSDP wrapping the weights MoonEP
owns, or a MoE quantization converter replacing the expert GEMM MoonEP
provides, would have produced wrong training rather than an error.
"""

import logging
import textwrap

import pytest

torch = pytest.importorskip("torch")

from fsdp_turbo.fsdp_turbo_config import (  # noqa: E402
    DataConfig,
    DistributedConfig,
    EPPlanConfig,
    FSDPTurboConfig,
    FSDPPlanConfig,
    MoonEPConfig,
    QuantizationConfig,
    QuantizeConfig,
    VPPlanConfig,
    load_config_from_yaml,
)


@pytest.mark.parametrize(
    ("vp_size", "plan"),
    [(1, VPPlanConfig(apply_modules=["table"])), (2, None), (2, VPPlanConfig(apply_modules=[]))],
)
def test_inactive_vp_leaves_fsdp_ownership_intact(vp_size, plan, caplog, monkeypatch):
    """A partial VP config must not exclude an ordinary embedding from FSDP."""
    monkeypatch.setenv("WORLD_SIZE", "2")
    config = FSDPTurboConfig(
        distributed=DistributedConfig(
            vocab_parallel_size=vp_size,
            vp_plan=plan,
            fsdp_plan=FSDPPlanConfig(apply_modules={"table": {}}, ignored_modules=["other"]),
        )
    )
    assert config.distributed.vp_plan is None
    assert "table" in config.distributed.fsdp_plan.apply_modules
    assert config.distributed.fsdp_plan.ignored_modules == ["other"]
    assert "Skipping vocabulary parallelism" in caplog.text


@pytest.mark.parametrize("prefetch,split", [(True, False), (False, True), (True, True)])
def test_device_vp_rejects_host_prefetch_options(prefetch, split, monkeypatch):
    monkeypatch.setenv("WORLD_SIZE", "2")
    plan = VPPlanConfig(apply_modules=["table"], prefetch=prefetch, prefetch_split=split)
    with pytest.raises(ValueError, match="require host_by_cpu"):
        FSDPTurboConfig(distributed=DistributedConfig(vocab_parallel_size=2, vp_plan=plan))


def test_host_vp_accepts_split_without_prefetch(monkeypatch):
    monkeypatch.setenv("WORLD_SIZE", "2")
    plan = VPPlanConfig(apply_modules=["table"], host_by_cpu=True, prefetch_split=True)
    config = FSDPTurboConfig(distributed=DistributedConfig(vocab_parallel_size=2, vp_plan=plan))
    assert not config.distributed.vp_plan.prefetch
    assert "table" in config.distributed.fsdp_plan.ignored_modules


@pytest.mark.parametrize(
    "vp_size,replicas,vfsdp", [(4, 2, None), (16, 1, None), (4, 0, None), (4, -1, None), (4, 1, 0), (4, 1, 2)]
)
def test_vp_rejects_impossible_layouts(monkeypatch, vp_size, replicas, vfsdp):
    monkeypatch.setenv("WORLD_SIZE", "12")
    plan = VPPlanConfig(apply_modules=["table"])
    with pytest.raises(ValueError, match="divide WORLD_SIZE"):
        FSDPTurboConfig(
            distributed=DistributedConfig(
                vocab_parallel_size=vp_size,
                vocab_data_parallel_size=replicas,
                vocab_fully_shard_parallel_size=vfsdp,
                vp_plan=plan,
            )
        )


@pytest.mark.parametrize("vp_size", [0, -1, 3])
def test_mesh_needs_a_valid_vp_size_even_without_targets(monkeypatch, vp_size):
    monkeypatch.setenv("WORLD_SIZE", "8")
    with pytest.raises(ValueError, match="vocab_parallel_size"):
        FSDPTurboConfig(distributed=DistributedConfig(vocab_parallel_size=vp_size))


@pytest.mark.parametrize("world_size,vp_size,replicas", [(4, 4, 2), (64, 8, None)])
def test_explicit_vfsdp_uses_mesh_replica_count_for_fsdp_ownership(monkeypatch, world_size, vp_size, replicas):
    monkeypatch.setenv("WORLD_SIZE", str(world_size))
    config = DistributedConfig(
        vocab_parallel_size=vp_size,
        vocab_fully_shard_parallel_size=1,
        vp_plan=VPPlanConfig(apply_modules=["table"]),
    )
    if replicas is not None:
        config.vocab_data_parallel_size = replicas
    distributed = FSDPTurboConfig(distributed=config).distributed
    assert distributed.vocab_data_parallel_size == world_size // vp_size
    assert ("table" in distributed.fsdp_plan.ignored_modules) == (world_size == vp_size)


def build(ep_kwargs=None, quantization_plan=None, dispatcher="moonep", memory=None, **distributed_kwargs):
    ep = {"apply_modules": ["model.layers.{*}.mlp.experts"], "dispatcher": dispatcher}
    ep.update(ep_kwargs or {})
    values = {
        "expert_parallel_size": 2,
        "expert_fully_shard_parallel_size": 1,
        "ep_plan": EPPlanConfig(**ep),
    }
    values.update(distributed_kwargs)
    kwargs = {"distributed": DistributedConfig(**values)}
    if quantization_plan is not None:
        kwargs["quantization"] = QuantizationConfig(quantization_plan=quantization_plan)
    if memory is not None:
        kwargs["memory"] = memory
    return FSDPTurboConfig(**kwargs)


def test_the_baseline_configuration_is_accepted():
    """So the rejections below mean something."""
    config = build()
    assert config.distributed.ep_plan.dispatcher == "moonep"
    assert config.distributed.expert_fully_shard_parallel_size == 1
    assert config.distributed.ep_plan.apply_efsdp_modules == []


def test_expert_fsdp_size_mirrors_weights():
    """efsdp>1 is the FSDP2-owned path: experts are wrapped, MoonEP only mirrors."""
    config = build(expert_fully_shard_parallel_size=2)
    assert config.distributed.expert_fully_shard_parallel_size == 2
    assert config.distributed.ep_plan.apply_efsdp_modules == ["model.layers.{*}.mlp.experts"]


def test_explicit_expert_fsdp_modules_require_efsdp():
    """Was accepted: the list is only defaulted when it was not given."""
    with pytest.raises(ValueError, match="expert_fully_shard_parallel_size=1"):
        build(ep_kwargs={"apply_efsdp_modules": ["model.layers.{*}.mlp.experts"]})


def test_explicit_expert_fsdp_modules_are_kept():
    selected = ["model.layers.{*}.mlp.experts"]
    config = build(expert_fully_shard_parallel_size=2, ep_kwargs={"apply_efsdp_modules": selected})
    assert config.distributed.ep_plan.apply_efsdp_modules == selected


def test_an_explicitly_empty_expert_fsdp_list_is_fine():
    assert build(ep_kwargs={"apply_efsdp_modules": []}) is not None


def test_expert_parallel_must_be_enabled():
    with pytest.raises(ValueError, match="expert_parallel_size"):
        build(expert_parallel_size=1)


def test_moe_quantization_converter_is_rejected():
    with pytest.raises(ValueError, match="MoE"):
        build(quantization_plan=QuantizeConfig(quant_recipe="mxfp8", converters=["quantize.moe.mx"]))


def test_quantized_grouped_matmul_is_rejected():
    plan = QuantizeConfig(quant_recipe="mxfp8")
    plan.quant_gmm = True
    with pytest.raises(ValueError, match="MoE"):
        build(quantization_plan=plan)


def test_non_expert_quantization_is_allowed():
    """MoonEP only owns the expert path; quantizing dense linears is unaffected."""
    assert build(quantization_plan=QuantizeConfig(quant_recipe="mxfp8", converters=["quantize.linear.mx"])) is not None


def test_dense_lp_ag_survives_validation_with_default_efsdp():
    """EFSDP=1 must not silently strip LP-AG from a dense-only plan; only the
    MoE GMM converter falls back to jit_quant at apply time.
    """
    config = build(quantization_plan=QuantizeConfig(quant_recipe="mxfp8", converters=["quantize.linear.mx"]))
    plan = config.quantization.quantization_plan
    assert config.distributed.expert_fully_shard_parallel_size == 1
    assert plan.enable_fsdp_low_precision_all_gather is True


def test_a_recipe_without_converters_is_allowed():
    assert build(quantization_plan=QuantizeConfig(quant_recipe="mxfp8")) is not None


def test_other_dispatchers_keep_moe_quantization():
    assert (
        build(
            dispatcher="all2all",
            quantization_plan=QuantizeConfig(quant_recipe="mxfp8", converters=["quantize.moe.mx"]),
        )
        is not None
    )


def test_ulysses_is_not_rejected_alongside_moonep():
    """Records the resolution of a suspected conflict.

    ``parallel_state`` builds the EP mesh from ``('edp', 'efsdp', 'ep')`` with
    only the expert sizes and puts ulysses in a separate mesh, so an EP group's
    ranks do not depend on it. Nothing to reject; this keeps a guard from
    creeping in that claims otherwise.
    """
    from fsdp_turbo.fsdp_turbo_config import CPPlanConfig

    config = build(
        ulysses_parallel_size=2,
        cp_plan=CPPlanConfig(
            ulysses_function_patches=[
                {"type": "attention", "target_functions": ["torch.nn.functional.scaled_dot_product_attention"]}
            ]
        ),
    )
    assert config.distributed.ulysses_parallel_size == 2
    assert config.distributed.ep_plan.dispatcher == "moonep"


def test_moonep_defaults_are_materialized():
    config = build()
    moon = config.distributed.ep_plan.moonep_config
    assert moon == MoonEPConfig()
    assert config.distributed.ep_plan.apply_efsdp_modules == []


def test_default_divide_factor_is_world_when_edp_is_two(monkeypatch):
    """Candidate C-3 does not rewrite this formula.

    ``WORLD_SIZE=4``, EP=2, efsdp=1 → edp=2 and the factor is still 4
    (``ep * efsdp * edp``), not 2. Only changing the divisor would leave the
    two replicas unsynced. This pins the current value so a silent rewrite
    is visible; it is not an authorization to change it.
    """
    monkeypatch.setenv("WORLD_SIZE", "4")
    config = build(expert_parallel_size=2, expert_fully_shard_parallel_size=1)
    assert config.distributed.ep_plan.gradient_divide_factor == 4


@pytest.mark.parametrize(
    "moon_config, message",
    [
        (MoonEPConfig(num_sms=0), "num_sms"),
        (MoonEPConfig(token_padding=0), "token_padding"),
        (MoonEPConfig(tokens_per_rank=0), "tokens_per_rank"),
        (MoonEPConfig(top_k=0), "top_k"),
    ],
)
def test_moonep_rejects_invalid_tuning(moon_config, message):
    with pytest.raises(ValueError, match=message):
        build(ep_kwargs={"moonep_config": moon_config})


def test_yaml_loads_nested_moonep_config(tmp_path):
    path = tmp_path / "config.yaml"
    path.write_text(
        textwrap.dedent(
            """
            distributed:
              expert_parallel_size: 2
              expert_fully_shard_parallel_size: 1
              ep_plan:
                apply_modules: ["model.layers.{*}.mlp.experts"]
                dispatcher: moonep
                moonep_config:
                  num_sms: 24
                  token_padding: 64
                  tokens_per_rank: 512
                  top_k: 4
            """
        ),
        encoding="utf-8",
    )
    config = load_config_from_yaml(path)
    moon = config.distributed.ep_plan.moonep_config
    assert isinstance(moon, MoonEPConfig)
    assert (moon.num_sms, moon.token_padding) == (24, 64)
    assert (moon.tokens_per_rank, moon.top_k) == (512, 4)


def test_efsdp_divide_factor_is_still_the_world(monkeypatch):
    """efsdp>1 does not shrink the divisor.

    ``WORLD_SIZE=8``, EP=2, efsdp=4 → edp=1 and the factor is 8. Expert FSDP2
    applies this factor; MoonEP's own divisor stays 1 on that path.
    """
    monkeypatch.setenv("WORLD_SIZE", "8")
    config = build(expert_parallel_size=2, expert_fully_shard_parallel_size=4)
    assert config.distributed.ep_plan.gradient_divide_factor == 8
    assert config.distributed.expert_fully_shard_parallel_size == 4
    assert config.distributed.ep_plan.apply_efsdp_modules == ["model.layers.{*}.mlp.experts"]


def test_empty_efsdp_list_is_filled_when_moonep_needs_it():
    """An explicit empty list is the same as omitting it: efsdp>1 must wrap experts."""
    config = build(expert_fully_shard_parallel_size=2, ep_kwargs={"apply_efsdp_modules": []})
    assert config.distributed.ep_plan.apply_efsdp_modules == ["model.layers.{*}.mlp.experts"]


def test_yaml_loads_moonep_expert_fsdp(tmp_path):
    path = tmp_path / "config.yaml"
    path.write_text(
        textwrap.dedent(
            """
            distributed:
              expert_parallel_size: 2
              expert_fully_shard_parallel_size: 4
              ep_plan:
                apply_modules: ["model.layers.{*}.mlp.experts"]
                apply_efsdp_modules: ["model.layers.{*}.mlp.experts"]
                dispatcher: moonep
                gradient_divide_factor: 8
            """
        ),
        encoding="utf-8",
    )
    config = load_config_from_yaml(path)
    assert config.distributed.expert_fully_shard_parallel_size == 4
    assert config.distributed.ep_plan.dispatcher == "moonep"
    assert config.distributed.ep_plan.apply_efsdp_modules == ["model.layers.{*}.mlp.experts"]
    assert config.distributed.ep_plan.gradient_divide_factor == 8


def test_custom_model_config_keys_are_kept(tmp_path):
    """Model-owned keys outside ModelConfig survive YAML loading."""
    path = tmp_path / "config.yaml"
    path.write_text(
        textwrap.dedent(
            """
            model:
              model_name_or_path: "dummy/model"
              custom_model_switch: true
              custom_model_list: [1, 2]
            """
        ),
        encoding="utf-8",
    )
    config = load_config_from_yaml(path)
    assert config.model.custom_model_switch is True  # pylint: disable=no-member
    assert config.model.custom_model_list == [1, 2]  # pylint: disable=no-member


def test_unknown_keys_outside_model_section_are_dropped(tmp_path):
    """Only the model section accepts custom keys."""
    path = tmp_path / "config.yaml"
    path.write_text(
        textwrap.dedent(
            """
            run:
              custom_run_switch: true
            """
        ),
        encoding="utf-8",
    )
    config = load_config_from_yaml(path)
    assert not hasattr(config.run, "custom_run_switch")


def test_underscore_custom_model_key_is_not_attached(tmp_path):
    """Custom keys must not create private attributes."""
    path = tmp_path / "config.yaml"
    path.write_text(
        textwrap.dedent(
            """
            model:
              _custom_private: true
            """
        ),
        encoding="utf-8",
    )
    config = load_config_from_yaml(path)
    assert not hasattr(config.model, "_custom_private")


def test_non_string_model_config_key_is_ignored(tmp_path, caplog, monkeypatch):
    """YAML turns on/off/yes/no and numbers into non-str keys; they must not crash."""
    monkeypatch.delenv("RANK", raising=False)
    path = tmp_path / "config.yaml"
    path.write_text(
        textwrap.dedent(
            """
            model:
              on: true
              2048: custom
            """
        ),
        encoding="utf-8",
    )
    with caplog.at_level(logging.WARNING):
        load_config_from_yaml(path)
    assert "non-string config key" in caplog.text


def pack_config(**overrides):
    values = {"pack_online": True, "is_multimodal": True, "sfa_layout": "TND"}
    values.update(overrides)
    return FSDPTurboConfig(data=DataConfig(**values))


def test_pack_online_config_validation():
    # pack_online requires multimodal data and the TND layout.
    for sfa_layout in (None, "BSND"):
        with pytest.raises(ValueError, match="pack_online.*TND"):
            pack_config(sfa_layout=sfa_layout)
    with pytest.raises(ValueError, match="pack_online.*is_multimodal"):
        pack_config(is_multimodal=False)
    # max_documents_per_pack is a non-negative integer; the policy is an enum.
    for max_documents in (-1, True):
        with pytest.raises(ValueError, match="max_documents_per_pack"):
            pack_config(max_documents_per_pack=max_documents)
    with pytest.raises(ValueError, match="pack_oversized_policy"):
        pack_config(pack_oversized_policy="drop")
    # The supported combination loads and keeps its fields.
    config = pack_config(max_documents_per_pack=2, pack_oversized_policy="skip")
    assert config.data.pack_online
    assert config.data.max_documents_per_pack == 2
    assert config.data.pack_oversized_policy == "skip"
