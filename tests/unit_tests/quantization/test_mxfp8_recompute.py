from unittest.mock import Mock, patch

import pytest

from fsdp_turbo.fsdp_turbo import FSDPTurbo
from fsdp_turbo.fsdp_turbo_config import (
    FSDPTurboConfig,
    DistributedConfig,
    MemoryConfig,
    QuantizationConfig,
    QuantizeConfig,
)
from fsdp_turbo.quantization import _TORCHAO_AVAILABLE, apply_quantization_plan, get_mxfp8linear_config


def test_null_recipe_plan_is_noop():
    """A present plan with quant_recipe=None stays bf16, torchao or not."""
    plan = QuantizeConfig(
        quant_recipe=None,
        converters=["quantize.linear.mx", "quantize.moe.mx"],
    )
    model = Mock()
    apply_quantization_plan(model, plan)
    model.assert_not_called()


def test_recompute_keeps_requested_on_demand_mode():
    quant_plan = QuantizeConfig(quant_recipe="mxfp8", fsdp_low_precision_all_gather_mode="on-demand")
    engine = Mock()
    engine.model = Mock()
    engine.config = FSDPTurboConfig(
        memory=MemoryConfig(recompute=True),
        distributed=DistributedConfig(expert_fully_shard_parallel_size=8),
        quantization=QuantizationConfig(quantization_plan=quant_plan),
    )

    with (
        patch("fsdp_turbo.quantization.apply_quantization_plan") as apply_plan,
    ):
        FSDPTurbo.apply_quantization_modules(engine)

    assert quant_plan.fsdp_low_precision_all_gather_mode == "on-demand"
    assert quant_plan._recompute_aware is True
    apply_plan.assert_called_once_with(engine.model, quant_plan, efsdp_size=8)


def test_all_mode_does_not_enable_recompute_state_machine():
    quant_plan = QuantizeConfig(quant_recipe="mxfp8", fsdp_low_precision_all_gather_mode="all")
    engine = Mock()
    engine.model = Mock()
    engine.config = FSDPTurboConfig(
        memory=MemoryConfig(recompute=True),
        distributed=DistributedConfig(expert_fully_shard_parallel_size=8),
        quantization=QuantizationConfig(quantization_plan=quant_plan),
    )

    with patch("fsdp_turbo.quantization.apply_quantization_plan"):
        FSDPTurbo.apply_quantization_modules(engine)

    assert quant_plan.fsdp_low_precision_all_gather_mode == "all"
    assert quant_plan._recompute_aware is False


@pytest.mark.skipif(not _TORCHAO_AVAILABLE, reason="needs the optional torchao/torchao-ascend stack")
def test_recompute_aware_flag_is_propagated_to_linear_config():
    quant_plan = QuantizeConfig(quant_recipe="mxfp8")
    quant_plan._recompute_aware = True

    linear_config = get_mxfp8linear_config(quant_plan)

    assert linear_config._recompute_aware is True


def test_null_recipe_plan_stays_bf16_with_recompute():
    """Legacy configs keep leftover converters with a null recipe: bf16 stays bf16."""
    config = FSDPTurboConfig(
        memory=MemoryConfig(recompute=True),
        quantization=QuantizationConfig(
            quantization_plan=QuantizeConfig(
                quant_recipe=None,
                converters=["quantize.linear.mx", "quantize.moe.mx"],
                quant_apply_modules=["model.layers.{*}"],
            ),
        ),
    )

    plan = config.quantization.quantization_plan
    assert plan._recompute_aware is False
    assert plan.enable_fsdp_low_precision_all_gather is False
