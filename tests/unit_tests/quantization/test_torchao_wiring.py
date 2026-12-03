# Copyright (c) 2026, Huawei Technologies Co., Ltd. All rights reserved.
"""FSDPTurbo quantization wiring tests: import only library config classes
and verify conversion through the framework entry point. Internal compute
functions, operator arguments, and numerics are covered by torchao-ascend tests.
"""

import torch
from torch import nn
from unittest.mock import Mock, patch

import pytest

pytest.importorskip("torchao_ascend")
pytest.importorskip("torchao.mxfp8")

from torchao_ascend.features.training.mxfp8 import MXFP8GMMConfig  # noqa: E402
from torchao.mxfp8_qat import MXFP8GMMQATConfig, MXFP8LinearQAT  # noqa: E402
from torchao.w4a8 import W4A8QATConfig  # noqa: E402

from fsdp_turbo.fsdp_turbo_config import EPPlanConfig, QuantizeConfig  # noqa: E402
from fsdp_turbo.distributed.expert_parallel.expert_parallel import expert_parallelize_modules  # noqa: E402
from fsdp_turbo.quantization import apply_quantization_plan  # noqa: E402


class _FusedExperts(nn.Module):
    """Minimal fused-layout MoE experts module (PatchKimiMoeExperts shape contract).

    Contraction dims (shape[1]) are block_size-aligned, as the real K3
    weights are (3584/3072 for block 32).
    """

    def __init__(self, num_experts=2, hidden=32, intermediate=32):
        super().__init__()
        self.num_experts = num_experts
        self.hidden_dim = hidden
        self.act_fn = torch.nn.functional.silu
        self.gate_up_proj = nn.Parameter(torch.randn(num_experts, hidden, 2 * intermediate))
        self.down_proj = nn.Parameter(torch.randn(num_experts, intermediate, hidden))


def _quantize_config(**overrides):
    fields = dict(
        quant_recipe="w4a8",
        block_size=32,
        quant_apply_modules=["layers.{*}.mlp.experts"],
        quant_ignored_modules=[],
        converters=["quantize.moe.w4a8"],
        extra_args={"quantize_weights": True},
    )
    fields.update(overrides)
    return QuantizeConfig(**fields)


class _Holder(nn.Module):
    """Wraps the experts module at the fqn the YAML patterns point at."""

    def __init__(self, experts):
        super().__init__()
        self.layers = nn.ModuleDict({"0": nn.ModuleDict({"mlp": nn.ModuleDict({"experts": experts})})})


def test_w4a8_prepare_fails_loudly_when_nothing_matched():
    plan = _quantize_config()
    model = nn.Sequential(nn.Linear(32, 32), nn.Linear(32, 32))
    with pytest.raises(RuntimeError, match="patched 0 modules"):
        apply_quantization_plan(model, plan)


def test_w4a8_prepare_patches_matching_module_in_place():
    experts = _FusedExperts()
    model = _Holder(experts)
    orig_forward = experts.forward
    apply_quantization_plan(model, _quantize_config())
    assert bool(getattr(experts, "_w4a8_qat_active", False))
    assert experts._w4a8_block_size == 32
    assert experts.forward is not orig_forward


@pytest.mark.xfail(
    reason="W4A8 EP overlay (module._quant_config / experts_forward) is pending "
    "upstream torchao-ascend; the W4A8 converter currently patches forward only",
    strict=False,
)
def test_w4a8_ep_overlay_wiring():
    experts = _FusedExperts()
    model = _Holder(experts)
    apply_quantization_plan(model, _quantize_config())
    assert callable(experts.experts_forward)
    assert experts._quant_config.step == "prepare"
    config = experts._quant_config
    assert isinstance(config, W4A8QATConfig)
    assert config.dispatch_preprocess_fn is None
    compute = experts.experts_forward
    options = dict(
        enable_lp_all_gather=True,
        fsdp_world_size=2,
        fsdp_low_precision_all_gather_mode="persistent",
        weight_quant_fn=Mock(),
    )
    # These arguments are metadata only; W4A8 does not implement LP-AG yet.
    compatible_config = W4A8QATConfig(**options)
    assert compatible_config.enable_lp_all_gather
    mesh = Mock(device_type="cpu")
    with (
        patch("torch.distributed.get_rank", return_value=0),
        patch("torch.distributed.get_world_size", return_value=2),
        patch("fsdp_turbo.distributed.expert_parallel.expert_parallel.distribute_experts_module"),
    ):
        expert_parallelize_modules(
            model,
            mesh,
            EPPlanConfig(apply_modules=["layers.0.mlp.experts"]),
            quantization_options=options,
        )
    assert experts.experts_forward == compute
    assert experts.forward != compute
    for name, value in options.items():
        assert getattr(config, name) == value
    for name in ("dispatch_preprocess_fn", "alltoall_dispatch_fn", "alltoall_combine_fn", "fixed_router_fn"):
        assert callable(getattr(config, name))


def test_unknown_converter_rejected():
    plan = _quantize_config(converters=["quantize.moe.nope"])
    with pytest.raises(ValueError, match="Unknown quantization converter"):
        apply_quantization_plan(nn.Sequential(nn.Linear(32, 32)), plan)


def test_quantize_installs_w8a16_expert_compute():
    """W8A16 QAT installs full and compute-only forwards without replacing master weights."""
    experts = _FusedExperts()
    # Current W8A16 kernels use out-first weights.
    experts.gate_up_proj = nn.Parameter(experts.gate_up_proj.transpose(1, 2).contiguous())
    experts.down_proj = nn.Parameter(experts.down_proj.transpose(1, 2).contiguous())
    gate_up, down = experts.gate_up_proj, experts.down_proj
    apply_quantization_plan(
        _Holder(experts),
        _quantize_config(
            converters=["quantize.moe.w8a16"],
            quant_apply_modules=["layers.*"],
        ),
    )
    assert isinstance(experts._quant_config, MXFP8GMMQATConfig)
    assert experts._quant_config.weight_only is True
    assert experts._quant_config.block_size == 32
    assert callable(experts.experts_forward)
    assert experts.experts_forward.__self__ is experts
    assert experts.forward.__self__ is experts
    assert experts.experts_forward != experts.forward
    assert experts.gate_up_proj is gate_up
    assert experts.down_proj is down


def test_quantize_prepares_w8a16_linear():
    """Dense W8A16 converter class-swaps ``nn.Linear`` into ``MXFP8LinearQAT``."""
    linear = nn.Linear(32, 32)
    holder = nn.Module()
    holder.layers = nn.ModuleDict({"0": nn.ModuleDict({"mlp": nn.ModuleDict({"linear": linear})})})
    apply_quantization_plan(
        holder,
        _quantize_config(
            converters=["quantize.linear.w8a16"],
            quant_apply_modules=["layers.{*}"],
        ),
    )
    assert isinstance(linear, MXFP8LinearQAT)
    assert linear.config.weight_only is True
    assert linear.config.block_size == 32
    output = linear(torch.randn(4, 32))
    assert output.shape == (4, 32)


def test_quantize_installs_mx_expert_compute():
    """MXFP8 JIT conversion installs compute-only forward and preserves the module's master weights."""
    experts = _FusedExperts()
    gate_up, down = experts.gate_up_proj, experts.down_proj
    plan = _quantize_config(
        converters=["quantize.moe.mx"],
        quant_apply_modules=["layers.*"],
        enable_fsdp_low_precision_all_gather=False,
    )
    apply_quantization_plan(_Holder(experts), plan)
    assert isinstance(experts._quant_config, MXFP8GMMConfig)
    assert experts._quant_config.quant_mode == "jit_quant"
    assert callable(experts.experts_forward)
    assert experts.experts_forward.__self__ is experts
    assert experts.forward.__self__ is experts
    assert experts.experts_forward != experts.forward
    assert experts.gate_up_proj is gate_up
    assert experts.down_proj is down
