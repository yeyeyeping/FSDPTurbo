# Copyright (c) 2026, Huawei Technologies Co., Ltd. All rights reserved.
"""Exercise legacy contracts without requiring Ascend hardware."""

import importlib
import sys
import weakref
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from fsdp_turbo import quantization
from fsdp_turbo.fsdp_turbo_config import QuantizeConfig
from fsdp_turbo.ops import quantize as quant_ops
from fsdp_turbo.ops import registry
from fsdp_turbo.quantization.mx_group_gemm import mx_quant_group_gemm
from fsdp_turbo.quantization import build_model_converter


def test_converter_null_recipe_does_not_require_torchao(monkeypatch):
    monkeypatch.setattr(quantization, "_TORCHAO_AVAILABLE", False)
    model = torch.nn.Linear(4, 4)
    original_weight = model.weight
    converter = build_model_converter(QuantizeConfig(converters=["quantize.linear.mx"]))
    assert converter.convert(model) is None
    assert model.weight is original_weight


def test_converter_reports_missing_backend(monkeypatch):
    monkeypatch.setattr(quantization, "_TORCHAO_AVAILABLE", False)
    converter = build_model_converter(QuantizeConfig(quant_recipe="mxfp8", converters=["quantize.linear.mx"]))
    with pytest.raises(RuntimeError, match="torchao/torchao-ascend"):
        converter.convert(torch.nn.Linear(4, 4))


def test_converter_preserves_order_filters_and_recompute_config(monkeypatch):
    monkeypatch.setattr(quantization, "_TORCHAO_AVAILABLE", True)
    monkeypatch.setattr(quantization, "MXFP8LinearConfig", SimpleNamespace)
    monkeypatch.setattr(quantization, "MXFP8GMMConfig", SimpleNamespace(from_linear=lambda config: config))
    monkeypatch.setattr(quantization, "mxfp8_module_filter_fn", lambda config: "linear-filter")
    monkeypatch.setattr(quantization, "mxfp8_moe_filter_fn", lambda config: "moe-filter")
    quantize = Mock()
    monkeypatch.setattr(quantization, "quantize_", quantize)
    plan = QuantizeConfig(
        quant_recipe="mxfp8",
        converters=["quantize.moe.mx", "quantize.linear.mx"],
        quant_apply_modules=["model.layers.{*}"],
        quant_ignored_modules=["model.layers.0.mlp"],
        enable_fsdp_low_precision_all_gather=True,
        fsdp_low_precision_all_gather_mode="on-demand",
        fsdp_world_size=8,
    )
    plan._recompute_aware = True
    model = torch.nn.Linear(64, 64)
    build_model_converter(plan).convert(model)
    assert [call.kwargs["filter_fn"] for call in quantize.call_args_list] == ["moe-filter", "linear-filter"]
    # The MoE converter falls back to jit_quant when EFSDP=1 (default in tests)
    # and also clears the LP-AG flag (the pinned nightly drives GMM weight
    # wrapping from it), while the dense converter keeps lp_ag untouched.
    expected_quant_modes = ["jit_quant", "lp_ag"]  # [moe.mx, linear.mx]
    for call, expected_qm in zip(quantize.call_args_list, expected_quant_modes):
        converted_model, config = call.args
        assert converted_model is model
        assert config.mxfp8_apply_modules == plan.quant_apply_modules
        assert config.mxfp8_ignored_modules == plan.quant_ignored_modules
        assert config._recompute_aware is True
        assert config.quant_mode == expected_qm
        assert config.enable_fsdp_low_precision_all_gather is (expected_qm == "lp_ag")
        assert config.fsdp_world_size == 8
        assert config.fsdp_low_precision_all_gather_mode == "on-demand"
        assert config.weight_quant_fn is quantization.cached_weight_quant


@pytest.fixture(name="quant_backend")
def _quant_backend_fixture(monkeypatch):
    """Stand in only for optional backend types and hardware-dependent helpers."""

    class PreQuantWeight(torch.Tensor):
        pass

    class PostQuantWeight(torch.Tensor):
        def get_forward_pair(self):
            return self.payload, self.scale

    distributed = ModuleType("torchao.distributed")
    distributed.PreQuantWeight = PreQuantWeight
    distributed.PostQuantWeight = PostQuantWeight
    for name in (
        "MXFP8WeightPhase",
        "ensure_mxfp8_backward_phase",
        "mark_module_for_recompute",
        "mxfp8_recompute_context",
        "register_recompute_aware_group",
        "resolve_live_post_quant_weight",
        "select_recompute_aware_phase",
    ):
        setattr(distributed, name, object())
    backend = ModuleType("torchao_ascend")
    backend.distributed = distributed
    backend.mxfp8 = SimpleNamespace(view_as_n_dim=lambda tensor, ndim: tensor, float4_dtype=lambda: 296)
    training_mxfp8 = SimpleNamespace(
        MXFP8LinearConfig=SimpleNamespace,
        MXFP8GMMConfig=SimpleNamespace(from_linear=lambda config: config),
        moe_filter_fn=lambda config: "moe-filter",
        module_filter_fn=lambda config: "linear-filter",
        view_as_n_dim=lambda tensor, ndim: tensor,
        float4_dtype=lambda: 296,
    )
    mxfp8_qat = SimpleNamespace(
        MXFP8LinearQATConfig=SimpleNamespace,
        MXFP8GMMQATConfig=SimpleNamespace,
        mxfp8_linear_qat_filter_fn=lambda config: "w8a16-linear-filter",
        mxfp8_gmm_qat_filter_fn=lambda config: "w8a16-moe-filter",
    )
    # The bridge imports the training mxfp8 feature by feature path from
    # torchao_ascend.
    monkeypatch.setitem(sys.modules, "torchao_ascend", backend)
    monkeypatch.setitem(sys.modules, "torchao.mxfp8", training_mxfp8)
    monkeypatch.setitem(sys.modules, "torchao.mxfp8_qat", mxfp8_qat)
    monkeypatch.setitem(sys.modules, "torchao.distributed", distributed)
    return backend


@pytest.mark.parametrize("backend_available", [True, False])
def test_public_exports_share_backend_objects(monkeypatch, quant_backend, backend_available):
    if not backend_available:
        monkeypatch.setitem(sys.modules, "torchao.distributed", None)
    path = Path(quantization.__file__)
    spec = importlib.util.spec_from_file_location("test_quantization_entry", path)
    entry = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(entry)
    for name in (
        "PreQuantWeight",
        "PostQuantWeight",
        "MXFP8WeightPhase",
        "ensure_mxfp8_backward_phase",
        "mark_module_for_recompute",
        "mxfp8_recompute_context",
        "register_recompute_aware_group",
        "resolve_live_post_quant_weight",
        "select_recompute_aware_phase",
    ):
        assert name in entry.__all__
        if backend_available:
            assert getattr(entry, name) is getattr(quant_backend.distributed, name)
        else:
            assert not hasattr(entry, name)
    assert entry.hook_optimizer_step is quantization.hook_optimizer_step
    model = torch.nn.Linear(4, 4)
    assert entry.build_model_converter(QuantizeConfig()).convert(model) is None


def test_public_cache_exports_share_implementation():
    from fsdp_turbo.quantization import cache

    for name in ("cached_weight_quant", "clear_weight_cache", "hook_optimizer_step"):
        assert name in quantization.__all__
        assert getattr(quantization, name) is getattr(cache, name)


@pytest.mark.parametrize("grad_enabled", [False, True])
@pytest.mark.parametrize("weight_kind", ["plain", "parameter", "pre_quant", "post_quant"])
def test_group_gemm_weight_paths_and_backward_owner(monkeypatch, quant_backend, grad_enabled, weight_kind):
    x = torch.randn(5, 4, dtype=torch.bfloat16)
    payload = torch.randn(2, 4, 6, dtype=torch.bfloat16)
    weight = payload.reshape(8, 6)
    if weight_kind == "parameter":
        weight = torch.nn.Parameter(weight)
    elif weight_kind == "pre_quant":
        weight = weight.as_subclass(quant_backend.distributed.PreQuantWeight)
        weight._tensor = payload.reshape(8, 6)
    elif weight_kind == "post_quant":
        weight = weight.as_subclass(quant_backend.distributed.PostQuantWeight)
        weight.payload = payload.reshape(8, 6)
        weight.scale = torch.ones(2, 1, 6)

    quantize = Mock(side_effect=lambda tensor, **kwargs: (tensor.clone(), torch.ones_like(tensor)))
    dual_quantize = Mock(side_effect=lambda tensor, **kwargs: (tensor, tensor, tensor, tensor))
    gemm = Mock(return_value=torch.zeros(5, 6))
    monkeypatch.setattr(quant_ops, "dynamic_mx_quant", quantize)
    monkeypatch.setattr(quant_ops, "dynamic_mx_quant_with_dual_axis", dual_quantize)
    monkeypatch.setattr(quant_ops, "mx_grouped_matmul", gemm)
    config = SimpleNamespace(quant_format="E4M3", get_key_dtype=lambda key: torch.float8_e4m3fn)
    owner = torch.nn.Module()
    counts = torch.tensor([2, 3])
    output = mx_quant_group_gemm(x, weight, counts, config, grad_enabled, 1, owner, "gate_up_proj")
    assert output is gemm.return_value
    args = gemm.call_args.args
    assert args[1] is weight
    assert args[4].shape == (2, 4, 6)
    assert args[8] == weight.shape
    assert args[12] is counts
    assert args[13:] == (1, owner, "gate_up_proj")
    if weight_kind == "post_quant":
        assert args[6:8] == (None, None)
        assert quantize.call_count == 1
        dual_quantize.assert_not_called()
    elif grad_enabled:
        assert args[6].shape == (2, 6, 4)
        dual_quantize.assert_called_once()
    else:
        assert args[6].numel() == args[7].numel() == 0
        assert quantize.call_args.kwargs["axis"] == -2
        dual_quantize.assert_not_called()


def test_group_gemm_w4a8_preserves_scale_axes(monkeypatch, quant_backend):
    x = torch.randn(5, 64, dtype=torch.bfloat16)
    weight = torch.randn(2, 64, 128, dtype=torch.bfloat16)
    scale_axis_minus_one = torch.full((2, 64, 2, 2), 7, dtype=torch.uint8)
    scale_axis_minus_two = torch.full((2, 1, 128, 2), 3, dtype=torch.uint8)
    monkeypatch.setattr(quant_ops, "dynamic_mx_quant", lambda tensor, **kwargs: (tensor, torch.ones_like(tensor)))
    monkeypatch.setattr(
        quant_ops,
        "mx_to_block_mx_quant",
        lambda *args, **kwargs: (weight, scale_axis_minus_one, scale_axis_minus_two),
    )
    gemm = Mock()
    monkeypatch.setattr(quant_ops, "mx_grouped_matmul", gemm)
    config = SimpleNamespace(quant_format="W4A8", get_key_dtype=lambda key: torch.float8_e4m3fn)
    mx_quant_group_gemm(x, weight, torch.tensor([2, 5]), config)
    args = gemm.call_args.args
    assert args[5] is scale_axis_minus_two
    torch.testing.assert_close(args[7], scale_axis_minus_one.transpose(1, 2))


@pytest.mark.parametrize("post_quant", [False, True])
def test_npu_backward_resolves_live_weight_from_torchao(monkeypatch, quant_backend, post_quant):
    x = torch.empty(0, 4, dtype=torch.bfloat16)
    grad_output = torch.empty(0, 6, dtype=torch.bfloat16)
    payload = torch.randn(2, 4, 6, dtype=torch.bfloat16)
    scale = torch.randn(2, 4, 1)
    live_weight = SimpleNamespace(get_backward_pair=lambda: (payload, scale))
    resolve_weight = Mock(return_value=live_weight)
    monkeypatch.setattr(quant_backend.distributed, "resolve_live_post_quant_weight", resolve_weight)
    if not post_quant:
        monkeypatch.delitem(sys.modules, "torchao.distributed")
    gemm = Mock(return_value=[x])
    monkeypatch.setitem(
        sys.modules,
        "torch_npu",
        SimpleNamespace(
            npu_dynamic_mx_quant=lambda tensor, **kwargs: (tensor, torch.ones_like(tensor)),
            npu_grouped_matmul=gemm,
            float8_e8m0fnu=torch.uint8,
        ),
    )
    monkeypatch.setattr(registry, "register_op", lambda *args: lambda operator: operator)
    path = Path(__file__).resolve().parents[3] / "fsdp_turbo" / "ops" / "npu" / "mx_grouped_matmul.py"
    spec = importlib.util.spec_from_file_location("test_mx_grouped_matmul_npu", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    owner = torch.nn.Module()
    resident_weight = payload.transpose(1, 2).contiguous()
    resident_scale = scale.transpose(1, 2).contiguous()
    ctx = SimpleNamespace(
        saved_tensors=(x, torch.tensor([0, 0]), resident_weight, resident_scale),
        post_quant=post_quant,
        weight_ref=torch.empty_like(payload),
        weight_owner_ref=weakref.ref(owner),
        weight_attr="gate_up_proj",
        weight_2d_shape=payload.shape,
        grad_fp8_dtype=torch.float8_e4m3fn,
        input_dtype=x.dtype,
        group_list_type=0,
    )
    dx, dw, *_ = module.MxGroupedMatmul.backward(ctx, grad_output)
    assert dx is x
    torch.testing.assert_close(dw, torch.zeros_like(payload))
    torch.testing.assert_close(gemm.call_args.args[1][0], resident_weight)
    torch.testing.assert_close(gemm.call_args.kwargs["scale"][0], resident_scale)
    if post_quant:
        resolve_weight.assert_called_once_with(ctx.weight_ref, ctx.weight_owner_ref, ctx.weight_attr)
    else:
        resolve_weight.assert_not_called()
