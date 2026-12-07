# Copyright (c) 2026, Huawei Technologies Co., Ltd. All rights reserved.
"""CPU contract tests for the router wrapper, reference and NPU adapter.

Torch stand-ins exercise the adapter without validating Ascend kernel numerics.
"""

import sys
from types import ModuleType
from unittest.mock import Mock

import pytest
import torch
import torch.nn.functional as F

from fsdp_turbo.ops import registry
from fsdp_turbo.ops.sqrtsoftplus_router import sqrtsoftplus_router
from fsdp_turbo.ops.sqrtsoftplus_router import sqrtsoftplus_router_tilekernels
from fsdp_turbo.ops.sqrtsoftplus_router.sqrtsoftplus_router_eager import sqrtsoftplus_router as router_eager


@pytest.fixture(autouse=True)
def reset_backend_config(monkeypatch):
    monkeypatch.setattr(registry, "_OPS_BACKEND_CONFIG", {})
    monkeypatch.setattr(registry, "_CALLABLE_CACHE", {})
    sqrtsoftplus_router_tilekernels._validate_device.cache_clear()
    yield
    sqrtsoftplus_router_tilekernels._validate_device.cache_clear()


def _make_inputs(experts=8, with_image_bias=False, noncontiguous=False, bias_dtype=torch.float32):
    generator = torch.Generator().manual_seed(17)
    stride = 2 if noncontiguous else 1
    logits = torch.randn(5, experts * stride, generator=generator)[:, ::stride].detach().requires_grad_()
    bias = torch.linspace(-0.75, 0.75, experts * stride, dtype=bias_dtype)[::stride].requires_grad_()
    bias_vl = bias.detach().flip(0).clone().requires_grad_() if with_image_bias else None
    image_mask = torch.tensor([False, True, False, True, True]).repeat_interleave(stride)[::stride]
    return logits, bias, bias_vl, image_mask if with_image_bias else None


def _gate_reference(logits, bias, topk, route_scale, bias_vl, image_mask):
    scores = F.softplus(logits).sqrt()
    selection_bias = bias if image_mask is None else torch.where(image_mask[:, None], bias_vl, bias)
    indices = (scores + selection_bias).topk(topk, dim=-1).indices
    selected = scores.gather(1, indices)
    return selected / (selected.sum(-1, keepdim=True) + 1e-20) * route_scale, indices


def _assert_forward_and_gradients(operator, inputs, topk=6, route_scale=2.5):
    logits, bias, bias_vl, image_mask = inputs
    reference_logits = logits.detach().clone().requires_grad_()
    expected, expected_indices = _gate_reference(reference_logits, bias, topk, route_scale, bias_vl, image_mask)
    actual, indices = operator(logits, bias, topk, route_scale, bias_vl, image_mask)
    assert actual.dtype == torch.float32
    assert indices.dtype == torch.int64
    assert not indices.requires_grad and indices.grad_fn is None
    torch.testing.assert_close(indices, expected_indices, rtol=0, atol=0)
    torch.testing.assert_close(actual, expected)
    torch.testing.assert_close(actual.sum(-1), torch.full((logits.shape[0],), route_scale))
    generator = torch.Generator().manual_seed(29)
    grad_weights = torch.randn(logits.shape[0], topk * 2, generator=generator)[:, ::2]
    assert not grad_weights.is_contiguous()
    differentiable_inputs = (logits, bias) if bias_vl is None else (logits, bias, bias_vl)
    gradients = torch.autograd.grad(actual, differentiable_inputs, grad_weights, allow_unused=True)
    expected_gradient = torch.autograd.grad(expected, reference_logits, grad_weights)[0]
    torch.testing.assert_close(gradients[0], expected_gradient, rtol=1e-5, atol=1e-6)
    assert all(gradient is None for gradient in gradients[1:])
    assert torch.count_nonzero(gradients[0]) > 0


@pytest.mark.parametrize(
    "experts,topk,with_image_bias,route_scale",
    [(8, 2, False, 1.0), (40, 40, True, 2.5)],
)
def test_router_cpu_matches_gate_forward_and_gradient(experts, topk, with_image_bias, route_scale):
    _assert_forward_and_gradients(
        sqrtsoftplus_router,
        _make_inputs(experts, with_image_bias, noncontiguous=True),
        topk,
        route_scale,
    )


@pytest.mark.parametrize(
    "shape,dtype",
    [((8,), torch.float32), ((2, 8), torch.bfloat16)],
)
def test_router_rejects_invalid_logits(shape, dtype):
    with pytest.raises(ValueError, match="requires FP32 logits shaped"):
        sqrtsoftplus_router(torch.zeros(shape, dtype=dtype), torch.zeros(8), 2, 1.0)


@pytest.mark.parametrize("experts,topk", [(8, 1), (8, 9)])
def test_router_rejects_invalid_topk(experts, topk):
    with pytest.raises(ValueError, match="1 < topk <= num_experts"):
        sqrtsoftplus_router(torch.zeros(2, experts), torch.zeros(experts), topk, 1.0)


@pytest.mark.parametrize("missing", ["bias_vl", "image_mask"])
def test_router_requires_paired_image_inputs(missing):
    logits, bias, bias_vl, image_mask = _make_inputs(with_image_bias=True)
    with pytest.raises(ValueError, match="bias_vl and image_mask together"):
        sqrtsoftplus_router(
            logits,
            bias,
            6,
            1.0,
            None if missing == "bias_vl" else bias_vl,
            None if missing == "image_mask" else image_mask,
        )


@pytest.mark.parametrize("other_device_input", ["bias", "bias_vl", "image_mask"])
def test_router_rejects_mixed_devices(other_device_input):
    logits, bias, bias_vl, image_mask = _make_inputs(with_image_bias=True)
    inputs = dict(bias=bias, bias_vl=bias_vl, image_mask=image_mask)
    inputs[other_device_input] = inputs[other_device_input].to("meta")
    with pytest.raises(ValueError, match="inputs must be on the same device"):
        sqrtsoftplus_router(logits, topk=6, route_scale=1.0, **inputs)


@pytest.fixture(name="npu_adapter")
def fixture_npu_adapter(monkeypatch):
    adapter = sqrtsoftplus_router_tilekernels
    monkeypatch.setattr(torch.accelerator, "get_device_name", lambda device: "Ascend950", raising=False)

    def forward(
        logits,
        *,
        num_topk,
        routed_scaling_factor,
        bias,
        image_bias,
        image_token_mask,
        scores,
        **options,
    ):
        assert logits.is_contiguous() and bias.is_contiguous()
        assert bias.dtype == torch.float32 and not bias.requires_grad
        if image_bias is not None:
            assert image_bias.is_contiguous() and image_token_mask.is_contiguous()
            assert image_bias.dtype == torch.float32 and not image_bias.requires_grad
        assert options == dict(use_shared_as_routed=False, num_shared_experts=0, ep_rank=0, scoring_func="sqrtsoftplus")
        if scores is not None:
            scores.copy_(F.softplus(logits).sqrt())
        weights, indices = router_eager(logits, bias, num_topk, routed_scaling_factor, image_bias, image_token_mask)
        return indices, weights

    def backward(scores, indices, weights, grad_weights, *, routed_scaling_factor, scoring_func):
        assert grad_weights.is_contiguous()
        assert scoring_func == "sqrtsoftplus"
        # Differentiate normalization and sqrt(softplus), then scatter to experts.
        selected = scores.gather(1, indices)
        denominator = selected.sum(-1, keepdim=True) + 1e-20
        normalized = weights / routed_scaling_factor
        grad_selected = (
            routed_scaling_factor / denominator * (grad_weights - (grad_weights * normalized).sum(-1, keepdim=True))
        )
        derivative = -torch.expm1(-selected.square()) / (2 * selected)
        return torch.zeros_like(scores).scatter_(1, indices, grad_selected * derivative)

    kernels = ModuleType("tile_kernels.moe")
    kernels.moe_topk_gate_forward = Mock(side_effect=forward)
    kernels.moe_topk_gate_backward = Mock(side_effect=backward)
    package = ModuleType("tile_kernels")
    package.__path__ = []
    package.moe = kernels
    monkeypatch.setitem(sys.modules, "tile_kernels", package)
    monkeypatch.setitem(sys.modules, "tile_kernels.moe", kernels)
    return adapter, kernels


@pytest.mark.parametrize(
    "with_image_bias,noncontiguous,bias_dtype,topk",
    [(False, False, torch.float32, 6), (True, True, torch.bfloat16, 32)],
)
def test_router_adapter_forward_and_backward(
    npu_adapter, monkeypatch, with_image_bias, noncontiguous, bias_dtype, topk
):
    adapter, kernels = npu_adapter
    monkeypatch.setitem(
        registry._BACKEND_REGISTRY["sqrtsoftplus_router"], "tilekernels", {"cpu": adapter.sqrtsoftplus_router}
    )
    monkeypatch.setattr(torch.accelerator, "current_accelerator", lambda: torch.device("meta"))
    registry.set_ops_backend_config({"sqrtsoftplus_router": "tilekernels"})
    inputs = _make_inputs(40, with_image_bias, noncontiguous, bias_dtype)
    _assert_forward_and_gradients(sqrtsoftplus_router, inputs, topk=topk)
    kernels.moe_topk_gate_forward.assert_called_once()
    kernels.moe_topk_gate_backward.assert_called_once()
    scores = kernels.moe_topk_gate_forward.call_args.kwargs["scores"]
    backward_scores, indices, weights, _ = kernels.moe_topk_gate_backward.call_args.args
    assert backward_scores is scores
    torch.testing.assert_close(scores, F.softplus(inputs[0]).sqrt())
    assert indices.shape == weights.shape == (5, topk)
    assert kernels.moe_topk_gate_backward.call_args.kwargs["routed_scaling_factor"] == 2.5


@pytest.mark.parametrize("grad_enabled,requires_grad", [(False, True), (True, False)])
def test_router_adapter_without_logits_backward(npu_adapter, grad_enabled, requires_grad):
    adapter, kernels = npu_adapter
    logits, bias, bias_vl, image_mask = _make_inputs(with_image_bias=True)
    logits.requires_grad_(requires_grad)
    with torch.set_grad_enabled(grad_enabled):
        weights, indices = adapter.sqrtsoftplus_router(logits, bias, 6, 2.5, bias_vl, image_mask)
    assert kernels.moe_topk_gate_forward.call_args.kwargs["scores"] is None
    assert not weights.requires_grad and weights.grad_fn is None
    assert not indices.requires_grad and indices.grad_fn is None
    kernels.moe_topk_gate_forward.assert_called_once()
    kernels.moe_topk_gate_backward.assert_not_called()


def test_router_rejects_non_950_device(npu_adapter, monkeypatch):
    adapter, kernels = npu_adapter
    monkeypatch.setattr(torch.accelerator, "get_device_name", lambda device: "Ascend910B")
    logits, bias, bias_vl, image_mask = _make_inputs()
    with pytest.raises(ModuleNotFoundError, match="requires Ascend 950"):
        adapter.sqrtsoftplus_router(logits, bias, 6, 2.5, bias_vl, image_mask)
    kernels.moe_topk_gate_forward.assert_not_called()


def test_router_missing_dependency_reports_config_path(npu_adapter, monkeypatch):
    adapter, _ = npu_adapter
    monkeypatch.setitem(sys.modules, "tile_kernels.moe", None)
    logits, bias, bias_vl, image_mask = _make_inputs()
    with pytest.raises(ModuleNotFoundError, match=r"ops\.sqrtsoftplus_router") as error:
        adapter.sqrtsoftplus_router(logits, bias, 6, 2.5, bias_vl, image_mask)
    assert isinstance(error.value.__cause__, ImportError)


@pytest.mark.parametrize("missing_kernel", ["moe_topk_gate_forward", "moe_topk_gate_backward"])
def test_router_missing_kernel_falls_back_before_forward(npu_adapter, monkeypatch, missing_kernel):
    adapter, kernels = npu_adapter
    monkeypatch.delattr(kernels, missing_kernel)
    monkeypatch.setitem(
        registry._BACKEND_REGISTRY["sqrtsoftplus_router"], "tilekernels", {"cpu": adapter.sqrtsoftplus_router}
    )
    registry.set_ops_backend_config({"sqrtsoftplus_router": "tilekernels"})
    registry.set_ops_backend_config(
        {
            "sqrtsoftplus_router": "tilekernels",
            "config": {"enable_fallback": ["sqrtsoftplus_router"]},
        }
    )
    _assert_forward_and_gradients(sqrtsoftplus_router, _make_inputs())
    if missing_kernel == "moe_topk_gate_backward":
        kernels.moe_topk_gate_forward.assert_not_called()


@pytest.mark.parametrize("phase", ["forward", "backward"])
def test_router_kernel_errors_propagate(npu_adapter, monkeypatch, phase):
    adapter, kernels = npu_adapter
    monkeypatch.setitem(
        registry._BACKEND_REGISTRY["sqrtsoftplus_router"], "tilekernels", {"cpu": adapter.sqrtsoftplus_router}
    )
    registry.set_ops_backend_config({"sqrtsoftplus_router": "tilekernels"})
    kernel = kernels.moe_topk_gate_forward if phase == "forward" else kernels.moe_topk_gate_backward
    kernel.side_effect = RuntimeError("kernel execution failed")
    with pytest.raises(RuntimeError, match="kernel execution failed"):
        logits, bias, bias_vl, image_mask = _make_inputs()
        sqrtsoftplus_router(logits, bias, 6, 2.5, bias_vl, image_mask)[0].sum().backward()
    kernel.assert_called_once()


def test_router_tilekernels_rejects_topk_above_kernel_limit(npu_adapter):
    adapter, kernels = npu_adapter
    logits, bias, bias_vl, image_mask = _make_inputs(experts=40)
    with pytest.raises(ValueError, match="topk <= 32"):
        adapter.sqrtsoftplus_router(logits, bias, 33, 1.0, bias_vl, image_mask)
    kernels.moe_topk_gate_forward.assert_not_called()
