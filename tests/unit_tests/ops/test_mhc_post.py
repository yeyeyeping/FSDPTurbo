# Copyright (c) 2026, Huawei Technologies Co., Ltd. All rights reserved.
"""mHC post eager numerics and CPU stand-ins for the TileKernels adapter.

These tests validate adapter/autograd contracts, not native kernel numerics.
"""

import sys
from types import ModuleType
from unittest.mock import Mock

import pytest
import torch

from fsdp_turbo.ops import registry
from fsdp_turbo.ops.mhc import mhc_post, mhc_tilekernels


@pytest.fixture(autouse=True)
def reset_backend_config(monkeypatch):
    monkeypatch.setattr(registry, "_OPS_BACKEND_CONFIG", {})
    monkeypatch.setattr(registry, "_CALLABLE_CACHE", {})


def _reference_post(x, residual, post, comb):
    # Asymmetric coefficients distinguish input-stream and output-stream axes.
    mixed = torch.einsum("bsij,bsid->bsjd", comb.float(), residual.float())
    expanded = torch.einsum("bsj,bsd->bsjd", post.float(), x.float())
    return (mixed + expanded).to(x.dtype)


def _make_inputs(batch=2, seqlength=3, dtype=torch.float32, mix_dtype=torch.float32, noncontiguous=False):
    generator = torch.Generator().manual_seed(17)
    shapes = ((batch, seqlength, 8), (batch, seqlength, 4, 8), (batch, seqlength, 4), (batch, seqlength, 4, 4))
    inputs = []
    for shape, tensor_dtype in zip(shapes, (dtype, dtype, mix_dtype, mix_dtype)):
        storage_shape = (*shape[:-1], shape[-1] * 2) if noncontiguous else shape
        tensor = torch.randn(storage_shape, generator=generator).to(tensor_dtype)
        if noncontiguous:
            tensor = tensor[..., ::2]
        inputs.append(tensor.detach().requires_grad_(True))
    return tuple(inputs)


def _assert_forward_and_gradients(operator, inputs):
    reference_inputs = [tensor.detach().clone().requires_grad_(True) for tensor in inputs]
    expected = _reference_post(*reference_inputs)
    actual = operator(*inputs)
    assert actual.shape == expected.shape
    assert actual.dtype == expected.dtype
    # Nonuniform, strided upstream gradients exercise axis order and stride adaptation.
    generator = torch.Generator().manual_seed(29)
    grad_output = torch.randn((*expected.shape[:-1], expected.shape[-1] * 2), generator=generator).to(expected.dtype)[
        ..., ::2
    ]
    assert not grad_output.is_contiguous()
    actual_grads = torch.autograd.grad(actual, inputs, grad_output)
    expected_grads = torch.autograd.grad(expected, reference_inputs, grad_output)
    tolerance = 2e-2 if actual.dtype == torch.bfloat16 else 1e-5
    torch.testing.assert_close(actual, expected, rtol=tolerance, atol=tolerance)
    for actual_grad, expected_grad, tensor in zip(actual_grads, expected_grads, inputs, strict=True):
        assert actual_grad.shape == tensor.shape
        assert actual_grad.dtype == tensor.dtype
        torch.testing.assert_close(actual_grad, expected_grad, rtol=tolerance, atol=tolerance)


@pytest.mark.parametrize("batch,seqlength,dtype", [(1, 1, torch.float32), (2, 3, torch.bfloat16)])
def test_mhc_post_eager_forward_and_all_gradients(batch, seqlength, dtype):
    registry.set_ops_backend_config({"mhc_post": "eager"})
    _assert_forward_and_gradients(mhc_post, _make_inputs(batch, seqlength, dtype, noncontiguous=True))


@pytest.fixture(name="tilekernels_adapter")
def fixture_tilekernels_adapter(monkeypatch):
    mhc_tilekernels._validate_device.cache_clear()
    monkeypatch.setattr(torch.accelerator, "get_device_name", lambda device: "Ascend950", raising=False)

    def forward(x, residual, post, comb):
        assert all(tensor.is_contiguous() for tensor in (x, residual, post, comb))
        assert post.shape == (*x.shape[:2], 4, 1)
        assert post.dtype == comb.dtype == torch.float32
        return _reference_post(x, residual, post.squeeze(-1), comb)

    def backward(x, residual, post, comb, grad_output):
        assert grad_output.is_contiguous()
        grad = grad_output.float()
        # Analytic kernel stand-ins are checked against independent torch autograd.
        grad_x = (grad * post).sum(dim=-2)
        grad_residual = torch.einsum("bsij,bsjd->bsid", comb, grad)
        grad_post = (grad * x.float().unsqueeze(-2)).sum(dim=-1, keepdim=True)
        grad_comb = torch.einsum("bsid,bsjd->bsij", residual.float(), grad)
        return grad_x.to(x.dtype), grad_residual.to(residual.dtype), grad_post, grad_comb

    kernels = ModuleType("tile_kernels.mhc")
    kernels.mhc_post_fwd = Mock(side_effect=forward)
    kernels.mhc_post_bwd = Mock(side_effect=backward)
    package = ModuleType("tile_kernels")
    package.__path__ = []
    package.mhc = kernels
    monkeypatch.setitem(sys.modules, "tile_kernels", package)
    monkeypatch.setitem(sys.modules, "tile_kernels.mhc", kernels)
    yield mhc_tilekernels, kernels
    mhc_tilekernels._validate_device.cache_clear()


@pytest.mark.parametrize(
    "dtype,mix_dtype,noncontiguous",
    [
        (torch.float32, torch.float32, False),
        (torch.bfloat16, torch.float32, True),
        (torch.bfloat16, torch.bfloat16, True),
    ],
    ids=["fp32_contiguous", "bf16_strided", "bf16_mixes_strided"],
)
def test_mhc_post_tilekernels_forward_and_all_gradients(
    tilekernels_adapter, monkeypatch, dtype, mix_dtype, noncontiguous
):
    adapter, kernels = tilekernels_adapter
    # Exercise the real adapter through dispatch using CPU storage for the kernels.
    monkeypatch.setitem(registry._BACKEND_REGISTRY["mhc_post"], "tilekernels", {"cpu": adapter.mhc_post})
    # Dispatch must use the input device even when the default accelerator differs.
    monkeypatch.setattr(torch.accelerator, "current_accelerator", lambda: torch.device("meta"))
    registry.set_ops_backend_config({"mhc_post": "tilekernels"})

    def call(h_out, residual, h_post, h_res):
        return registry.get_op("mhc_post")(h_out=h_out, residual=residual, h_post=h_post, h_res=h_res)

    inputs = _make_inputs(dtype=dtype, mix_dtype=mix_dtype, noncontiguous=noncontiguous)
    _assert_forward_and_gradients(call if noncontiguous else mhc_post, inputs)
    kernels.mhc_post_fwd.assert_called_once()
    kernels.mhc_post_bwd.assert_called_once()


def test_mhc_post_tilekernels_rejects_non_950_device(tilekernels_adapter, monkeypatch):
    adapter, kernels = tilekernels_adapter
    monkeypatch.setattr(torch.accelerator, "get_device_name", lambda device: "Ascend910B")
    with pytest.raises(ValueError, match="requires Ascend 950"):
        adapter.mhc_post(*_make_inputs())
    kernels.mhc_post_fwd.assert_not_called()


def test_mhc_post_tilekernels_missing_dependency_reports_config_path(tilekernels_adapter, monkeypatch):
    adapter, kernels = tilekernels_adapter
    monkeypatch.setitem(sys.modules, "tile_kernels.mhc", None)
    with pytest.raises(ModuleNotFoundError, match=r"ops\.mhc_post") as error:
        adapter.mhc_post(*_make_inputs())
    assert isinstance(error.value.__cause__, ImportError)
    kernels.mhc_post_fwd.assert_not_called()


@pytest.mark.parametrize("phase", ["forward", "backward"])
def test_mhc_post_tilekernels_kernel_errors_propagate(tilekernels_adapter, phase):
    adapter, kernels = tilekernels_adapter
    kernel = kernels.mhc_post_fwd if phase == "forward" else kernels.mhc_post_bwd
    kernel.side_effect = RuntimeError("kernel execution failed")
    with pytest.raises(RuntimeError, match="kernel execution failed"):
        adapter.mhc_post(*_make_inputs()).sum().backward()
    kernel.assert_called_once()
