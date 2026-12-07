# Copyright (c) 2026, Huawei Technologies Co., Ltd. All rights reserved.
"""mHC post eager numerics and CPU stand-ins for the TileKernels adapter.

These tests validate adapter/autograd contracts, not native kernel numerics.
"""

import sys
from types import ModuleType, SimpleNamespace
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


@pytest.fixture(name="tilelang_api")
def fixture_tilelang_api(monkeypatch):
    # Stub external APIs while exercising capability detection and caching.
    package = ModuleType("tilelang")
    package.__path__ = []
    package.disable_cache = Mock()
    ascend = ModuleType("tilelang.ascend")
    ascend.__path__ = []
    backend_module = ModuleType("tilelang.ascend.backend")
    backend = SimpleNamespace(name="tvm_ffi", supports_callee_allocated_outputs=True)
    other_backend = SimpleNamespace(name="other", supports_callee_allocated_outputs=True)
    backend_module.BACKEND = SimpleNamespace(execution_backends=[other_backend, backend])
    env_module = ModuleType("tilelang.env")
    env = SimpleNamespace(get_default_execution_backend=Mock(return_value="auto"))
    env_module.env = env
    package.ascend = ascend
    package.env = env_module
    ascend.backend = backend_module
    for name, module in (
        ("tilelang", package),
        ("tilelang.ascend", ascend),
        ("tilelang.ascend.backend", backend_module),
        ("tilelang.env", env_module),
    ):
        monkeypatch.setitem(sys.modules, name, module)
    return SimpleNamespace(
        package=package,
        backend_module=backend_module,
        backend=backend,
        other_backend=other_backend,
        env=env,
    )


@pytest.fixture(name="tilekernels_adapter")
def fixture_tilekernels_adapter(monkeypatch, tilelang_api):
    mhc_tilekernels._disable_callee_allocated_outputs.cache_clear()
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
    mhc_tilekernels._disable_callee_allocated_outputs.cache_clear()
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
    tilekernels_adapter, tilelang_api, monkeypatch, dtype, mix_dtype, noncontiguous
):
    adapter, kernels = tilekernels_adapter
    forward = kernels.mhc_post_fwd.side_effect

    def checked_forward(*args):
        tilelang_api.package.disable_cache.assert_called_once_with()
        assert tilelang_api.backend.supports_callee_allocated_outputs is False
        assert tilelang_api.other_backend.supports_callee_allocated_outputs is True
        return forward(*args)

    kernels.mhc_post_fwd.side_effect = checked_forward
    # Exercise the real adapter through dispatch using CPU storage for the kernels.
    monkeypatch.setitem(registry._BACKEND_REGISTRY["mhc_post"], "tilekernels", {"cpu": adapter.mhc_post})
    # Dispatch must use the input device even when the default accelerator differs.
    monkeypatch.setattr(torch.accelerator, "current_accelerator", lambda: torch.device("meta"))
    registry.set_ops_backend_config({"mhc_post": "tilekernels"})

    def call(h_out, residual, h_post, h_res):
        return registry.get_op("mhc_post")(h_out=h_out, residual=residual, h_post=h_post, h_res=h_res)

    inputs = _make_inputs(dtype=dtype, mix_dtype=mix_dtype, noncontiguous=noncontiguous)
    _assert_forward_and_gradients(call if noncontiguous else mhc_post, inputs)
    adapter._disable_callee_allocated_outputs()
    tilelang_api.env.get_default_execution_backend.assert_called_once_with()
    tilelang_api.package.disable_cache.assert_called_once_with()
    kernels.mhc_post_fwd.assert_called_once()
    kernels.mhc_post_bwd.assert_called_once()


def test_mhc_post_tilekernels_rejects_non_950_device(tilekernels_adapter, monkeypatch):
    adapter, kernels = tilekernels_adapter
    monkeypatch.setattr(torch.accelerator, "get_device_name", lambda device: "Ascend910B")
    with pytest.raises(ModuleNotFoundError, match="requires Ascend 950"):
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


@pytest.mark.parametrize("mode", ["cython", "already_disabled", "no_tvm_ffi"])
def test_mhc_workaround_preserves_unaffected_backends(tilekernels_adapter, tilelang_api, monkeypatch, mode):
    adapter, _ = tilekernels_adapter
    warning = Mock()
    monkeypatch.setattr(adapter, "log_warning_once", warning)
    if mode == "cython":
        tilelang_api.env.get_default_execution_backend.return_value = "cython"
    elif mode == "already_disabled":
        tilelang_api.backend.supports_callee_allocated_outputs = False
    else:
        tilelang_api.backend_module.BACKEND.execution_backends = [tilelang_api.other_backend]
    adapter._disable_callee_allocated_outputs()
    tilelang_api.package.disable_cache.assert_not_called()
    assert tilelang_api.other_backend.supports_callee_allocated_outputs is True
    assert tilelang_api.backend.supports_callee_allocated_outputs is (mode != "already_disabled")
    warning.assert_not_called()


@pytest.mark.parametrize(
    "owner,attribute",
    [
        ("package", "disable_cache"),
        ("backend_module", "BACKEND"),
        ("env", "get_default_execution_backend"),
        ("backend", "name"),
        ("backend", "supports_callee_allocated_outputs"),
    ],
)
def test_mhc_workaround_missing_api_warns_and_keeps_post_available(
    tilekernels_adapter, tilelang_api, monkeypatch, owner, attribute
):
    adapter, kernels = tilekernels_adapter
    warning = Mock()
    monkeypatch.setattr(adapter, "log_warning_once", warning)
    disable_cache = tilelang_api.package.disable_cache
    monkeypatch.delattr(getattr(tilelang_api, owner), attribute)
    _assert_forward_and_gradients(adapter.mhc_post, _make_inputs())
    adapter._disable_callee_allocated_outputs()
    warning.assert_called_once()
    assert warning.call_args.args[0] is adapter.logger
    assert "Skipping the TileKernels mHC post caller-owned-output workaround" in warning.call_args.args[1]
    assert "will continue" in warning.call_args.args[1]
    disable_cache.assert_not_called()
    assert tilelang_api.other_backend.supports_callee_allocated_outputs is True
    kernels.mhc_post_fwd.assert_called_once()
    kernels.mhc_post_bwd.assert_called_once()
