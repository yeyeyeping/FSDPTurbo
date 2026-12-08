# Copyright 2026 Huawei Technologies Co., Ltd.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""CPU regression coverage for directory-based RMSNorm dispatch."""

import pytest
import torch

from fsdp_turbo.ops import registry
from fsdp_turbo.ops.rms_norm import rms_norm
from fsdp_turbo.ops.rms_norm import rms_norm_tilekernels as tilekernels_backend


@pytest.fixture(autouse=True)
def reset_backend_config(monkeypatch):
    monkeypatch.setattr(registry, "_OPS_BACKEND_CONFIG", {})
    monkeypatch.setattr(registry, "_CALLABLE_CACHE", {})


@pytest.mark.parametrize("backend", [None, "eager", "ascendc", "tilekernels"])
def test_cpu_forward_and_gradients_match_torch(backend):
    registry.set_ops_backend_config({"rms_norm": backend})
    generator = torch.Generator().manual_seed(17)
    inputs = [
        torch.randn(2, 3, 16, generator=generator)[..., ::2].requires_grad_(),
        torch.randn(8, generator=generator).requires_grad_(),
    ]
    reference_inputs = [value.detach().clone().requires_grad_() for value in inputs]
    actual = rms_norm(*inputs, eps=1e-6)
    expected = torch.nn.functional.rms_norm(reference_inputs[0], (8,), reference_inputs[1], eps=1e-6)
    gradient = torch.randn(actual.shape, generator=generator)
    actual_grads = torch.autograd.grad(actual, inputs, gradient)
    expected_grads = torch.autograd.grad(expected, reference_inputs, gradient)
    torch.testing.assert_close(actual, expected)
    for actual_grad, expected_grad in zip(actual_grads, expected_grads, strict=True):
        torch.testing.assert_close(actual_grad, expected_grad)


def test_use_eager_bypasses_configured_backend(monkeypatch):
    registry.set_ops_backend_config({"rms_norm": "tilekernels"})

    def unexpected_dispatch(*args, **kwargs):
        raise AssertionError("use_eager must bypass configured native backends")

    monkeypatch.setattr(registry, "_dispatch_with_fallback", unexpected_dispatch)
    inputs = torch.randn(2, 8)
    weight = torch.ones(8)
    actual = rms_norm(inputs, weight, 1e-6, use_eager=True)
    expected = torch.nn.functional.rms_norm(inputs, (8,), weight, eps=1e-6)
    torch.testing.assert_close(actual, expected)


@pytest.mark.parametrize(
    "input_dtype,weight_dtype",
    [
        (torch.bfloat16, torch.bfloat16),
        (torch.bfloat16, torch.float32),
        (torch.float32, torch.bfloat16),
        (torch.float32, torch.float32),
    ],
)
def test_tilekernels_adapter_preserves_activation_precision_and_parameter_gradients(
    monkeypatch, input_dtype, weight_dtype
):
    """Check casting and autograd with a CPU stand-in, not native kernel numerics."""
    generator = torch.Generator().manual_seed(23)
    inputs = torch.randn(2, 128, generator=generator).to(input_dtype).requires_grad_()
    weight = torch.randn(256, generator=generator).to(weight_dtype)[::2].detach().requires_grad_()
    original_weight = weight.detach().clone()
    reference_inputs = inputs.detach().clone().requires_grad_()
    reference_weight = weight.detach().clone().requires_grad_()

    def reference_kernel(kernel_inputs, kernel_weight, eps):
        assert kernel_inputs is inputs
        assert kernel_inputs.dtype == input_dtype
        assert kernel_weight.dtype == input_dtype
        assert kernel_weight.is_contiguous()
        return torch.nn.functional.rms_norm(kernel_inputs, (128,), kernel_weight, eps=eps)

    monkeypatch.setattr(tilekernels_backend, "_supports_tilekernels_rms_norm", lambda *args: True)
    monkeypatch.setattr(tilekernels_backend._TileKernelsRMSNorm, "apply", reference_kernel)
    actual = tilekernels_backend.rms_norm_tilekernels(inputs, weight, 1e-6)
    expected = torch.nn.functional.rms_norm(reference_inputs, (128,), reference_weight.to(input_dtype), eps=1e-6)
    gradient = torch.randn(actual.shape, generator=generator).to(input_dtype)
    actual_grads = torch.autograd.grad(actual, (inputs, weight), gradient)
    expected_grads = torch.autograd.grad(expected, (reference_inputs, reference_weight), gradient)
    assert actual.dtype == input_dtype
    assert weight.dtype == weight_dtype
    assert actual_grads[0].dtype == input_dtype
    assert actual_grads[1].dtype == weight_dtype
    torch.testing.assert_close(weight.detach(), original_weight, rtol=0, atol=0)
    torch.testing.assert_close(actual, expected)
    for actual_grad, expected_grad in zip(actual_grads, expected_grads, strict=True):
        torch.testing.assert_close(actual_grad, expected_grad)
