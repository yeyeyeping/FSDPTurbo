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

"""Numerical parity tests for rms_norm_gated: triton vs eager and dispatch fallback."""

import pytest
import torch

from fsdp_turbo.ops.rms_norm_gated import rms_norm_gated
from fsdp_turbo.ops.rms_norm_gated.rms_norm_gated_eager import rms_norm_gated_eager
from fsdp_turbo.ops.rms_norm_gated.rms_norm_gated_triton import rms_norm_gated_triton
from fsdp_turbo.ops.registry import set_ops_backend_config
from fsdp_turbo.utils.device import set_accelerator_compatible

try:
    set_accelerator_compatible()
except RuntimeError:
    pass
_ACCELERATOR = torch.accelerator.current_accelerator()
pytestmark = pytest.mark.skipif(
    _ACCELERATOR is None or _ACCELERATOR.type != "npu",
    reason="rms_norm_gated triton tests require an NPU",
)

_TOLERANCES = {
    torch.float32: dict(rtol=1e-4, atol=1e-4),
    torch.float16: dict(rtol=1e-2, atol=1e-2),
    torch.bfloat16: dict(rtol=3e-2, atol=3e-2),
}


def _make_inputs(hidden_size=256, rows=64, dtype=torch.bfloat16):
    torch.manual_seed(42)
    hidden_states = torch.randn(rows, hidden_size, dtype=dtype, device=_ACCELERATOR.type)
    gate = torch.randn(rows, hidden_size, dtype=dtype, device=_ACCELERATOR.type)
    weight = torch.randn(hidden_size, dtype=dtype, device=_ACCELERATOR.type)
    return hidden_states, gate, weight


@pytest.mark.parametrize("activation", ["silu", "sigmoid"])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
def test_triton_matches_eager_forward_backward(activation, dtype):
    tolerance = _TOLERANCES[dtype]
    hidden_states, gate, weight = _make_inputs(dtype=dtype)
    inputs = (hidden_states, gate, weight)
    for tensor in inputs:
        tensor.requires_grad_(True)

    output = rms_norm_gated_triton(hidden_states, gate, weight, activation=activation)
    expected = rms_norm_gated_eager(hidden_states, gate, weight, activation=activation)
    torch.testing.assert_close(output, expected, **tolerance)

    grad = torch.randn_like(output)
    output.backward(grad)
    actual_grads = [tensor.grad.clone() for tensor in inputs]
    for tensor in inputs:
        tensor.grad = None
    expected.backward(grad)
    for actual, tensor in zip(actual_grads, inputs):
        torch.testing.assert_close(actual, tensor.grad, **tolerance)


@pytest.mark.parametrize("activation", ["silu", "sigmoid"])
def test_dispatch_uses_triton_for_supported_inputs(activation):
    set_ops_backend_config({})
    hidden_states, gate, weight = _make_inputs()
    output = rms_norm_gated(hidden_states, gate, weight, activation=activation)
    expected = rms_norm_gated_eager(hidden_states, gate, weight, activation=activation)
    torch.testing.assert_close(output, expected, **_TOLERANCES[torch.bfloat16])


def test_dispatch_falls_back_to_eager_beyond_kernel_capability():
    set_ops_backend_config({})
    # hidden_size 5120 exceeds the triton kernel's _MAX_BLOCK_N of 4096.
    hidden_states, gate, weight = _make_inputs(hidden_size=5120, dtype=torch.float32)
    output = rms_norm_gated(hidden_states, gate, weight)
    expected = rms_norm_gated_eager(hidden_states, gate, weight)
    torch.testing.assert_close(output, expected)
