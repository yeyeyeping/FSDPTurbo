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

"""BF16 DeepGEMM adapter for grouped projection einsum contractions."""

from functools import lru_cache
from importlib import import_module
from types import ModuleType

import torch
from torch.autograd.function import FunctionCtx, once_differentiable

from fsdp_turbo.ops.registry import register_op
from .einsum_eager import einsum as _eager

_GROUPED_PROJECTION_EQUATION = "bsgd,grd->bsgr"


@lru_cache(maxsize=1)
def _get_deepgemm() -> ModuleType:
    try:
        backend = import_module('deep_gemm')
        _ = backend.einsum
        return backend
    except (ImportError, AttributeError) as error:
        raise ModuleNotFoundError("DeepGEMM einsum requires deep_gemm.einsum.") from error


class _DeepGemmEinsum(torch.autograd.Function):
    """Differentiate the grouped projection using three BF16 contractions."""

    @staticmethod
    def forward(ctx: FunctionCtx, inputs: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
        """Project flattened tokens and save operands for the first-order backward."""
        output = inputs.new_empty((inputs.shape[0], weight.shape[0], weight.shape[1]))
        _get_deepgemm().einsum('bhr,hdr->bhd', inputs, weight, output)
        ctx.save_for_backward(inputs, weight)
        return output

    @staticmethod
    @once_differentiable
    def backward(ctx: FunctionCtx, grad_output: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Return input and weight gradients without retaining cross-call buffers."""
        inputs, weight = ctx.saved_tensors
        grad_output = grad_output.contiguous()
        grad_inputs, grad_weight = torch.empty_like(inputs), torch.empty_like(weight)
        backend = _get_deepgemm()
        backend.einsum('bhd,hdr->bhr', grad_output, weight, grad_inputs)
        backend.einsum('bhd,bhr->hdr', grad_output, inputs, grad_weight)
        return grad_inputs, grad_weight


@register_op("einsum", "deepgemm", devices=("npu",))
def einsum(equation: str, *operands: torch.Tensor) -> torch.Tensor:
    """Run supported BF16 einsum and first-order gradients with private buffers.

    Materialize noncontiguous inputs and weights before saving them. Saved tensors
    follow ordinary autograd/FSDP lifetimes; no cross-call output or weight cache is
    kept. Higher-order differentiation is unsupported by the underlying kernels.
    Unsupported equations, non-BF16 operands and empty inputs use eager.
    Missing dependencies are handled by the registry before any kernel executes.
    """
    if equation != _GROUPED_PROJECTION_EQUATION or len(operands) != 2:
        return _eager(equation, *operands)
    inputs, weight = operands
    if inputs.ndim != 4 or weight.ndim != 3:
        return _eager(equation, *operands)
    if any(
        (
            inputs.shape[-2:] != (weight.shape[0], weight.shape[2]),
            inputs.dtype != torch.bfloat16,
            weight.dtype != torch.bfloat16,
            inputs.device != weight.device,
            not inputs.numel(),
            not weight.numel(),
        )
    ):
        return _eager(equation, *operands)
    if inputs.device.type != "npu":
        raise ValueError("DeepGEMM einsum requires BF16 NPU tensors")
    _get_deepgemm()
    batch, sequence, groups, features = inputs.shape
    projected = _DeepGemmEinsum.apply(
        inputs.reshape(batch * sequence, groups, features).contiguous(), weight.contiguous()
    )
    return projected.reshape(batch, sequence, groups, weight.shape[1])
