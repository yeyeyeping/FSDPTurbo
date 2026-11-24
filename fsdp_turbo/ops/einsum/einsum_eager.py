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

"""Differentiable torch reference for Einstein summation."""

import torch

from fsdp_turbo.ops.registry import register_op


@register_op("einsum", "eager")
def einsum(equation: str, *operands: torch.Tensor) -> torch.Tensor:
    """Apply Einstein summation with native PyTorch autograd."""
    return torch.einsum(equation, *operands)
