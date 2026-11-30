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

"""Pure-torch fused matmul, the fallback for every device."""

import torch

from fsdp_turbo.ops.registry import register_op


@register_op("fused_matmul", "eager")
def fused_matmul_eager(
    mat1: torch.Tensor, mat2: torch.Tensor, x3: torch.Tensor, *, alpha: float, beta: float
) -> torch.Tensor:
    """``beta * x3 + alpha * (mat1 @ mat2)`` for 2-D or batched 3-D operands."""
    if x3.ndim == 3:
        result = torch.bmm(mat1, mat2).mul_(alpha)
        if beta != 0:
            result.add_(x3, alpha=beta)
        return result
    return torch.addmm(x3, mat1, mat2, beta=beta, alpha=alpha)
