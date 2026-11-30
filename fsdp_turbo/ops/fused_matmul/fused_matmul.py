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

"""Semantic fused matmul interface; native dependencies are loaded by implementations."""

import torch

from fsdp_turbo.ops.registry import dispatch_op

from . import fused_matmul_ascendc, fused_matmul_eager  # noqa: F401


def fused_matmul(
    mat1: torch.Tensor, mat2: torch.Tensor, x3: torch.Tensor, *, alpha: float, beta: float
) -> torch.Tensor:
    """Return ``beta * x3 + alpha * (mat1 @ mat2)`` for 2-D or batched 3-D operands.

    The result is a new tensor with ``x3``'s shape and dtype. Backend selection
    reads ``ops.fused_matmul`` via the registry and falls back to eager when the
    accelerated implementation is unavailable on the current device.
    """
    return dispatch_op("fused_matmul", mat1, mat2, x3, alpha=alpha, beta=beta)
