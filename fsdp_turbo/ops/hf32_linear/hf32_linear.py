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
"""Backend-dispatched entry point for HF32 head projection."""

import torch

from fsdp_turbo.ops.registry import dispatch_op
from . import hf32_linear_ascendc, hf32_linear_eager  # noqa: F401


def hf32_linear(x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    """Project FP32 operands with HF32 on Ascend or FP32 in the eager fallback.

    Returns FP32 output regardless of operand storage dtype. Autocast is disabled
    for the projection; gradients flow back to both operands in their storage dtype.
    """
    return dispatch_op("hf32_linear", x, weight)
