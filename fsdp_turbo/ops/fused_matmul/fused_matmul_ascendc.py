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

"""``cann_ops_nn`` fused matmul on Ascend 950."""

from functools import cache
from importlib import import_module
from types import ModuleType

import torch

from fsdp_turbo.ops.registry import register_op


@cache
def _cann_ops_nn() -> ModuleType | None:
    # Resolved on first call: this module is imported before the device is set.
    try:
        torch_npu = import_module("torch_npu")
        if not torch_npu.npu.get_device_name().startswith("Ascend950"):
            return None
        return import_module("cann_ops_nn")
    except (ImportError, AttributeError, TypeError, RuntimeError):
        return None


@register_op("fused_matmul", "ascendc", devices=("npu",))
def fused_matmul_ascendc(
    mat1: torch.Tensor, mat2: torch.Tensor, x3: torch.Tensor, *, alpha: float, beta: float
) -> torch.Tensor:
    """``beta * x3 + alpha * (mat1 @ mat2)``; the CANN op takes 3-D inputs only, so 2-D runs as a batch of 1."""
    impl = _cann_ops_nn()
    if impl is None:
        # The registry falls back to eager and caches that choice for this device.
        raise ModuleNotFoundError("fused_matmul ascendc requires cann_ops_nn on Ascend 950")
    mat1, mat2 = mat1.contiguous(), mat2.contiguous()
    if x3.ndim == 2:
        fused = impl.fused_matmul(
            mat1.unsqueeze(0), mat2.unsqueeze(0), x3=x3.unsqueeze(0), alpha=alpha, beta=beta, fused_op_type="add"
        )
        return fused.squeeze(0)
    return impl.fused_matmul(mat1, mat2, x3=x3, alpha=alpha, beta=beta, fused_op_type="add")
