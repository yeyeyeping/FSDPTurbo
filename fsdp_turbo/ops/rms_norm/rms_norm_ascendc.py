# Copyright 2025 Huawei Technologies Co., Ltd.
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
"""AscendC RMSNorm through the existing torch_npu interface."""

from importlib import import_module

import torch

from fsdp_turbo.ops.registry import register_op


@register_op("rms_norm", "ascendc", devices=("npu",))
def rms_norm_ascendc(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    """Use torch_npu RMSNorm without importing the vendor on portable devices."""
    try:
        operator = import_module("torch_npu").npu_rms_norm
    except (ImportError, AttributeError) as error:
        raise ModuleNotFoundError("AscendC RMSNorm requires torch_npu.npu_rms_norm") from error
    return operator(x, weight, epsilon=eps)[0]
