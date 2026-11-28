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

from importlib import import_module

import torch

from fsdp_turbo.ops.registry import register_op


@register_op("mx_to_block_mx_quant", "ascendc", devices=("npu",))
def mx_to_block_mx_quant_ascendc(
    weight_mxfp4: torch.Tensor,
    weight_mxscale_mxfp4: torch.Tensor,
    dst_type: torch.dtype | int,
    x_type: torch.dtype | int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return block MXFP8 weights and both scale layouts using the CANN operator."""
    try:
        import_module("cann_ops_nn")
        operator = torch.ops.cann_ops_nn.mx_to_block_mx_quant
    except (ImportError, AttributeError) as error:
        raise ModuleNotFoundError("AscendC MX conversion requires cann_ops_nn.mx_to_block_mx_quant") from error

    return operator(weight_mxfp4, weight_mxscale_mxfp4, dst_type=dst_type, x_type=x_type)
