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

import torch

from fsdp_turbo.ops.registry import dispatch_op

from . import mx_to_block_mx_quant_ascendc, mx_to_block_mx_quant_eager  # noqa: F401


def mx_to_block_mx_quant(
    weight_mxfp4: torch.Tensor,
    weight_mxscale_mxfp4: torch.Tensor,
    dst_type: torch.dtype | int,
    x_type: torch.dtype | int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Rescale packed MXFP4 weights to block MXFP8 on the input device.

    The inputs are 2D weights or a 3D batch and their packed E8M0 scales.
    ``dst_type`` and ``x_type`` specify the output and input formats.
    Returns the quantized weights followed by the scales for axes -1 and -2.
    """
    return dispatch_op("mx_to_block_mx_quant", weight_mxfp4, weight_mxscale_mxfp4, dst_type, x_type)
