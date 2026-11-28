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
# Copyright (c) 2023 Habana Labs Ltd. an Intel Company.

from functools import lru_cache

import torch

from fsdp_turbo.ops.registry import register_op


_BLOCK_SIZE = 32


@lru_cache(maxsize=None)
def _fp4_lut(device: torch.device) -> torch.Tensor:
    levels = torch.tensor(
        [0, 0.5, 1, 1.5, 2, 3, 4, 6, 0, -0.5, -1, -1.5, -2, -3, -4, -6],
        dtype=torch.float16,
        device=device,
    )
    indices = torch.arange(256, device=device, dtype=torch.long)
    return torch.stack([levels[indices & 0x0F], levels[indices >> 4]], dim=-1)


@register_op("mx_to_block_mx_quant", "eager")
def mx_to_block_mx_quant_eager(
    weight_mxfp4: torch.Tensor,
    weight_mxscale_mxfp4: torch.Tensor,
    dst_type: torch.dtype | int,
    x_type: torch.dtype | int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Convert E2M1 to E4M3FN with 32x32 blocks and return both E8M0 layouts."""
    squeeze_batch = weight_mxfp4.ndim == 2
    packed = weight_mxfp4.unsqueeze(0) if squeeze_batch else weight_mxfp4
    batch, rows, packed_cols = packed.shape
    cols = packed_cols * 2
    row_tiles, col_tiles = rows // _BLOCK_SIZE, cols // _BLOCK_SIZE
    codes = packed.view(torch.uint8).long()
    values = _fp4_lut(codes.device)[codes].reshape(batch, rows, cols)

    # Use biased exponent bytes in FP32 so subtraction cannot wrap.
    exponents = weight_mxscale_mxfp4.view(torch.uint8).reshape(batch, row_tiles, _BLOCK_SIZE, col_tiles).float()
    block_exponents = (exponents.amax(dim=2) - 6).clamp(0, 255)
    exponent_diff = (exponents - block_exponents.unsqueeze(2)).reshape(batch, rows, col_tiles)
    factors = torch.exp2(exponent_diff).repeat_interleave(_BLOCK_SIZE, dim=-1)
    weight = (values * factors).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)

    scale = block_exponents.to(torch.uint8)
    row_scale = scale.repeat_interleave(_BLOCK_SIZE, dim=1).unflatten(-1, (col_tiles // 2, 2))
    col_scale = scale.unflatten(1, (row_tiles // 2, 2)).transpose(2, 3).repeat_interleave(_BLOCK_SIZE, dim=2)

    if squeeze_batch:
        return weight.squeeze(0), row_scale.squeeze(0), col_scale.squeeze(0)
    return weight, row_scale, col_scale
