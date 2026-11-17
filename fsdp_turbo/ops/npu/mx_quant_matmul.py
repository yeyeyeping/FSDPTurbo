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
from fsdp_turbo.ops.registry import register_op

try:
    import torch_npu
except ImportError:
    torch_npu = None


@register_op('mx_quant_matmul', 'npu')
def mx_quant_matmul_npu(
    input_tensor,
    weight,
    scale,
    pertoken_scale=None,
    output_dtype=None,
    scale_dtype=None,
    pertoken_scale_dtype=None,
    group_sizes=None,
):
    """FP8 (e4m3 data + e8m0 scales) quantized matmul on Ascend.

    Wraps ``torch_npu.npu_quant_matmul``: input_tensor [M, K] fp8, weight
    [K, N] fp8, scale [num_k_blocks, N] e8m0 bytes, pertoken_scale
    [M, num_k_blocks] e8m0 bytes, ``group_sizes`` per-block group sizes
    (default [1, 1, 32]).
    """
    if scale_dtype is None:
        scale_dtype = torch_npu.float8_e8m0fnu
    if pertoken_scale_dtype is None:
        pertoken_scale_dtype = torch_npu.float8_e8m0fnu
    return torch_npu.npu_quant_matmul(
        input_tensor,
        weight,
        scale,
        pertoken_scale=pertoken_scale,
        output_dtype=output_dtype,
        scale_dtype=scale_dtype,
        pertoken_scale_dtype=pertoken_scale_dtype,
        group_sizes=group_sizes,
    )


@register_op('w4a16_quant_matmul', 'npu')
def w4a16_quant_matmul_npu(
    x1,
    x2,
    scale,
    pertoken_scale=None,
    bias=None,
    scale_dtype=None,
    pertoken_scale_dtype=None,
    output_dtype=None,
    x1_dtype=None,
    x2_dtype=None,
    group_sizes=None,
):
    """Low-precision (W4A16) quantized matmul on Ascend.

    Wraps ``torch_npu.npu_quant_matmul`` with the W4A16 QAT recipe's argument
    set (``bias``, ``x1_dtype``/``x2_dtype`` float4, e8m0 scales).
    """
    if scale_dtype is None:
        scale_dtype = torch_npu.float8_e8m0fnu
    if pertoken_scale_dtype is None:
        pertoken_scale_dtype = torch_npu.float8_e8m0fnu
    if hasattr(torch, "float4_e2m1fn_x2") and x1_dtype == torch.float4_e2m1fn_x2:
        x1_dtype = torch_npu.float4_e2m1fn_x2
    if hasattr(torch, "float4_e2m1fn_x2") and x2_dtype == torch.float4_e2m1fn_x2:
        x2_dtype = torch_npu.float4_e2m1fn_x2

    return torch_npu.npu_quant_matmul(
        x1,
        x2,
        scale,
        pertoken_scale=pertoken_scale,
        bias=bias,
        scale_dtype=scale_dtype,
        pertoken_scale_dtype=pertoken_scale_dtype,
        output_dtype=output_dtype,
        x1_dtype=x1_dtype,
        x2_dtype=x2_dtype,
        group_sizes=group_sizes,
    )
