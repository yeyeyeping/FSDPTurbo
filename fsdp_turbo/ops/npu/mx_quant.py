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

try:
    import cann_ops_nn
except ImportError:
    cann_ops_nn = None


def get_hifloat8_dtype():
    """Return the NPU hifloat8 dtype, or None when torch_npu is unavailable."""
    if torch_npu is None:
        return None
    return torch_npu.hifloat8


def get_float4_dtype():
    """Return the NPU float4 e2m1 dtype, or None when torch_npu is unavailable."""
    if torch_npu is None:
        return None
    return torch_npu.float4_e2m1fn_x2


def get_e8m0_dtype():
    """Return the NPU e8m0 scale dtype, or None when torch_npu is unavailable."""
    if torch_npu is None:
        return None
    return torch_npu.float8_e8m0fnu


@register_op('dynamic_mx_quant', 'npu')
def dynamic_mx_quant_npu(x, axis=-1, dst_type=None, scale_alg=0, block_size=32, round_mode=None):
    """FP8 e4m3 + per-block shared-exponent quantization (MX format).

    Returns ``(data_fp8, mxscale)``: data_fp8 in float8_e4m3fn, mxscale as
    uint8 e8m0 bytes in interleaved pack [.., ceil(nb/2), 2].
    """
    kwargs = {
        "axis": axis,
        "dst_type": dst_type,
        "scale_alg": scale_alg,
        "block_size": block_size,
    }
    if round_mode is not None:
        kwargs["round_mode"] = round_mode

    if hasattr(torch, "float4_e2m1fn_x2") and dst_type == torch.float4_e2m1fn_x2:
        kwargs['dst_type'] = torch_npu.float4_e2m1fn_x2

    return torch_npu.npu_dynamic_mx_quant(x, **kwargs)


@register_op('dynamic_mx_quant_with_dual_axis', 'npu')
def dynamic_mx_quant_with_dual_axis_npu(tensor, dst_type=None):
    """Dual-axis (column + row) MX quantization: (col_data, col_scale, row_data, row_scale)."""
    return torch_npu.npu_dynamic_mx_quant_with_dual_axis(tensor, dst_type=dst_type)


@register_op('grouped_dynamic_mx_quant', 'npu')
def grouped_dynamic_mx_quant_npu(tensor, group_list, round_mode='rint', dst_type=None, blocksize=32):
    """Grouped dynamic MX quantization for MoE token groups."""
    return torch_npu.npu_grouped_dynamic_mx_quant(
        tensor,
        group_list,
        round_mode=round_mode,
        dst_type=dst_type,
        blocksize=blocksize,
    )


@register_op('swiglu', 'npu')
def swiglu_npu(x, dim=-1):
    """Fused SiGLU activation: silu(x[..., :D]) * x[..., D:] along ``dim``."""
    return torch_npu.npu_swiglu(x, dim=dim)


@register_op('mx_to_block_mx_quant', 'npu')
def mx_to_block_mx_quant_npu(weight_mxfp4, weight_mxscale_mxfp4, dst_type, x_type):
    weight_fwd, weight_scale_fwd, weight_scale_bwd = torch.ops.cann_ops_nn.mx_to_block_mx_quant(
        weight_mxfp4,
        weight_mxscale_mxfp4,
        dst_type=dst_type,
        x_type=x_type,
    )
    return weight_fwd, weight_scale_fwd, weight_scale_bwd
