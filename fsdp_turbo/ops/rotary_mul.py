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

from fsdp_turbo.ops import dispatch_op


def rotary_mul(
    x: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    use_eager: bool = False,
) -> torch.Tensor:
    """Apply rotary position embedding multiply with automatic device dispatch.

    Computes ``x * cos + rotate_half(x) * sin`` using the fused NPU
    ``npu_rotary_mul`` op when available, or the PyTorch eager fallback
    otherwise.

    Args:
        x: Query or key tensor.
        cos: Cosine component of rotary embedding.
        sin: Sine component of rotary embedding.
        use_eager: If False, dispatch by ``x.device.type``. If True, use the CPU
            eager implementation.

    Returns:
        Rotated tensor.
    """
    device_type = 'cpu' if use_eager else x.device.type
    return dispatch_op('rotary_mul', x, cos, sin, device_type=device_type)
