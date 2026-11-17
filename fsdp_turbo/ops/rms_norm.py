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
import torch

from fsdp_turbo.ops import dispatch_op


def rms_norm(x: torch.Tensor, weight: torch.Tensor, eps: float, use_eager: bool = False) -> torch.Tensor:
    """
    Root Mean Square Layer Normalization with automatic device dispatch.

    Args:
        x: Input tensor
        weight: Scale parameter
        eps: Epsilon for numerical stability
        use_eager: If False, use fused (optimized) implementation for current device.
                   If True, use CPU implementation.

    Returns:
        Normalized output tensor
    """
    device_type = 'cpu' if use_eager else x.device.type
    return dispatch_op('rms_norm', x, weight, eps, device_type=device_type)
