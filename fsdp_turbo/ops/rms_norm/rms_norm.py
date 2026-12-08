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

from fsdp_turbo.ops.registry import dispatch_op
from . import rms_norm_ascendc, rms_norm_eager, rms_norm_tilekernels, rms_norm_transformer_engine  # noqa: F401


def rms_norm(x: torch.Tensor, weight: torch.Tensor, eps: float, use_eager: bool = False) -> torch.Tensor:
    """
    Root Mean Square Layer Normalization with configured implementation dispatch.

    Args:
        x: Input tensor
        weight: Scale parameter
        eps: Epsilon for numerical stability
        use_eager: Compatibility reference override for existing callers.
                   New callers should select the backend through ops.rms_norm.

    Returns:
        Normalized output tensor
    """
    if use_eager:
        return rms_norm_eager.rms_norm_eager(x, weight, eps)
    return dispatch_op("rms_norm", x, weight, eps)
