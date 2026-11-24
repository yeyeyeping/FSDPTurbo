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

"""Einstein summation with an optional DeepGEMM backend."""

import torch

from fsdp_turbo.ops.registry import dispatch_op
from . import einsum_deepgemm, einsum_eager  # noqa: F401


def einsum(equation: str, *operands: torch.Tensor) -> torch.Tensor:
    """Sum products of tensor elements according to an Einstein summation equation.

    The interface matches ``torch.einsum(equation, *operands)``. Backend selection
    uses ``ops.einsum``. DeepGEMM accelerates the BF16 NPU grouped projection
    equation and supports first-order gradients; other equations use eager.

    Args:
        equation: Einstein summation equation.
        *operands: Input tensors.

    Returns:
        Tensor computed from the equation and operands.
    """
    return dispatch_op("einsum", equation, *operands)
