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
"""Autograd-capable Ulysses all-to-all communication."""

from typing import Optional

import torch
import torch.distributed as dist

from fsdp_turbo.distributed.context_parallel.communication import all_to_all


def ulysses_all_to_all(
    input_: torch.Tensor,
    process_group: dist.ProcessGroup,
    scatter_dim: int = 2,
    gather_dim: int = 1,
    gather_size: Optional[int] = None,
) -> torch.Tensor:
    """Scatter one dimension and gather another across the Ulysses group.

    The Ulysses exchange is a regular head/sequence all-to-all, so it reuses
    the shared autograd implementation: the shared path works on subgroup
    process groups and also covers unaligned scatter/gather sizes.
    """
    return all_to_all(
        input_,
        process_group,
        scatter_dim=scatter_dim,
        gather_dim=gather_dim,
        gather_size=gather_size,
    )


def get_ulysses_context():
    from fsdp_turbo.distributed.parallel_state import get_parallel_state

    parallel_state = get_parallel_state()
    ulysses_size = parallel_state.get_ulysses_group_size()
    if ulysses_size <= 1:
        return None, 0, 1
    return (
        parallel_state.get_ulysses_group(),
        parallel_state.get_ulysses_rank(),
        ulysses_size,
    )
