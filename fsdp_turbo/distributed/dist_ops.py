# Copyright 2022 Huawei Technologies Co., Ltd.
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
# Copyright (c) 2022, NVIDIA CORPORATION. All rights reserved.
import torch
from torch.distributed import ProcessGroup, Work


def gather_along_first_dim_expert_parallel(
    input_: torch.Tensor,
    group: ProcessGroup,
    async_op: bool = False,
) -> tuple[torch.Tensor, Work | None]:
    """Gather tensors and concatenate along the first dimension."""
    world_size = torch.distributed.get_world_size(group=group)
    if world_size == 1:
        return input_, None

    dim_size = list(input_.size())
    dim_size[0] = dim_size[0] * world_size

    output = torch.empty(dim_size, dtype=input_.dtype, device=input_.device)
    handle = torch.distributed.all_gather_into_tensor(output, input_.contiguous(), group=group, async_op=async_op)

    return output, handle
