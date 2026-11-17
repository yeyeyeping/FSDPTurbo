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
# Copyright (c) 2001-2004 Idiap Research Institute Ronan Collobert Samy Bengio Johnny Mariethoz.

from torch.distributed.fsdp._fully_shard._fsdp_param_group import FSDPCommContext


def copy_fsdp_comm_ctx(new_comm_ctx: FSDPCommContext, comm_ctx: FSDPCommContext) -> FSDPCommContext:
    """
    Copies critical stream and state attributes from one communication context to another.
    Used to initialize additional global communication contexts based on the root context.
    """

    new_comm_ctx.device_handle = comm_ctx.device_handle

    # Copy streams
    new_comm_ctx.all_gather_copy_in_stream = comm_ctx.all_gather_copy_in_stream
    new_comm_ctx.all_gather_stream = comm_ctx.all_gather_stream
    new_comm_ctx.reduce_scatter_stream = comm_ctx.reduce_scatter_stream
    new_comm_ctx.all_reduce_stream = comm_ctx.all_reduce_stream

    # Copy state placeholders
    new_comm_ctx.all_gather_state = comm_ctx.all_gather_state
    new_comm_ctx.reduce_scatter_state = comm_ctx.reduce_scatter_state
    new_comm_ctx.post_forward_order = comm_ctx.post_forward_order

    return new_comm_ctx
