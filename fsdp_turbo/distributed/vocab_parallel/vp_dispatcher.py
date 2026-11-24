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
"""Vocabulary-parallel embedding forward (all-to-all routing)."""

from typing import Callable, Optional

import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch.distributed.tensor import DTensor

from .vocab_sparse_grad import host_row_lookup
from .comm import alltoallv, alltoallv_with_gradient_divide_factor


def _local_tensor(tensor: torch.Tensor) -> torch.Tensor:
    while isinstance(tensor, DTensor):
        tensor = tensor.to_local()
    return tensor


def _exchange_counts(send_counts: torch.Tensor, group: Optional[dist.ProcessGroup]) -> torch.Tensor:
    if group is None or dist.get_world_size(group) == 1:
        return send_counts
    recv_counts = torch.empty_like(send_counts)
    dist.all_to_all_single(recv_counts, send_counts.contiguous(), group=group)
    return recv_counts


def vocab_parallel_embedding_forward(
    module: torch.nn.Embedding,
    input_ids: torch.Tensor,
    vp_group: Optional[dist.ProcessGroup],
) -> torch.Tensor:
    """Route embedding IDs to vocabulary owners and return results in input order."""
    return _prepare_lookup(module, input_ids, vp_group)()


def _prepare_lookup(
    module: torch.nn.Embedding,
    input_ids: torch.Tensor,
    vp_group: Optional[dist.ProcessGroup],
) -> Callable[[], torch.Tensor]:
    shape = input_ids.shape
    plan = getattr(module, "_vp_plan", None)
    inverse = None
    if plan is not None and plan.dedup:
        input_ids, inverse = torch.unique(input_ids.reshape(-1), sorted=True, return_inverse=True)

    def restore(rows: torch.Tensor) -> torch.Tensor:
        if inverse is not None:
            rows = _ExpandRows.apply(rows, inverse)
        return rows.view(*shape, module.embedding_dim)

    vp_size = 1 if vp_group is None else dist.get_world_size(vp_group)
    vp_rank = 0 if vp_group is None else dist.get_rank(vp_group)
    local_vocab_size = module._vp_vocab_end_index - module._vp_vocab_start_index
    flat_ids = input_ids.reshape(-1).long()
    owners = torch.div(flat_ids, local_vocab_size, rounding_mode="floor")

    # NPU integer argsort falls back to AI CPU. Owner ranks are exactly
    # representable in float32 within this bound; vocabulary IDs stay int64.
    # Ties may be reordered, but the inverse permutation restores input order.
    sort_keys = owners
    if owners.device.type == "npu" and vp_size <= 2**24:
        sort_keys = owners.to(torch.float32)
    permutation = torch.argsort(sort_keys)
    sorted_owners = owners[permutation]
    sorted_local_ids = flat_ids[permutation] - sorted_owners * local_vocab_size

    # NPU-safe owner histogram: bincount/histc/scatter_add_ fall back to AI
    # CPU for integer inputs (and the AICPU ScatterElements kernel fails);
    # an eq + sum reduction stays on AI cores.
    owner_ids = torch.arange(vp_size, device=owners.device)
    send_counts_tensor = (owners.unsqueeze(-1) == owner_ids).sum(dim=0).to(dtype=torch.int64)
    recv_counts_tensor = _exchange_counts(send_counts_tensor, vp_group)
    send_counts = send_counts_tensor.cpu().tolist()
    recv_counts = recv_counts_tensor.cpu().tolist()

    received_ids = alltoallv(sorted_local_ids, vp_group, send_counts, recv_counts)
    local_weight = _local_tensor(module.weight)

    local_padding_idx = None
    if module.padding_idx is not None:
        vocab_start = vp_rank * local_vocab_size
        if vocab_start <= module.padding_idx < vocab_start + local_vocab_size:
            local_padding_idx = module.padding_idx - vocab_start

    if plan is not None:
        local_embeddings = host_row_lookup(
            local_weight,
            received_ids,
            module.weight._vp_row_grad,
        )
    else:
        local_embeddings = F.embedding(
            received_ids,
            local_weight,
            padding_idx=local_padding_idx,
            max_norm=module.max_norm,
            norm_type=module.norm_type,
            scale_grad_by_freq=module.scale_grad_by_freq,
            sparse=module.sparse,
        )

    def finish() -> torch.Tensor:
        return restore(_return_rows(local_embeddings, module, vp_group, recv_counts, send_counts, permutation))

    if plan is not None and plan.prefetch and not plan.prefetch_split:
        result = finish()
        return lambda: result
    return finish


def _return_rows(local_embeddings, module, vp_group, recv_counts, send_counts, permutation):
    output_dtype = module._vp_output_dtype
    if output_dtype is not None and local_embeddings.dtype != output_dtype:
        local_embeddings = local_embeddings.to(dtype=output_dtype)
    sorted_embeddings = alltoallv_with_gradient_divide_factor(
        local_embeddings,
        vp_group,
        recv_counts,
        send_counts,
        gradient_divide_factor=module._vp_gradient_divide_factor,
    )

    # ``inverse[perm] = arange`` is mathematically ``argsort(perm)``. Integer
    # argsort (and index_put) fall back to AI CPU on NPU, so reuse the
    # float32-key trick whenever the index range is exactly representable.
    if permutation.device.type == "npu" and permutation.numel() < 2**24:
        inverse_permutation = torch.argsort(permutation.to(torch.float32))
    else:
        inverse_permutation = torch.empty_like(permutation)
        inverse_permutation[permutation] = torch.arange(permutation.numel(), device=permutation.device)
    return sorted_embeddings[inverse_permutation]


class _ExpandRows(torch.autograd.Function):
    @staticmethod
    def forward(ctx, rows, inverse):
        ctx.save_for_backward(inverse)
        ctx.shape = rows.shape
        return rows.index_select(0, inverse)

    @staticmethod
    def backward(ctx, grad_output):
        (inverse,) = ctx.saved_tensors
        merged = grad_output.new_zeros(ctx.shape, dtype=torch.float32)
        merged.index_add_(0, inverse, grad_output.float())
        return merged.to(grad_output.dtype), None
