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
import torch.distributed as dist
from torch.distributed._functional_collectives import all_gather_tensor_autograd

from fsdp_turbo.distributed.context_parallel.batch import load_balanced_chunk_ids


def kv_allgather(
    input_: torch.Tensor,
    process_group: dist.ProcessGroup,
    gather_dim: int = 2,
) -> torch.Tensor:
    """All-gather a tensor along ``gather_dim`` across ``process_group``.

    Each rank contributes its local shard and receives the concatenation of
    all shards.  Gradients are propagated across workers via
    ``all_gather_tensor_autograd``.

    Args:
        input_: Local tensor shard.
        process_group: Process group for the collective operation.
        gather_dim: Dimension along which to concatenate gathered shards.

    Returns:
        Tensor with all shards concatenated along ``gather_dim``.
    """
    world_size = dist.get_world_size(process_group)
    if world_size == 1:
        return input_

    return all_gather_tensor_autograd(input_.contiguous(), gather_dim=gather_dim, group=process_group)


def regroup_macro_blocks(tensor: torch.Tensor, seq_dim: int, ulysses_size: int, micro_len: int) -> torch.Tensor:
    """Turn the interleaved Ulysses gather order into two contiguous macro blocks.

    After an all-to-all/all-gather over ``U`` ranks, each rank's local
    ``[macro A micro || macro B micro]`` contributions arrive rank-major as
    ``[A_0, B_0, A_1, B_1, ...]``.  Viewing that sequence as
    ``[U, 2, micro_len]`` and swapping the first two axes yields
    ``[A_0, ..., A_(U-1), B_0, ..., B_(U-1)]``.
    """
    seq_dim %= tensor.dim()
    expected = 2 * ulysses_size * micro_len
    if tensor.size(seq_dim) != expected:
        raise ValueError(
            f"regroup_macro_blocks expects sequence length {expected} "
            f"(2 * {ulysses_size} * {micro_len}); got {tensor.size(seq_dim)}."
        )
    shape = tensor.shape
    view = tensor.reshape(shape[:seq_dim] + (ulysses_size, 2, micro_len) + shape[seq_dim + 1 :])
    view = view.transpose(seq_dim, seq_dim + 1)
    return view.reshape(shape[:seq_dim] + (expected,) + shape[seq_dim + 1 :])


def interleave_macro_blocks(tensor: torch.Tensor, seq_dim: int, ulysses_size: int, micro_len: int) -> torch.Tensor:
    """Inverse of :func:`regroup_macro_blocks` for the output all-to-all."""
    seq_dim %= tensor.dim()
    expected = 2 * ulysses_size * micro_len
    if tensor.size(seq_dim) != expected:
        raise ValueError(
            f"interleave_macro_blocks expects sequence length {expected} "
            f"(2 * {ulysses_size} * {micro_len}); got {tensor.size(seq_dim)}."
        )
    shape = tensor.shape
    view = tensor.reshape(shape[:seq_dim] + (2, ulysses_size, micro_len) + shape[seq_dim + 1 :])
    view = view.transpose(seq_dim, seq_dim + 1)
    return view.reshape(shape[:seq_dim] + (expected,) + shape[seq_dim + 1 :])


def gather_kv_axis_and_reorder(
    tensor: torch.Tensor,
    kv_group: dist.ProcessGroup,
    seq_dim: int,
    kv_size: int,
) -> torch.Tensor:
    """All-gather the KV axis and reorder the paired chunks to global order.

    Each rank contributes two chunks (``[A_k, B_k]``, total ``2s``).  The
    KV-axis all-gather therefore lays them out as
    ``[M_0, M_(2K-1), M_1, M_(2K-2), ...]``; ``load_balanced_chunk_ids``
    selects the global order ``[M_0, ..., M_(2K-1)]``.
    """
    seq_dim %= tensor.dim()
    local_seq = tensor.size(seq_dim)
    if local_seq % 2 != 0:
        raise ValueError(f"KV-AllGather expects an even local sequence length; got {local_seq}.")
    chunk_len = local_seq // 2
    gathered = kv_allgather(tensor, kv_group, gather_dim=seq_dim)
    shape = gathered.shape
    view = gathered.reshape(shape[:seq_dim] + (2 * kv_size, chunk_len) + shape[seq_dim + 1 :])
    ids = load_balanced_chunk_ids(kv_size, device=gathered.device)
    view = view.index_select(seq_dim, ids)
    return view.reshape(shape[:seq_dim] + (kv_size * local_seq,) + shape[seq_dim + 1 :])


__all__ = [
    "kv_allgather",
    "regroup_macro_blocks",
    "interleave_macro_blocks",
    "gather_kv_axis_and_reorder",
]


def get_kv_allgather_context():
    """Return ``(kv_allgather_group, kv_rank, kv_size)``; group is ``None`` when disabled."""
    from fsdp_turbo.distributed.parallel_state import get_parallel_state

    parallel_state = get_parallel_state()
    kv_size = parallel_state.get_kvallgather_group_size()
    if kv_size <= 1:
        return None, 0, 1
    return parallel_state.get_kvallgather_group(), parallel_state.get_kvallgather_rank(), kv_size


def get_flattened_cp_context():
    """Return ``(cp_group, cp_rank, cp_size)`` for the flattened kvallgather x ulysses mesh.

    The flattened ``cp`` group ranks are ordered kvallgather-major, so a
    contiguous split over it yields shards whose concatenation is in natural
    sequence order.
    """
    from fsdp_turbo.distributed.parallel_state import get_parallel_state

    parallel_state = get_parallel_state()
    cp_size = parallel_state.get_cp_group_size()
    if cp_size <= 1:
        return None, 0, 1
    return parallel_state.get_cp_group(), parallel_state.get_cp_rank(), cp_size
