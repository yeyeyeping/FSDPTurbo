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
"""Model-agnostic context-parallel sequence sharding helpers."""

from collections.abc import Mapping, Sequence

import torch
import torch.distributed as dist

from .communication import load_balanced_split_forward_gather_backward, split_forward_gather_backward
from .sequence_partition import SequencePartitionPlan, pad_tensor_to_length
from .utils import cal_split_sizes


DEFAULT_SEQUENCE_PAD_VALUES = {
    "input_ids": 0,
    "attention_mask": 0,
    "mm_token_type_ids": 0,
}


def sequence_parallel_range(seq_len: int, group):
    """Return the contiguous sequence interval owned by the current rank."""
    world_size = dist.get_world_size(group)
    rank = dist.get_rank(group)
    sizes = cal_split_sizes(seq_len, world_size)
    start = sum(sizes[:rank])
    return start, start + sizes[rank]


def pad_tensor_to_multiple(
    tensor: torch.Tensor,
    multiple: int,
    dim: int,
    pad_value: float = 0,
) -> torch.Tensor:
    """Right-pad an axis to a multiple using the shared large-tensor-safe helper."""
    if multiple <= 1:
        return tensor
    padded_length = (tensor.size(dim) + multiple - 1) // multiple * multiple
    return pad_tensor_to_length(tensor, dim, padded_length, pad_value)


def pad_tensor_to_group(
    tensor: torch.Tensor,
    group: dist.ProcessGroup,
    dim: int,
    pad_value: float = 0,
) -> torch.Tensor:
    """Right-pad an axis to the group size without duplicating padding logic."""
    return pad_tensor_to_multiple(tensor, dist.get_world_size(group), dim, pad_value)


def split_tensor_to_group(tensor, group, dim: int = 1):
    """Return the current rank's contiguous shard from a divisible tensor."""
    dim %= tensor.dim()
    start, end = sequence_parallel_range(tensor.size(dim), group)
    shard = tensor.narrow(dim, start, end - start)
    if shard.is_contiguous():
        # A contiguous narrow (e.g. batch=1 split along the sequence dim) is
        # still a view that pins the complete tensor's storage -- ~15 GiB of
        # inputs_embeds per rank at 1M tokens with CP=16. Clone to release
        # the source; non-contiguous narrows keep the contiguous() copy path.
        return shard.clone()
    return shard.contiguous()


def load_balanced_chunk_ids(cp_size: int, device: torch.device | str | None = None) -> torch.Tensor:
    """Reorder ids for an all-gathered ``[2 * cp_size, chunk]`` KV buffer.

    With ``cp_size = P`` each rank contributes two chunks
    ``[C_r, C_(2P-1-r)]``.  The rank-major all-gather layout is therefore
    ``[C0, C_(2P-1), C1, C_(2P-2), ...]``; selecting with these ids returns
    the global order ``[C0, C1, ..., C_(2P-1)]``.
    """
    if isinstance(cp_size, bool) or not isinstance(cp_size, int) or cp_size < 1:
        raise ValueError(f"cp_size must be a positive integer; got {cp_size!r}.")
    ids = torch.empty(2 * cp_size, dtype=torch.long, device=device)
    ranks = torch.arange(cp_size, dtype=torch.long, device=device)
    ids[:cp_size] = 2 * ranks
    ids[cp_size:] = 2 * cp_size - 2 * ranks - 1
    return ids


def balanced_cp_indices(
    seq_len: int,
    kv_size: int,
    ulysses_size: int,
    kv_rank: int,
    ulysses_rank: int,
    device: torch.device | str | None = None,
) -> torch.Tensor:
    """Global token indices owned by a rank under the nested 2-D split.

    ``K`` macro chunks of length ``s = seq_len / (2K)`` are paired
    ``(k, 2K-1-k)``; inside each macro the ``U`` Ulysses ranks own contiguous
    micro chunks of length ``m = s / U``.  The returned order is
    ``[macro A micro, macro B micro]``, matching the local tensor layout.
    """
    if isinstance(kv_size, bool) or not isinstance(kv_size, int) or kv_size < 1:
        raise ValueError(f"kv_size must be a positive integer; got {kv_size!r}.")
    if isinstance(ulysses_size, bool) or not isinstance(ulysses_size, int) or ulysses_size < 1:
        raise ValueError(f"ulysses_size must be a positive integer; got {ulysses_size!r}.")
    if not 0 <= kv_rank < kv_size:
        raise ValueError(f"kv_rank must be in [0, {kv_size}); got {kv_rank}.")
    if not 0 <= ulysses_rank < ulysses_size:
        raise ValueError(f"ulysses_rank must be in [0, {ulysses_size}); got {ulysses_rank}.")

    divisor = 2 * kv_size * ulysses_size
    if seq_len % divisor != 0:
        raise ValueError(
            f"The sequence length ({seq_len}) must be divisible by 2 * kv_size * ulysses_size ({divisor})."
        )
    macro_len = seq_len // (2 * kv_size)
    micro_len = macro_len // ulysses_size
    first = kv_rank * macro_len + ulysses_rank * micro_len
    second = (2 * kv_size - 1 - kv_rank) * macro_len + ulysses_rank * micro_len
    offsets = torch.arange(micro_len, dtype=torch.long, device=device)
    return torch.cat((first + offsets, second + offsets))


def split_tensor_to_cp_group(
    tensor: torch.Tensor, group: dist.ProcessGroup, dim: int = 1, pad_value: int | float = 0
) -> torch.Tensor:
    """Split a complete tensor over the active CP topology.

    When KV-AllGather is enabled the nested balanced split is used (labels,
    positions and model inputs all need the same selection); otherwise the
    existing contiguous split is kept, including its padding behaviour.
    """
    from fsdp_turbo.distributed.parallel_state import get_parallel_state

    parallel_state = get_parallel_state()
    kv_size = parallel_state.get_kvallgather_group_size()
    if kv_size > 1:
        dim %= tensor.dim()
        ulysses_size = parallel_state.get_ulysses_group_size()
        index = balanced_cp_indices(
            tensor.size(dim),
            kv_size,
            ulysses_size,
            parallel_state.get_kvallgather_rank(),
            parallel_state.get_ulysses_rank(),
            device=tensor.device,
        )
        return tensor.index_select(dim, index)

    return split_tensor_to_group(pad_tensor_to_group(tensor, group, dim, pad_value), group, dim)


def split_sequence_batch_balanced(
    batch: dict[str, object],
    group: dist.ProcessGroup,
    split_dim: int = 1,
    pad_values: dict[str, int] | None = None,
    *,
    sequence_keys: tuple[str, ...] = ("input_ids", "attention_mask", "mm_token_type_ids"),
    build_position_ids: bool = False,
) -> dict[str, object]:
    """Split inputs with the nested balanced ``K x U`` KV-AllGather layout.

    Every rank receives the micro chunk ``u`` of macro chunks ``k`` and
    ``2K-1-k`` (local order ``[A || B]``).  Labels stay complete; the loss
    performs the global shift and uses :func:`split_tensor_to_cp_group` so the
    label layout matches the local logits.
    """
    from fsdp_turbo.distributed.parallel_state import get_parallel_state

    parallel_state = get_parallel_state()
    kv_size = parallel_state.get_kvallgather_group_size()
    ulysses_size = parallel_state.get_ulysses_group_size()
    if kv_size <= 1:
        raise ValueError("split_sequence_batch_balanced requires kv_allgather_parallel_size > 1.")

    batch = dict(batch)
    input_ids = batch["input_ids"]
    if build_position_ids and not isinstance(batch.get("position_ids"), torch.Tensor):
        seq_len = input_ids.size(split_dim)
        batch["position_ids"] = (
            torch.arange(seq_len, device=input_ids.device).unsqueeze(0).expand(input_ids.size(0), -1)
        )

    seq_len = input_ids.size(split_dim)
    index = balanced_cp_indices(
        seq_len,
        kv_size,
        ulysses_size,
        parallel_state.get_kvallgather_rank(),
        parallel_state.get_ulysses_rank(),
        device=input_ids.device,
    )
    for key in set(sequence_keys):
        value = batch.get(key)
        if not isinstance(value, torch.Tensor) or value.dim() <= split_dim:
            continue
        if value.size(split_dim) != seq_len:
            continue
        batch[key] = value.index_select(split_dim, index)

    position_ids = batch.get("position_ids")
    if isinstance(position_ids, torch.Tensor) and position_ids.size(-1) == seq_len:
        batch["position_ids"] = position_ids.index_select(-1, index)
    return batch


def split_sequence_batch(
    batch: Mapping[str, object],
    group: dist.ProcessGroup,
    split_dim: int = 1,
    pad_values: Mapping[str, float] | None = None,
    *,
    sequence_keys: Sequence[str] = ("input_ids", "attention_mask", "mm_token_type_ids"),
    build_position_ids: bool = False,
    zigzag: bool = False,
) -> dict[str, object]:
    """Pad and split model inputs once over the complete CP group.

    ``labels`` deliberately remain complete and unshifted. The CP-aware loss
    performs the global shift, padding and matching split exactly once.
    """
    batch = dict(batch)
    input_ids = batch["input_ids"]
    if build_position_ids and not isinstance(batch.get("position_ids"), torch.Tensor):
        seq_len = input_ids.size(split_dim)
        batch["position_ids"] = (
            torch.arange(seq_len, device=input_ids.device).unsqueeze(0).expand(input_ids.size(0), -1)
        )

    pad_values = DEFAULT_SEQUENCE_PAD_VALUES if pad_values is None else pad_values
    seq_len = input_ids.size(split_dim)
    partition = SequencePartitionPlan(seq_len, dist.get_world_size(group), dist.get_rank(group), zigzag)
    for key in set(sequence_keys):
        value = batch.get(key)
        if not isinstance(value, torch.Tensor) or value.dim() <= split_dim:
            continue
        if value.size(split_dim) != seq_len:
            continue
        batch[key] = partition.pad_and_shard_tensor(value, split_dim, pad_values.get(key, 0))

    position_ids = batch.get("position_ids")
    if isinstance(position_ids, torch.Tensor) and position_ids.size(-1) == seq_len:
        batch["position_ids"] = partition.pad_and_shard_tensor(position_ids, dim=-1)
    return batch


def shard_fused_sequence_inputs(
    *,
    inputs_embeds: torch.Tensor,
    position_ids: torch.Tensor,
    attention_mask: torch.Tensor | None,
    group: dist.ProcessGroup,
    zigzag: bool = False,
    gather_backward: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
    """Pad and shard fused multimodal inputs in contiguous or front/back order.

    ``gather_backward`` reconstructs complete embedding gradients with the
    existing CP split/gather scaling, including front/back layout restoration.
    """
    if inputs_embeds.dim() != 3:
        raise ValueError(
            f"Fused CP inputs_embeds must have shape [batch, sequence, hidden], got {tuple(inputs_embeds.shape)}."
        )
    if position_ids.dim() < 2 or position_ids.size(-1) != inputs_embeds.size(1):
        raise ValueError(
            "Fused CP position_ids must share the complete sequence length with "
            f"inputs_embeds; got position_ids={tuple(position_ids.shape)}, "
            f"inputs_embeds={tuple(inputs_embeds.shape)}."
        )
    if attention_mask is not None and (attention_mask.dim() != 2 or attention_mask.size(1) != inputs_embeds.size(1)):
        raise ValueError(
            "Post-fusion CP sharding supports only a [batch, sequence] attention_mask matching inputs_embeds."
        )

    world_size = dist.get_world_size(group)
    partition = SequencePartitionPlan(inputs_embeds.size(1), world_size, dist.get_rank(group), zigzag)
    if attention_mask is None and partition.padded_length != inputs_embeds.size(1):
        attention_mask = torch.ones(inputs_embeds.shape[:2], dtype=torch.bool, device=inputs_embeds.device)

    if gather_backward:
        inputs_embeds = pad_tensor_to_length(inputs_embeds, 1, partition.padded_length)
        if zigzag:
            inputs_embeds = load_balanced_split_forward_gather_backward(inputs_embeds, group, dim=1)
        else:
            split_sizes = cal_split_sizes(partition.padded_length, world_size)
            inputs_embeds = split_forward_gather_backward(inputs_embeds, group, dim=1, split_sizes=split_sizes)
    else:
        inputs_embeds = partition.pad_and_shard_tensor(inputs_embeds)
    position_ids = partition.pad_and_shard_tensor(position_ids, dim=-1)
    if attention_mask is not None:
        attention_mask = partition.pad_and_shard_tensor(attention_mask)
    return inputs_embeds, position_ids, attention_mask
