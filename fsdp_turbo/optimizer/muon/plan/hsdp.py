# Copyright (c) 2026, Huawei Technologies Co., Ltd. All rights reserved.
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

"""HSDP for Muon: the replica group, and which replica owns each parameter's momentum."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Optional

import torch
import torch.distributed as dist

from ...common.state_residency import DTensor, Replicate
from ..comm import rank_and_world
from ..param_group.base import newton_schulz_flops
from .planner import LptItem, assign_owners, extract_layer_id


def _replicate_group(tensor: DTensor) -> Optional[dist.ProcessGroup]:
    """The group of the first Replicate mesh dim with size > 1, if any."""
    mesh = tensor.device_mesh
    for mesh_dim, placement in enumerate(tensor.placements):
        if isinstance(placement, Replicate) and int(mesh.size(mesh_dim)) > 1:
            return mesh.get_group(mesh_dim)
    return None


def _split_replica_group(group: dist.ProcessGroup, hsdp_replica_count: Optional[int]) -> dist.ProcessGroup:
    """Keep broadcast inside subgroups of size ``hsdp_replica_count``; a no-op when the group already fits."""
    if hsdp_replica_count is None:
        return group
    if not isinstance(hsdp_replica_count, int) or hsdp_replica_count <= 0:
        raise ValueError(f"hsdp_replica_count must be a positive int, got {hsdp_replica_count!r}")
    size = group.size()
    if size <= hsdp_replica_count:
        return group
    if size % hsdp_replica_count != 0:
        raise ValueError(f"hsdp_replica_count {hsdp_replica_count} must evenly divide replicate group size {size}")
    parent_ranks = tuple(dist.get_process_group_ranks(group))
    device = torch.accelerator.current_device()
    payload = torch.tensor(parent_ranks, dtype=torch.long, device=device)
    gathered = [torch.empty_like(payload) for _ in range(dist.get_world_size())]
    dist.all_gather(gathered, payload)
    unique_parents = sorted({tuple(int(x) for x in row.tolist()) for row in gathered})
    global_rank = dist.get_rank()
    local_group: Optional[dist.ProcessGroup] = None
    for ranks in unique_parents:
        for sub_index in range(len(ranks) // hsdp_replica_count):
            sub_ranks = list(ranks[sub_index * hsdp_replica_count : (sub_index + 1) * hsdp_replica_count])
            sub_group = dist.new_group(sub_ranks)
            if ranks == parent_ranks and global_rank in sub_ranks:
                local_group = sub_group
    if local_group is None:
        raise RuntimeError(f"rank {global_rank} missing from replica sub-groups {parent_ranks}")
    return local_group


def find_replica_group(
    params: Sequence[torch.nn.Parameter],
    *,
    enable_hsdp: bool = True,
    hsdp_replica_count: Optional[int] = None,
) -> Optional[dist.ProcessGroup]:
    """The HSDP broadcast group: the first DTensor's replicate mesh dim, split to ``hsdp_replica_count``.

    ``None`` without HSDP, including a split into single replicas. Splitting
    creates process groups collectively, so every rank must call this in the
    same order.
    """
    if not enable_hsdp:
        return None
    group = next(
        (group for group in (_replicate_group(p) for p in params if isinstance(p, DTensor)) if group is not None),
        None,
    )
    if group is None:
        return None
    group = _split_replica_group(group, hsdp_replica_count)
    return group if group.size() > 1 else None


def assign_replica_coords(
    params: Sequence[torch.nn.Parameter],
    replica_group: Optional[dist.ProcessGroup],
    *,
    names: Mapping[int, str],
    ns_steps: int,
) -> dict[int, int]:
    """The replica coordinate that keeps each parameter's momentum and runs its Newton-Schulz.

    LPT over whole parameters, assigned once per optimizer and never per
    active set, since momentum lives only on its owner. ``params`` must be in
    a rank-shared order. Without HSDP the map is empty: every parameter is
    coordinate 0.
    """
    _, size = rank_and_world(replica_group)
    if size <= 1:
        return {}
    items: list[LptItem] = []
    for param in params:
        name = names[id(param)]
        numel = max(1, int(param.numel()))
        if param.ndim < 2:
            cost = numel
        else:
            rows = int(param.shape[0])
            cost = newton_schulz_flops(rows, numel // max(1, rows), ns_steps)
        items.append((name, extract_layer_id(name), int(param.numel()), cost))
    return {id(param): owner for param, owner in zip(params, assign_owners(items, size))}
