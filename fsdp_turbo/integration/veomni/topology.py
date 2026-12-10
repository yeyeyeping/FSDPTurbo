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
"""Translate VeOmni's FSDP module and DeviceMesh layout into FSDPTurbo specs."""

import torch.distributed._composable_state as composable_state
from torch import nn

from fsdp_turbo.distributed.fully_shard_parallel.prefetch import PrefetchGroupSpec


def resolve_ep_fsdp_mesh(parallel_state: object) -> object | None:
    """Resolve the 1D EP-FSDP shard mesh from VeOmni's ``ParallelState``.

    VeOmni stores a 2D ``("ep_fsdp", "ep")`` mesh under
    ``extra_parallel_fsdp_device_mesh["ep"]`` and slices off the trailing
    ``"ep"`` dimension when wrapping expert FSDP units. Mirror that slice so
    expert unit meshes match reliably.
    """
    if not getattr(parallel_state, "any_extra_parallel_enabled", False):
        return None
    extra_enabled_fn = getattr(parallel_state, "extra_parallel_enabled", None)
    if not (callable(extra_enabled_fn) and extra_enabled_fn("ep")):
        return None
    mesh_map = getattr(parallel_state, "extra_parallel_fsdp_device_mesh", None) or {}
    raw_ep_mesh = mesh_map.get("ep")
    if raw_ep_mesh is None:
        return None
    dim_names = getattr(raw_ep_mesh, "mesh_dim_names", None)
    if dim_names and len(dim_names) > 1 and dim_names[-1] == "ep":
        return raw_ep_mesh[dim_names[:-1]]
    return raw_ep_mesh


def same_mesh(unit_mesh: object | None, target_mesh: object | None) -> bool:
    """Compare two DeviceMesh handles by identity or structural equality."""
    if unit_mesh is None or target_mesh is None:
        return False
    return unit_mesh is target_mesh or bool(unit_mesh == target_mesh)


def build_veomni_prefetch_groups(
    model: nn.Module,
    *,
    parallel_state: object,
    track_experts: bool,
    find_moe_blocks: bool,
) -> list[PrefetchGroupSpec]:
    """Discover prefix-isolated FSDP block groups from VeOmni's ``_fsdp_modules`` metadata.

    Args:
        model: FSDP2-wrapped VeOmni model.
        parallel_state: Active VeOmni ``ParallelState`` instance.
        track_experts: Whether to resolve EP-sharded expert units on each block.
        find_moe_blocks: Whether to locate the parent MoE container for each
            expert-bearing block (needed for ``backward_prefetch_on_moe_input``).

    Returns:
        List of ``PrefetchGroupSpec`` objects, one per parent container prefix.
    """
    groups_by_prefix: dict[str, list[nn.Module]] = {}
    for fqn, module in model.named_modules():
        if "_fsdp_modules" in vars(module):
            groups_by_prefix.setdefault(fqn.rpartition(".")[0], []).append(module)

    ep_fsdp_mesh = resolve_ep_fsdp_mesh(parallel_state) if track_experts else None
    parent_of: dict[nn.Module, nn.Module] = {}
    if ep_fsdp_mesh is not None and find_moe_blocks:
        parent_of = {child: parent for parent in model.modules() for child in parent.children()}

    specs: list[PrefetchGroupSpec] = []
    for blocks in groups_by_prefix.values():
        forward_inner_units: dict[nn.Module, list[nn.Module]] = {}
        backward_units: dict[nn.Module, list[nn.Module]] = {}
        backward_triggers: dict[nn.Module, nn.Module] = {}
        expert_units: dict[nn.Module, list[nn.Module]] = {}
        moe_blocks: dict[nn.Module, nn.Module] = {}

        for block in blocks:
            managed_units = list(getattr(block, "_fsdp_modules", ()))
            reversed_units = list(reversed(managed_units))
            forward_inner_units[block] = [unit for unit in reversed_units if unit is not block]
            backward_units[block] = reversed_units if reversed_units else [block]
            if managed_units:
                # Trigger backward prefetch on the innermost FSDP unit so activation
                # checkpointing finishes replay before prefetching the previous block.
                backward_triggers[block] = managed_units[0]

            if ep_fsdp_mesh is None:
                continue
            block_experts = []
            for unit in managed_units:
                if unit is block:
                    continue
                state = composable_state._get_module_state(unit)
                param_group = getattr(state, "_fsdp_param_group", None)
                unit_mesh = getattr(getattr(param_group, "mesh_info", None), "mesh", None)
                if same_mesh(unit_mesh, ep_fsdp_mesh):
                    block_experts.append(unit)
            if block_experts:
                expert_units[block] = block_experts
                if find_moe_blocks:
                    parent = parent_of.get(block_experts[0])
                    moe_blocks[block] = block_experts[0] if (parent is None or parent is block) else parent

        specs.append(
            PrefetchGroupSpec(
                blocks=blocks,
                forward_inner_units=forward_inner_units,
                backward_units=backward_units,
                backward_triggers=backward_triggers,
                expert_units=expert_units,
                moe_blocks=moe_blocks,
            )
        )
    return specs
