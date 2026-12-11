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
"""Translate VeOmni's FSDP units and parameter sharding metadata into forward and backward prefetch targets."""

import torch
import torch.distributed._composable_state as composable_state
from torch import nn
from torch.distributed.tensor import Shard
from torch.utils.hooks import RemovableHandle

from fsdp_turbo.distributed.expert_parallel.utils import is_backward_recompute, record_last_expert_a2a_event
from fsdp_turbo.distributed.fully_shard_parallel.prefetch import (
    clear_forward_prefetch,
    disable_default_backward_prefetch,
    register_backward_prefetch_on_moe_input,
    register_layer_wait_a2a_hook,
)


def _record_expert_forward_a2a(module: nn.Module, _args: tuple[object, ...], _output: object) -> None:
    if is_backward_recompute():
        return
    state = composable_state._get_module_state(module)
    device_handle = getattr(state, "_device_handle", None)
    stream_provider = device_handle if device_handle is not None else torch.accelerator
    record_last_expert_a2a_event(module, stream_provider.current_stream().record_event())


def _ep_parameter_owners(model: nn.Module) -> set[nn.Module]:
    """Find EP owners, excluding subtrees VeOmni skips when wrapping persistent shards."""
    owners: set[str] = set()
    persistent_subtrees: set[str] = set()
    for name, spec in model._fqn2spec_info.items():
        if getattr(spec, "persistent_fsdp_shard_dim", None) is not None:
            # A persistent parameter (including an alias) excludes every enclosing unit.
            parent = name.rpartition(".")[0]
            while parent and parent not in persistent_subtrees:
                persistent_subtrees.add(parent)
                parent = parent.rpartition(".")[0]
        elif spec.para_name == "ep" and isinstance(spec.placement, Shard):
            # Shared parameters retain their canonical FQN on the spec.
            owners.add(spec.fqn.rpartition(".")[0])
    return {model.get_submodule(name) for name in owners - persistent_subtrees}


def configure_veomni_prefetch(
    model: nn.Module,
    *,
    forward_depth: int,
    backward_depth: int,
    wait_a2a: bool,
    backward_on_moe_input: bool,
    hook_handles: list[RemovableHandle],
) -> None:
    """Configure sibling block prefetch in registration order and retain hooks for unpatch."""
    if forward_depth == 0:
        clear_forward_prefetch(model.modules())
    if backward_depth == 0:
        disable_default_backward_prefetch(model.modules())

    groups: dict[str, list[nn.Module]] = {}
    for name, block in model.named_modules():
        if "_fsdp_modules" in vars(block):
            groups.setdefault(name.rpartition(".")[0], []).append(block)

    owners = _ep_parameter_owners(model) if wait_a2a or backward_on_moe_input else set()
    parents = {}
    if owners and backward_on_moe_input:
        parents = {child: parent for parent in model.modules() for child in parent.children() if child in owners}

    registered_experts: set[nn.Module] = set()
    for blocks in groups.values():
        seen_expert_layer = False
        for index, block in enumerate(blocks):
            units = block._fsdp_modules
            experts = [unit for unit in units if unit is not block and unit in owners]
            set_forward = getattr(block, "set_modules_to_forward_prefetch", None)
            if forward_depth and callable(set_forward):
                targets = list(reversed(units))
                for following in blocks[index + 1 : index + 1 + forward_depth]:
                    targets.append(following)
                    targets.extend(reversed(following._fsdp_modules))
                set_forward(list(dict.fromkeys(unit for unit in targets if unit is not block)))

            if wait_a2a:
                if forward_depth and seen_expert_layer:
                    hook_handles.append(register_layer_wait_a2a_hook(block))
                for expert in experts:
                    if expert not in registered_experts:
                        hook_handles.append(expert.register_forward_hook(_record_expert_forward_a2a))
                        registered_experts.add(expert)
                seen_expert_layer = seen_expert_layer or bool(experts)

            if not backward_depth:
                continue
            targets = []
            for previous in reversed(blocks[max(0, index - backward_depth) : index]):
                targets.extend(reversed(previous._fsdp_modules or [previous]))
            targets = list(dict.fromkeys(targets))
            if backward_on_moe_input and experts:
                for unit in dict.fromkeys([block, *units]):
                    set_backward = getattr(unit, "set_modules_to_backward_prefetch", None)
                    if callable(set_backward):
                        set_backward([unit])
                if targets:
                    expert = experts[0]
                    moe = parents.get(expert, expert)
                    handle = register_backward_prefetch_on_moe_input(
                        expert if moe is block else moe, targets, wait_a2a=wait_a2a
                    )
                    hook_handles.append(handle)
            elif targets:
                # The inner unit fires after activation checkpoint replay.
                trigger = units[0] if units else block
                set_backward = getattr(trigger, "set_modules_to_backward_prefetch", None)
                if callable(set_backward):
                    set_backward([unit for unit in targets if unit is not trigger])
