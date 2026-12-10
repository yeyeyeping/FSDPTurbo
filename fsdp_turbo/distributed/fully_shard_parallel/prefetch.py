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
"""Framework-agnostic FSDP2 prefetch and MoE all-to-all scheduling helpers."""

from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from typing import Any

import torch
import torch.distributed._composable_state as composable_state
from torch import nn
from torch.distributed.fsdp._fully_shard._fsdp_common import TrainingState
from torch.utils.hooks import RemovableHandle

from fsdp_turbo.distributed.expert_parallel.utils import (
    is_backward_recompute,
    record_last_expert_a2a_event,
    wait_last_expert_a2a_before_prefetch,
)


@dataclass(frozen=True)
class PrefetchGroupSpec:
    """Framework-agnostic topology of one sibling FSDP block sequence.

    Attributes:
        blocks: Ordered sibling FSDP blocks within one container scope.
        forward_inner_units: Per-block inner FSDP units prefetched after the block
            in forward order (for example, experts or mixed-precision exclusions).
        backward_units: Per-block FSDP units included when a preceding block is
            targeted by standard backward prefetch. Defaults to ``[block]``.
        moe_backward_units: Per-block FSDP units included when a preceding block is
            targeted by ``backward_prefetch_on_moe_input``. Defaults to
            ``backward_units`` (or ``[block]``).
        backward_triggers: Optional per-block module that triggers standard backward
            prefetch. Defaults to the block itself.
        expert_units: Per-block EP-sharded expert FSDP units.
        moe_blocks: Per-block MoE container whose forward input tensor receives the
            reverse-dispatch backward prefetch gradient hook.
    """

    blocks: list[nn.Module]
    forward_inner_units: dict[nn.Module, list[nn.Module]] = field(default_factory=dict)
    backward_units: dict[nn.Module, list[nn.Module]] = field(default_factory=dict)
    moe_backward_units: dict[nn.Module, list[nn.Module]] = field(default_factory=dict)
    backward_triggers: dict[nn.Module, nn.Module] = field(default_factory=dict)
    expert_units: dict[nn.Module, list[nn.Module]] = field(default_factory=dict)
    moe_blocks: dict[nn.Module, nn.Module] = field(default_factory=dict)


def _dedup_modules(
    modules: Iterable[nn.Module],
    *,
    exclude: nn.Module | None = None,
) -> list[nn.Module]:
    """Deduplicate modules by identity while preserving order."""
    seen: set[int] = set()
    result: list[nn.Module] = []
    for module in modules:
        if module is exclude or id(module) in seen:
            continue
        seen.add(id(module))
        result.append(module)
    return result


def clear_forward_prefetch(modules: Iterable[Any]) -> None:
    """Clear explicit forward prefetch lists on wrapped FSDP modules."""
    for module in modules:
        set_fwd = getattr(module, "set_modules_to_forward_prefetch", None)
        if callable(set_fwd):
            set_fwd([])


def disable_default_backward_prefetch(modules: Iterable[Any]) -> None:
    """Disable FSDP2's implicit one-unit backward prefetch.

    FSDP2 enables ``default_prefetch`` whenever
    ``FSDPState._states_to_backward_prefetch`` is empty.  That makes
    ``num_to_backward_prefetch=0`` a no-op if we only skip registering an
    explicit prefetch list.  Force ``default_prefetch=False`` on every wrapped
    parameter group so that zero really means zero.

    The patch is applied per parameter group and is idempotent, so both dense
    FSDP and expert FSDP (EFSDP) units can be covered by traversing the model.
    """
    for module in modules:
        get_state = getattr(module, "_get_fsdp_state", None)
        if not callable(get_state):
            continue
        state = get_state()
        # A zero depth must also drop any explicitly registered targets.
        state._states_to_backward_prefetch = []
        param_group = getattr(state, "_fsdp_param_group", None)
        if param_group is None:
            continue
        if getattr(param_group, "_fsdp_turbo_default_backward_prefetch_disabled", False):
            continue

        original_pre_backward = param_group.pre_backward

        def pre_backward(default_prefetch, *args, _original=original_pre_backward, **kwargs):
            return _original(False, *args, **kwargs)

        # Instance attribute assignment is intentional: it shadows the bound
        # method without touching the shared FSDPParamGroup class.
        param_group.pre_backward = pre_backward
        param_group._fsdp_turbo_default_backward_prefetch_disabled = True


def record_stream_event_for_module(module: nn.Module) -> object:
    """Record a stream completion event on the device stream owning ``module``."""
    state = composable_state._get_module_state(module)
    device_handle = getattr(state, "_device_handle", None)
    stream_provider = device_handle if device_handle is not None else torch.accelerator
    return stream_provider.current_stream().record_event()


def register_expert_forward_a2a_hook(expert_module: nn.Module) -> RemovableHandle:
    """Record the latest expert all-to-all completion event after normal forward."""

    def _record_after_forward(mod: nn.Module, _args: tuple[object, ...], _output: object) -> None:
        if not is_backward_recompute():
            record_last_expert_a2a_event(mod, record_stream_event_for_module(mod))

    return expert_module.register_forward_hook(_record_after_forward)


def _wait_expert_a2a_hook(module: nn.Module, _args: tuple[object, ...]) -> None:
    wait_last_expert_a2a_before_prefetch(module)


def register_layer_wait_a2a_hook(layer_module: nn.Module) -> RemovableHandle:
    """Order ``layer_module``'s forward-prefetch all-gather behind the latest expert a2a."""
    return layer_module.register_forward_pre_hook(_wait_expert_a2a_hook, prepend=True)


def register_backward_prefetch_on_moe_input(
    moe_module: nn.Module,
    targets: Sequence[nn.Module],
    wait_a2a: bool = False,
) -> RemovableHandle:
    """Attach MoE backward param prefetch to the MoE block's forward input grad hook.

    That gradient is ready right after the reverse dispatch all-to-all, so the
    prefetch all-gather overlaps the layer's pure-compute backward. With
    ``wait_a2a=True``, the all-gather streams first wait for the reverse-a2a event.
    """
    # Fail fast: a state exposing neither param-group attribute means a torch
    # version incompatible with this feature; raising beats a silent no-op.
    for target in targets:
        state = composable_state._get_module_state(target)
        if state is None or (
            getattr(state, "_fsdp_param_groups", None) is None and getattr(state, "_fsdp_param_group", None) is None
        ):
            raise RuntimeError(
                "backward_prefetch_on_moe_input requires a torch version whose FSDP state "
                "exposes _fsdp_param_group(s); none found on a prefetch target."
            )

    def _prefetch_on_grad(grad: torch.Tensor) -> torch.Tensor:
        # Record the event covering the reverse a2a for the AG streams.
        # No deadlock: the reverse a2a depends on no target AG.
        a2a_event = torch.accelerator.current_stream().record_event() if wait_a2a else None
        waited_streams: set[int] = set()
        for target in targets:
            state = composable_state._get_module_state(target)
            if state is None:
                continue
            if a2a_event is not None:
                # Units may share one all_gather_stream; dedup by identity.
                ag_stream = getattr(getattr(state, "_comm_ctx", None), "all_gather_stream", None)
                if ag_stream is not None and id(ag_stream) not in waited_streams:
                    waited_streams.add(id(ag_stream))
                    ag_stream.wait_event(a2a_event)
            # Cover both single (_fsdp_param_group) and list (_fsdp_param_groups)
            # FSDP states across torch versions; unshard is idempotent.
            param_groups = getattr(state, "_fsdp_param_groups", None)
            if param_groups is None:
                param_group = getattr(state, "_fsdp_param_group", None)
                param_groups = () if param_group is None else (param_group,)
            for target_param_group in reversed(param_groups):
                with target_param_group.use_training_state(TrainingState.PRE_BACKWARD):
                    target_param_group.unshard()
        return grad

    def _record_moe_input(_module: nn.Module, args: tuple[object, ...], kwargs: dict[str, object]) -> None:
        # Fresh tensor hooks per forward; freed with the tensor.
        if not torch.is_grad_enabled():
            return
        for tensor in (*args, *kwargs.values()):
            if isinstance(tensor, torch.Tensor) and tensor.requires_grad:
                tensor.register_hook(_prefetch_on_grad)
        return

    return moe_module.register_forward_pre_hook(_record_moe_input, with_kwargs=True)


def _configure_group_forward_prefetch(group: PrefetchGroupSpec, depth: int) -> None:
    for idx, block in enumerate(group.blocks):
        set_fwd = getattr(block, "set_modules_to_forward_prefetch", None)
        if not callable(set_fwd):
            continue
        own_inner = list(group.forward_inner_units.get(block, ()))
        following = [
            unit
            for next_block in group.blocks[idx + 1 : idx + 1 + depth]
            for unit in (next_block, *group.forward_inner_units.get(next_block, ()))
        ]
        set_fwd(_dedup_modules(own_inner + following, exclude=block))


def _configure_group_backward_prefetch(
    group: PrefetchGroupSpec,
    depth: int,
    *,
    prefetch_wait_a2a: bool,
    backward_prefetch_on_moe_input: bool,
) -> list[RemovableHandle]:
    handles: list[RemovableHandle] = []
    for idx, block in enumerate(group.blocks):
        prev_blocks = list(reversed(group.blocks[max(0, idx - depth) : idx]))
        ep_units = group.expert_units.get(block)
        if backward_prefetch_on_moe_input and ep_units:
            # Block implicit default backward prefetch across the MoE layer and its inner units.
            units_to_block = _dedup_modules(
                [block, *group.forward_inner_units.get(block, ()), *ep_units],
            )
            for unit in units_to_block:
                set_bwd = getattr(unit, "set_modules_to_backward_prefetch", None)
                if callable(set_bwd):
                    set_bwd([unit])

            moe_targets = _dedup_modules(
                unit
                for prev_block in prev_blocks
                for unit in group.moe_backward_units.get(
                    prev_block,
                    group.backward_units.get(prev_block, [prev_block]),
                )
            )
            moe_block = group.moe_blocks.get(block)
            if moe_block is not None and moe_targets:
                handles.append(
                    register_backward_prefetch_on_moe_input(
                        moe_block,
                        moe_targets,
                        wait_a2a=prefetch_wait_a2a,
                    )
                )
            continue

        targets = _dedup_modules(
            unit for prev_block in prev_blocks for unit in group.backward_units.get(prev_block, [prev_block])
        )
        if not targets:
            continue
        trigger_mod = group.backward_triggers.get(block, block)
        set_bwd = getattr(trigger_mod, "set_modules_to_backward_prefetch", None)
        if callable(set_bwd):
            set_bwd(_dedup_modules(targets, exclude=trigger_mod))
    return handles


def configure_prefetch_and_a2a(
    model: nn.Module,
    groups: Sequence[PrefetchGroupSpec],
    *,
    forward_prefetch_depth: int,
    backward_prefetch_depth: int,
    prefetch_wait_a2a: bool = False,
    backward_prefetch_on_moe_input: bool = False,
    record_expert_forward_a2a: bool = False,
) -> list[RemovableHandle]:
    """Configure multi-depth FSDP2 prefetch and MoE all-to-all coordination hooks.

    Args:
        model: Root model owning the FSDP-wrapped block groups.
        groups: Sibling block groups in execution order.
        forward_prefetch_depth: Number of following blocks to prefetch during forward.
        backward_prefetch_depth: Number of preceding blocks to prefetch during backward.
        prefetch_wait_a2a: Whether to gate prefetch all-gather streams on expert a2a events.
        backward_prefetch_on_moe_input: Whether MoE layers trigger backward prefetch from
            the MoE input gradient hook.
        record_expert_forward_a2a: Whether to attach forward hooks on expert units to
            record all-to-all completion events (used when the host framework owns EP a2a).

    Returns:
        List of ``RemovableHandle`` objects for every hook registered by this call.
    """
    handles: list[RemovableHandle] = []

    if forward_prefetch_depth == 0:
        clear_forward_prefetch(model.modules())
    if backward_prefetch_depth == 0:
        disable_default_backward_prefetch(model.modules())

    registered_experts: set[int] = set()
    for group in groups:
        if forward_prefetch_depth > 0:
            _configure_group_forward_prefetch(group, forward_prefetch_depth)

        if backward_prefetch_depth > 0:
            handles.extend(
                _configure_group_backward_prefetch(
                    group,
                    backward_prefetch_depth,
                    prefetch_wait_a2a=prefetch_wait_a2a,
                    backward_prefetch_on_moe_input=backward_prefetch_on_moe_input,
                )
            )

        if prefetch_wait_a2a and group.expert_units:
            if record_expert_forward_a2a:
                for ep_units in group.expert_units.values():
                    for ep_unit in ep_units:
                        if id(ep_unit) not in registered_experts:
                            registered_experts.add(id(ep_unit))
                            handles.append(register_expert_forward_a2a_hook(ep_unit))
            if forward_prefetch_depth > 0:
                first_ep_idx = next(
                    (i for i, block in enumerate(group.blocks) if block in group.expert_units),
                    None,
                )
                if first_ep_idx is not None:
                    for block in group.blocks[first_ep_idx + 1 :]:
                        handles.append(register_layer_wait_a2a_hook(block))

    return handles


__all__ = [
    "PrefetchGroupSpec",
    "clear_forward_prefetch",
    "configure_prefetch_and_a2a",
    "disable_default_backward_prefetch",
    "record_stream_event_for_module",
    "register_backward_prefetch_on_moe_input",
    "register_expert_forward_a2a_hook",
    "register_layer_wait_a2a_hook",
]
