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
from typing import Any

import torch
import torch.distributed._composable_state as composable_state
from torch import nn
from torch.distributed.fsdp._fully_shard._fsdp_common import TrainingState
from torch.utils.hooks import RemovableHandle

from fsdp_turbo.distributed.expert_parallel.utils import wait_last_expert_a2a_before_prefetch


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


__all__ = [
    "clear_forward_prefetch",
    "disable_default_backward_prefetch",
    "register_backward_prefetch_on_moe_input",
    "register_layer_wait_a2a_hook",
]
