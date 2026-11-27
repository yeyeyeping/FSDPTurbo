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
"""Helpers for aligning FSDP2's built-in prefetch with FSDPTurbo config."""

from collections.abc import Iterable, Sequence

import torch
from torch import nn
from torch.distributed._composable_state import _get_module_state
from torch.distributed.fsdp._fully_shard._fsdp_common import TrainingState


def disable_default_backward_prefetch(modules: Iterable[nn.Module]) -> None:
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


def register_backward_prefetch_on_moe_input(
    moe_module: nn.Module,
    targets: Sequence[nn.Module],
    wait_a2a: bool = False,
) -> None:
    """Trigger backward parameter prefetch from the MoE block input gradient hook.

    Args:
        moe_module: Enclosing MoE module whose forward input precedes dispatch all-to-all.
        targets: Ordered FSDP-wrapped modules to prefetch once reverse dispatch completes.
        wait_a2a: Whether target All-Gather streams wait on the reverse all-to-all event.

    Raises:
        RuntimeError: If any target module lacks an FSDP state with parameter groups.
    """
    target_list = tuple(targets)
    for target in target_list:
        state = _get_module_state(target)
        if state is None or (
            getattr(state, "_fsdp_param_groups", None) is None and getattr(state, "_fsdp_param_group", None) is None
        ):
            raise RuntimeError(
                "backward_prefetch_on_moe_input requires a torch version whose FSDP state "
                "exposes _fsdp_param_group(s); none found on a prefetch target."
            )

    def _prefetch_on_grad(grad: torch.Tensor) -> torch.Tensor:
        a2a_event = None
        if wait_a2a:
            first_state = next((s for t in target_list if (s := _get_module_state(t)) is not None), None)
            device_handle = getattr(first_state, "_device_handle", None)
            stream_provider = device_handle if device_handle is not None else torch.accelerator
            a2a_event = stream_provider.current_stream().record_event()
        waited_streams: set[int] = set()
        for target in target_list:
            state = _get_module_state(target)
            if state is None:
                continue
            if a2a_event is not None:
                ag_stream = getattr(getattr(state, "_comm_ctx", None), "all_gather_stream", None)
                if ag_stream is not None and id(ag_stream) not in waited_streams:
                    waited_streams.add(id(ag_stream))
                    ag_stream.wait_event(a2a_event)
            param_groups = getattr(state, "_fsdp_param_groups", None)
            if param_groups is None:
                param_group = getattr(state, "_fsdp_param_group", None)
                param_groups = () if param_group is None else (param_group,)
            for target_param_group in reversed(param_groups):
                with target_param_group.use_training_state(TrainingState.PRE_BACKWARD):
                    target_param_group.unshard()
        return grad

    def _record_moe_input(module: nn.Module, args: tuple[object, ...], kwargs: dict[str, object]) -> None:
        del module
        if not torch.is_grad_enabled():
            return None
        for tensor in (*args, *kwargs.values()):
            if isinstance(tensor, torch.Tensor) and tensor.requires_grad:
                tensor.register_hook(_prefetch_on_grad)
        return None

    moe_module.register_forward_pre_hook(_record_moe_input, with_kwargs=True)


__all__ = ["disable_default_backward_prefetch", "register_backward_prefetch_on_moe_input"]
