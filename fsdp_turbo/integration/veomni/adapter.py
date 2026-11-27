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
"""Opt-in, reversible VeOmni bindings owned by FSDPTurbo.

Supports both FSDPTurbo's ``native`` mode (keeping PyTorch's native ``fully_shard``
untouched) and ``custom`` mode (delegating ``fully_shard`` to FSDPTurbo's
``fine_grained_fully_shard``). Native PyTorch FSDPModule and DTensor contracts
remain intact, so weight loading, DCP checkpointing, gradient clipping, LoRA
export, and optimizers run through VeOmni's unmodified paths.
"""

from dataclasses import dataclass, field
from functools import wraps
from importlib import import_module
from inspect import signature
import sys
from types import ModuleType
from typing import Literal, Optional, Protocol

import torch
from torch import nn
from torch.distributed._composable_state import _get_module_state
from torch.utils.hooks import RemovableHandle

from fsdp_turbo.distributed.expert_parallel.utils import (
    is_backward_recompute,
    record_last_expert_a2a_event,
    wait_last_expert_a2a_before_prefetch,
)
from fsdp_turbo.distributed.fine_grained_fully_shard import fully_shard as fine_grained_fully_shard
from fsdp_turbo.distributed.fully_shard_parallel.fully_shard_parallel import (
    _register_backward_prefetch_on_moe_input,
)
from fsdp_turbo.distributed.fully_shard_parallel.prefetch import disable_default_backward_prefetch


class FSDPTurboOptionsProtocol(Protocol):
    """Configuration surface exposed under ``fsdp_config.fsdp_turbo``."""

    fsdp_implementation: Literal["native", "custom"]
    forward_prefetch_depth: int
    backward_prefetch_depth: int
    prefetch_wait_a2a: bool
    backward_prefetch_on_moe_input: bool


class VeOmniFSDPConfigProtocol(Protocol):
    """Subset of VeOmni ``FSDPConfig`` consumed by the adapter."""

    fsdp_mode: str
    reshard_after_forward: bool
    reshard_after_backward: bool
    forward_prefetch: bool
    extra_parallel_only: bool
    low_precision_reduce_scatter_comm: bool
    expert_weight_fp8_all_gather: bool
    fsdp_turbo: FSDPTurboOptionsProtocol


class VeOmniAcceleratorConfigProtocol(Protocol):
    """Subset of VeOmni ``AcceleratorConfig`` validated by the adapter."""

    init_device: str
    ep_size: int
    fsdp_config: VeOmniFSDPConfigProtocol


class VeOmniModelConfigProtocol(Protocol):
    """Subset of VeOmni ``ModelArguments`` passed by trainers."""

    accelerator: VeOmniAcceleratorConfigProtocol


@dataclass(frozen=True)
class _DefaultTurboOptions:
    fsdp_implementation: Literal["native", "custom"] = "native"
    forward_prefetch_depth: int = 1
    backward_prefetch_depth: int = 1
    prefetch_wait_a2a: bool = False
    backward_prefetch_on_moe_input: bool = False


@dataclass(frozen=True)
class _DefaultFSDPConfig:
    fsdp_mode: str = "turbo_fsdp2"
    reshard_after_forward: bool = True
    reshard_after_backward: bool = True
    forward_prefetch: bool = True
    extra_parallel_only: bool = False
    low_precision_reduce_scatter_comm: bool = False
    expert_weight_fp8_all_gather: bool = False
    fsdp_turbo: _DefaultTurboOptions = field(default_factory=_DefaultTurboOptions)


def _loaded_veomni_modules() -> list[ModuleType]:
    return [
        module
        for name, module in tuple(sys.modules.items())
        if (name == "veomni" or name.startswith("veomni.")) and module is not None
    ]


def _record_stream_event_for_module(module: nn.Module) -> object:
    state = _get_module_state(module)
    device_handle = getattr(state, "_device_handle", None)
    stream_provider = device_handle if device_handle is not None else torch.accelerator
    return stream_provider.current_stream().record_event()


class _ExpertA2ATracker:
    """Track the active expert module during forward to capture combine all-to-all completion."""

    def __init__(self) -> None:
        self._active_stack: list[tuple[nn.Module, int]] = []
        self._event_counter: int = 0
        self._hook_handles: list[RemovableHandle] = []

    def enter_expert(self, expert_module: nn.Module) -> None:
        self._active_stack.append((expert_module, self._event_counter))

    def on_all_to_all(self) -> None:
        if not self._active_stack or is_backward_recompute():
            return
        expert_module = self._active_stack[-1][0]
        record_last_expert_a2a_event(expert_module, _record_stream_event_for_module(expert_module))
        self._event_counter += 1

    def exit_expert(self, expert_module: nn.Module) -> None:
        if not self._active_stack:
            return
        active_module, entry_count = self._active_stack.pop()
        target_module = active_module if active_module is expert_module else expert_module
        if self._event_counter == entry_count and not is_backward_recompute():
            # Fallback for custom MoE paths that do not call veomni.distributed.moe.moe_layer.all_to_all.
            record_last_expert_a2a_event(target_module, _record_stream_event_for_module(target_module))
            self._event_counter += 1

    def register_expert(self, expert_module: nn.Module) -> None:
        def _pre_hook(mod: nn.Module, _args: tuple[object, ...]) -> None:
            self.enter_expert(mod)

        def _post_hook(mod: nn.Module, _args: tuple[object, ...], _output: object) -> None:
            self.exit_expert(mod)

        self._hook_handles.append(expert_module.register_forward_pre_hook(_pre_hook))
        self._hook_handles.append(expert_module.register_forward_hook(_post_hook))

    def register_layer_wait(self, layer_module: nn.Module) -> None:
        def _wait_hook(mod: nn.Module, _args: tuple[object, ...]) -> None:
            wait_last_expert_a2a_before_prefetch(mod)

        self._hook_handles.append(layer_module.register_forward_pre_hook(_wait_hook, prepend=True))

    def reset(self) -> None:
        for handle in self._hook_handles:
            handle.remove()
        self._hook_handles.clear()
        self._active_stack.clear()
        self._event_counter = 0
        record_last_expert_a2a_event(None, None)  # type: ignore[arg-type]


def _validate_fsdp_config(fsdp_config: VeOmniFSDPConfigProtocol) -> None:
    if getattr(fsdp_config, "extra_parallel_only", False):
        raise ValueError("fsdp_config.extra_parallel_only is not supported with fsdp_mode='turbo_fsdp2'.")
    if getattr(fsdp_config, "low_precision_reduce_scatter_comm", False):
        raise ValueError("fsdp_config.low_precision_reduce_scatter_comm is not supported with fsdp_mode='turbo_fsdp2'.")
    if getattr(fsdp_config, "expert_weight_fp8_all_gather", False):
        raise ValueError("fsdp_config.expert_weight_fp8_all_gather is not supported with fsdp_mode='turbo_fsdp2'.")

    options = fsdp_config.fsdp_turbo
    impl = getattr(options, "fsdp_implementation", "native")
    if impl not in ("native", "custom"):
        raise ValueError(f"fsdp_turbo.fsdp_implementation must be 'native' or 'custom', got {impl!r}.")
    for name in ("forward_prefetch_depth", "backward_prefetch_depth"):
        value = getattr(options, name)
        if type(value) is not int or value < 0:
            raise ValueError(f"fsdp_turbo.{name} must be a non-negative integer.")
    for name in ("prefetch_wait_a2a", "backward_prefetch_on_moe_input"):
        value = getattr(options, name)
        if type(value) is not bool:
            raise ValueError(f"fsdp_turbo.{name} must be bool.")
    if options.backward_prefetch_on_moe_input and impl != "native":
        raise ValueError("fsdp_turbo.backward_prefetch_on_moe_input requires fsdp_implementation='native'.")
    if options.backward_prefetch_on_moe_input and options.backward_prefetch_depth < 1:
        raise ValueError("fsdp_turbo.backward_prefetch_on_moe_input requires backward_prefetch_depth >= 1.")


def _validate_model_config(model_config: VeOmniModelConfigProtocol) -> None:
    accelerator = model_config.accelerator
    fsdp_config = accelerator.fsdp_config
    _validate_fsdp_config(fsdp_config)
    if accelerator.init_device != "meta":
        raise ValueError("Please use model.accelerator.init_device: meta for turbo_fsdp2 training.")
    compile_cfg = getattr(accelerator, "torch_compile", None)
    if getattr(compile_cfg, "enable", False):
        raise ValueError("torch_compile is not supported with fsdp_mode='turbo_fsdp2'.")
    options = fsdp_config.fsdp_turbo
    if options.prefetch_wait_a2a or options.backward_prefetch_on_moe_input:
        resolved = getattr(accelerator, "resolved_extra_parallel", None)
        if resolved is not None:
            ep_size = dict(zip(resolved[0], resolved[1])).get("ep", 1)
        else:
            ep_size = getattr(accelerator, "ep_size", 1)
        if ep_size <= 1:
            raise ValueError(
                "fsdp_turbo.prefetch_wait_a2a and fsdp_turbo.backward_prefetch_on_moe_input require ep_size > 1."
            )


def _dedup_modules(modules: list[nn.Module], *, exclude: Optional[nn.Module] = None) -> list[nn.Module]:
    seen: set[int] = set()
    result: list[nn.Module] = []
    for module in modules:
        if module is exclude or id(module) in seen:
            continue
        seen.add(id(module))
        result.append(module)
    return result


def _resolve_ep_fsdp_mesh(parallel_state: object) -> Optional[object]:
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


def _same_mesh(unit_mesh: Optional[object], target_mesh: Optional[object]) -> bool:
    if unit_mesh is None or target_mesh is None:
        return False
    return unit_mesh is target_mesh or bool(unit_mesh == target_mesh)


def _configure_model_prefetch_and_a2a(
    model: nn.Module,
    *,
    parallel: ModuleType,
    parallel_state: object,
    fsdp_config: VeOmniFSDPConfigProtocol,
    a2a_tracker: _ExpertA2ATracker,
) -> None:
    options = fsdp_config.fsdp_turbo
    effective_fwd = 0 if not fsdp_config.forward_prefetch else options.forward_prefetch_depth
    bwd_depth = options.backward_prefetch_depth

    if effective_fwd == 0:
        for submodule in model.modules():
            set_fwd = getattr(submodule, "set_modules_to_forward_prefetch", None)
            if callable(set_fwd):
                set_fwd([])

    if bwd_depth == 0:
        disable_default_backward_prefetch(model.modules())

    targets_by_fqn = {name: module for name, module in model.named_modules() if "_fsdp_modules" in vars(module)}
    if not targets_by_fqn:
        return

    sorted_fqns = parallel.sort_fqn_by_submodule_first(list(targets_by_fqn))
    groups_by_prefix: dict[str, list[nn.Module]] = {}
    for fqn in sorted_fqns:
        prefix = fqn.rsplit(".", 1)[0] if "." in fqn else ""
        groups_by_prefix.setdefault(prefix, []).append(targets_by_fqn[fqn])

    ep_fsdp_mesh = _resolve_ep_fsdp_mesh(parallel_state)

    parent_of = {child: parent for parent in model.modules() for child in parent.children()}
    registered_experts: set[int] = set()

    for blocks in groups_by_prefix.values():
        block_ep_units: dict[nn.Module, list[nn.Module]] = {}
        for block in blocks:
            managed_units: list[nn.Module] = getattr(block, "_fsdp_modules", [])
            ep_units: list[nn.Module] = []
            if ep_fsdp_mesh is not None:
                for unit in managed_units:
                    if unit is block:
                        continue
                    state = _get_module_state(unit)
                    param_group = getattr(state, "_fsdp_param_group", None)
                    unit_mesh = getattr(getattr(param_group, "mesh_info", None), "mesh", None)
                    if _same_mesh(unit_mesh, ep_fsdp_mesh):
                        ep_units.append(unit)
            if ep_units:
                block_ep_units[block] = ep_units

        if effective_fwd > 0:
            for idx, block in enumerate(blocks):
                set_fwd = getattr(block, "set_modules_to_forward_prefetch", None)
                if not callable(set_fwd):
                    continue
                own_inner = [u for u in reversed(getattr(block, "_fsdp_modules", [])) if u is not block]
                following = [
                    u
                    for next_block in blocks[idx + 1 : idx + 1 + effective_fwd]
                    for u in reversed(getattr(next_block, "_fsdp_modules", []))
                ]
                set_fwd(_dedup_modules(own_inner + following, exclude=block))

        if bwd_depth > 0:
            for idx, block in enumerate(blocks):
                managed_units = getattr(block, "_fsdp_modules", [])
                targets = _dedup_modules(
                    [
                        u
                        for prev_block in reversed(blocks[max(0, idx - bwd_depth) : idx])
                        for u in reversed(getattr(prev_block, "_fsdp_modules", []))
                    ]
                )
                ep_units = block_ep_units.get(block)
                if options.backward_prefetch_on_moe_input and ep_units:
                    # Block implicit default backward prefetch across all units in this MoE block.
                    for unit in _dedup_modules(list(managed_units) + [block]):
                        set_bwd = getattr(unit, "set_modules_to_backward_prefetch", None)
                        if callable(set_bwd):
                            set_bwd([unit])
                    if targets:
                        parent = parent_of.get(ep_units[0])
                        moe_block = ep_units[0] if (parent is None or parent is block) else parent
                        _register_backward_prefetch_on_moe_input(
                            moe_block,
                            targets,
                            wait_a2a=options.prefetch_wait_a2a,
                        )
                elif targets:
                    trigger_mod = managed_units[0] if managed_units else block
                    set_bwd = getattr(trigger_mod, "set_modules_to_backward_prefetch", None)
                    if callable(set_bwd):
                        set_bwd(_dedup_modules(targets, exclude=trigger_mod))

        if options.prefetch_wait_a2a and block_ep_units:
            for ep_units in block_ep_units.values():
                for ep_unit in ep_units:
                    if id(ep_unit) not in registered_experts:
                        registered_experts.add(id(ep_unit))
                        a2a_tracker.register_expert(ep_unit)
            if effective_fwd > 0:
                first_ep_idx = next(i for i, block in enumerate(blocks) if block in block_ep_units)
                for block in blocks[first_ep_idx + 1 :]:
                    a2a_tracker.register_layer_wait(block)


def _build_sharding_binding(parallel: ModuleType) -> tuple[object, object]:
    original_shard = parallel.fully_shard

    @wraps(original_shard)
    def shard(module: nn.Module, **kwargs: object) -> nn.Module:
        # VeOmni omits reshard_after_forward on the root module so fused loss
        # kernels keep unsharded lm_head storage until backward.
        kwargs.setdefault("reshard_after_forward", False)
        return fine_grained_fully_shard(module, **kwargs)  # type: ignore[arg-type,return-value]

    return original_shard, shard


def _build_parallelize_binding(
    parallel: ModuleType,
    parallel_state_mod: ModuleType,
    fsdp_config: VeOmniFSDPConfigProtocol,
    a2a_tracker: _ExpertA2ATracker,
) -> tuple[object, object]:
    original = parallel.parallelize_model_fsdp2
    call_signature = signature(original)

    @wraps(original)
    def parallelize(*args: object, **kwargs: object) -> nn.Module:
        bound = call_signature.bind(*args, **kwargs)
        bound.apply_defaults()
        arguments = bound.arguments
        if arguments.get("extra_parallel_only"):
            raise ValueError("fsdp_config.extra_parallel_only is not supported with fsdp_mode='turbo_fsdp2'.")
        if arguments.get("expert_weight_fp8_all_gather"):
            raise ValueError("fsdp_config.expert_weight_fp8_all_gather is not supported with fsdp_mode='turbo_fsdp2'.")
        compile_cfg = arguments["kwargs"].get("compile_config")
        if getattr(compile_cfg, "enable", False):
            raise ValueError("torch_compile is not supported with fsdp_mode='turbo_fsdp2'.")
        # Skip VeOmni's 1-block prefetch so FSDPTurbo owns the full prefetch schedule.
        arguments["kwargs"]["enable_forward_prefetch"] = False
        result = original(*bound.args, **bound.kwargs)
        result.set_reshard_after_backward(fsdp_config.reshard_after_backward)
        _configure_model_prefetch_and_a2a(
            result,
            parallel=parallel,
            parallel_state=parallel_state_mod.get_parallel_state(),
            fsdp_config=fsdp_config,
            a2a_tracker=a2a_tracker,
        )
        return result

    return original, parallelize


def _build_moe_all_to_all_binding(
    moe_layer_mod: ModuleType,
    a2a_tracker: _ExpertA2ATracker,
) -> tuple[object, object]:
    original_all_to_all = moe_layer_mod.all_to_all

    @wraps(original_all_to_all)
    def wrapped_all_to_all(*args: object, **kwargs: object) -> object:
        output = original_all_to_all(*args, **kwargs)
        a2a_tracker.on_all_to_all()
        return output

    return original_all_to_all, wrapped_all_to_all


class VeOmniFSDPTurboAdapter:
    """Manage reversible FSDPTurbo bindings on VeOmni modules."""

    def __init__(
        self,
        *,
        fsdp: bool = True,
        fsdp_config: Optional[VeOmniFSDPConfigProtocol] = None,
    ) -> None:
        """Initialize an inactive VeOmni adapter without importing VeOmni.

        Args:
            fsdp: Whether FSDPTurbo FSDP2 bindings are enabled.
            fsdp_config: Optional VeOmni ``FSDPConfig`` holding ``fsdp_turbo`` options.
        """
        self._replacements: list[tuple[object, object]] = []
        self._bound_targets: tuple[str, ...] = ()
        self._a2a_tracker = _ExpertA2ATracker()
        self.fsdp = fsdp
        self.fsdp_config = fsdp_config

    @property
    def is_patched(self) -> bool:
        """Return whether this adapter currently owns active VeOmni bindings."""
        return bool(self._replacements)

    @property
    def bound_targets(self) -> tuple[str, ...]:
        """Return the fully qualified VeOmni module attributes rebound by this adapter."""
        return self._bound_targets

    def patch(self) -> "VeOmniFSDPTurboAdapter":
        """Apply FSDPTurbo sharding (custom mode) and prefetch/MoE bindings to VeOmni.

        Returns:
            This adapter instance. Repeated calls while active are idempotent.

        Raises:
            RuntimeError: If another VeOmni adapter is already active on target functions.
            ValueError: If the supplied ``fsdp_config`` contains invalid or unsupported options.
        """
        if self.is_patched or not self.fsdp:
            return self
        effective_config: VeOmniFSDPConfigProtocol = (
            self.fsdp_config if self.fsdp_config is not None else _DefaultFSDPConfig()
        )
        _validate_fsdp_config(effective_config)

        parallel = import_module("veomni.distributed.torch_parallelize")
        parallel_state_mod = import_module("veomni.distributed.parallel_state")

        replacements: list[tuple[object, object]] = [
            _build_parallelize_binding(parallel, parallel_state_mod, effective_config, self._a2a_tracker),
        ]
        if getattr(effective_config.fsdp_turbo, "fsdp_implementation", "native") == "custom":
            replacements.insert(0, _build_sharding_binding(parallel))
        if effective_config.fsdp_turbo.prefetch_wait_a2a:
            moe_layer_mod = import_module("veomni.distributed.moe.moe_layer")
            replacements.append(_build_moe_all_to_all_binding(moe_layer_mod, self._a2a_tracker))

        for original, _ in replacements:
            self._check_binding_owner(original)
        for _, wrapper in replacements:
            if callable(wrapper):
                setattr(wrapper, "_fsdp_turbo_veomni_adapter", self)

        self._bound_targets = self._replace_module_references(replacements)
        self._replacements = replacements
        return self

    @staticmethod
    def _check_binding_owner(function: object) -> None:
        if getattr(function, "_fsdp_turbo_veomni_adapter", None) is not None:
            raise RuntimeError("A VeOmni FSDPTurbo adapter is already active.")
        if getattr(function, "_hyper_veomni_adapter", None) is not None:
            raise RuntimeError("A VeOmni HyperParallel adapter is already active.")

    @staticmethod
    def _replace_module_references(replacements: list[tuple[object, object]]) -> tuple[str, ...]:
        targets: list[str] = []
        for module in _loaded_veomni_modules():
            for name, value in tuple(vars(module).items()):
                for original, replacement in replacements:
                    if value is original:
                        setattr(module, name, replacement)
                        targets.append(f"{module.__name__}.{name}")
                        break
        return tuple(targets)

    def unpatch(self) -> None:
        """Restore VeOmni module bindings owned by this adapter and clear hook state."""
        self._replace_module_references([(wrapper, original) for original, wrapper in self._replacements])
        self._a2a_tracker.reset()
        self._replacements = []
        self._bound_targets = ()

    def __enter__(self) -> "VeOmniFSDPTurboAdapter":
        """Enter a non-nested patched context."""
        if self.is_patched:
            raise RuntimeError("The adapter is already patched; nested contexts are unsupported.")
        return self.patch()

    def __exit__(self, exc_type: object, exc_value: object, traceback: object) -> None:
        """Restore VeOmni bindings on scope exit."""
        del exc_type, exc_value, traceback
        self.unpatch()


_ADAPTER = VeOmniFSDPTurboAdapter()


def apply_fsdp_turbo_patch(
    model_config: Optional[VeOmniModelConfigProtocol] = None,
    *,
    for_inference: bool = False,
) -> VeOmniFSDPTurboAdapter:
    """Apply FSDPTurbo bindings once before constructing VeOmni model runtimes.

    Args:
        model_config: Optional VeOmni ``ModelArguments`` instance.
        for_inference: Whether the caller is initializing an inference runtime.

    Returns:
        The singleton ``VeOmniFSDPTurboAdapter`` instance.

    Raises:
        ValueError: If options are invalid or inference mode is requested for ``turbo_fsdp2``.
        RuntimeError: If an active patch is reconfigured without calling ``remove_fsdp_turbo_patch``.
    """
    if model_config is not None:
        config = model_config.accelerator.fsdp_config
        fsdp = config.fsdp_mode == "turbo_fsdp2"
        if for_inference and fsdp:
            raise ValueError("FSDPTurbo VeOmni integration supports training only.")
        if fsdp:
            _validate_model_config(model_config)
        selected_config: Optional[VeOmniFSDPConfigProtocol] = config if fsdp else None
        if _ADAPTER.is_patched and _ADAPTER.fsdp != fsdp:
            raise RuntimeError("Remove the existing FSDPTurbo patch before changing backend selection.")
        if _ADAPTER.is_patched and _ADAPTER.fsdp_config != selected_config:
            raise RuntimeError("Remove the existing FSDPTurbo patch before changing FSDP options.")
        _ADAPTER.fsdp = fsdp
        _ADAPTER.fsdp_config = selected_config
        if not fsdp:
            return _ADAPTER
    return _ADAPTER.patch()


def remove_fsdp_turbo_patch() -> None:
    """Restore all VeOmni module bindings owned by the default FSDPTurbo adapter."""
    _ADAPTER.unpatch()
