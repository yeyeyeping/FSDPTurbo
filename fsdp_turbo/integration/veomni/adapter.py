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

import sys
from functools import wraps
from importlib import import_module
from inspect import signature
from types import ModuleType

from torch import nn
from torch.utils.hooks import RemovableHandle
from typing_extensions import Self

from fsdp_turbo.distributed.expert_parallel.utils import record_last_expert_a2a_event
from fsdp_turbo.distributed.fine_grained_fully_shard import fully_shard as fine_grained_fully_shard
from fsdp_turbo.distributed.fully_shard_parallel.prefetch import configure_prefetch_and_a2a
from fsdp_turbo.integration.veomni.config import (
    DefaultFSDPConfig,
    VeOmniFSDPConfigProtocol,
    VeOmniModelConfigProtocol,
    validate_fsdp_config,
    validate_model_config,
)
from fsdp_turbo.integration.veomni.quant import (
    apply_veomni_quantization_plan,
    install_turbo_moe_forwards,
    parse_quantization_plan,
    restore_turbo_moe_forwards,
)
from fsdp_turbo.integration.veomni.topology import build_veomni_prefetch_groups


def _loaded_veomni_modules() -> list[ModuleType]:
    return [
        module
        for name, module in tuple(sys.modules.items())
        if (name == "veomni" or name.startswith("veomni.")) and module is not None
    ]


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
    hook_handles: list[RemovableHandle],
    saved_moe_forwards: list[tuple[nn.Module, bool, object]],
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
        compile_cfg = arguments.get("compile_config", arguments["kwargs"].get("compile_config"))
        if getattr(compile_cfg, "enable", False):
            raise ValueError("torch_compile is not supported with fsdp_mode='turbo_fsdp2'.")

        options = fsdp_config.fsdp_turbo
        quant_plan = parse_quantization_plan(getattr(options, "quantization_plan", None))
        quantized_experts: list[nn.Module] = []
        if quant_plan is not None:
            model_arg = arguments.get("model") if "model" in arguments else (bound.args[0] if bound.args else None)
            if isinstance(model_arg, nn.Module):
                quantized_experts = apply_veomni_quantization_plan(model_arg, quant_plan)

        # Skip VeOmni's 1-block prefetch so FSDPTurbo owns the full prefetch schedule.
        arguments["kwargs"]["enable_forward_prefetch"] = False
        result = original(*bound.args, **bound.kwargs)
        result.set_reshard_after_backward(fsdp_config.reshard_after_backward)

        parallel_state = parallel_state_mod.get_parallel_state()
        if quantized_experts:
            saved_moe_forwards.extend(
                install_turbo_moe_forwards(
                    quantized_experts,
                    parallel_state=parallel_state,
                )
            )

        effective_fwd = 0 if not fsdp_config.forward_prefetch else options.forward_prefetch_depth
        track_experts = options.prefetch_wait_a2a or options.backward_prefetch_on_moe_input
        groups = build_veomni_prefetch_groups(
            result,
            parallel_state=parallel_state,
            track_experts=track_experts,
            find_moe_blocks=options.backward_prefetch_on_moe_input,
        )
        hook_handles.extend(
            configure_prefetch_and_a2a(
                result,
                groups,
                forward_prefetch_depth=effective_fwd,
                backward_prefetch_depth=options.backward_prefetch_depth,
                prefetch_wait_a2a=options.prefetch_wait_a2a,
                backward_prefetch_on_moe_input=options.backward_prefetch_on_moe_input,
                record_expert_forward_a2a=True,
            )
        )
        return result

    return original, parallelize


class VeOmniFSDPTurboAdapter:
    """Manage reversible FSDPTurbo bindings on VeOmni modules."""

    def __init__(
        self,
        *,
        fsdp: bool = True,
        fsdp_config: VeOmniFSDPConfigProtocol | None = None,
    ) -> None:
        """Initialize an inactive VeOmni adapter without importing VeOmni.

        Args:
            fsdp: Whether FSDPTurbo FSDP2 bindings are enabled.
            fsdp_config: Optional VeOmni ``FSDPConfig`` holding ``fsdp_turbo`` options.
        """
        self._replacements: list[tuple[object, object]] = []
        self._bound_targets: tuple[str, ...] = ()
        self._hook_handles: list[RemovableHandle] = []
        self._saved_moe_forwards: list[tuple[nn.Module, bool, object]] = []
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
            self.fsdp_config if self.fsdp_config is not None else DefaultFSDPConfig()
        )
        validate_fsdp_config(effective_config)

        parallel = import_module("veomni.distributed.torch_parallelize")
        parallel_state_mod = import_module("veomni.distributed.parallel_state")

        replacements: list[tuple[object, object]] = [
            _build_parallelize_binding(
                parallel,
                parallel_state_mod,
                effective_config,
                self._hook_handles,
                self._saved_moe_forwards,
            ),
        ]
        if getattr(effective_config.fsdp_turbo, "fsdp_implementation", "native") == "custom":
            replacements.insert(0, _build_sharding_binding(parallel))

        for original, _ in replacements:
            self._check_binding_owner(original)
        for _, wrapper in replacements:
            if callable(wrapper):
                wrapper._fsdp_turbo_veomni_adapter = self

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
        restore_turbo_moe_forwards(self._saved_moe_forwards)
        for handle in self._hook_handles:
            handle.remove()
        self._hook_handles.clear()
        record_last_expert_a2a_event(None, None)  # type: ignore[arg-type]
        self._replacements = []
        self._bound_targets = ()

    def __enter__(self) -> Self:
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
    model_config: VeOmniModelConfigProtocol | None = None,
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
            validate_model_config(model_config)
        selected_config: VeOmniFSDPConfigProtocol | None = config if fsdp else None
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
