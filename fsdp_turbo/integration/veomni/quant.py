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
"""Thin VeOmni bridge for FSDPTurbo's ``QuantizeConfig`` plans and MoE expert forwards."""

from collections.abc import Mapping, Sequence
from dataclasses import replace
from typing import Any

import torch
import torch.distributed as dist
from torch import nn
from torch.distributed.tensor import DTensor

from fsdp_turbo.distributed.expert_parallel.expert_parallel import (
    bind_experts_forward,
    restore_experts_forward,
)
from fsdp_turbo.fsdp_turbo_config import QuantizeConfig, _dict_to_dataclass
from fsdp_turbo.quantization import apply_quantization_plan

_VEOMNI_QUANTIZING_MOE_IMPLS = frozenset({"qat", "deepgemm", "torchao", "torchao_ascend", "turbo"})
# Turbo-only or low-precision communication fields not exposed to VeOmni;
# clamped internally to VeOmni-safe defaults (and rejected if explicitly passed).
_VEOMNI_UNSUPPORTED_PLAN_FIELDS = frozenset(
    {
        "enable_fsdp_low_precision_all_gather",
        "fsdp_low_precision_all_gather_mode",
        "fsdp_world_size",
        "quant_gmm",
        "gemm_gradient_accumulation_fusion",
    }
)

restore_turbo_moe_forwards = restore_experts_forward


def parse_quantization_plan(raw_plan: Mapping[str, Any] | QuantizeConfig | None) -> QuantizeConfig | None:
    """Convert a VeOmni ``fsdp_turbo.quantization_plan`` mapping via FSDPTurbo's ``QuantizeConfig``.

    Fields not yet supported in VeOmni (low-precision FSDP all-gather and
    Turbo-only GMM flags) are not exposed to VeOmni; they are rejected if
    explicitly passed in a mapping and clamped internally to safe defaults.

    Args:
        raw_plan: Optional mapping or ``QuantizeConfig`` instance.

    Returns:
        Normalized ``QuantizeConfig`` when ``quant_recipe`` is set, otherwise ``None``.

    Raises:
        TypeError: If ``raw_plan`` is neither ``None``, a mapping, nor ``QuantizeConfig``.
        ValueError: If unsupported VeOmni keys or invalid plan options are supplied.
    """
    if raw_plan is None:
        return None
    if isinstance(raw_plan, QuantizeConfig):
        plan = replace(raw_plan)
    elif isinstance(raw_plan, Mapping):
        if not raw_plan:
            return None
        unsupported = sorted(set(raw_plan) & _VEOMNI_UNSUPPORTED_PLAN_FIELDS)
        if unsupported:
            raise ValueError(f"Unsupported option(s) in VeOmni fsdp_turbo.quantization_plan: {unsupported}.")
        normalized = dict(raw_plan)
        normalized["enable_fsdp_low_precision_all_gather"] = False
        normalized["fsdp_world_size"] = 1
        plan = _dict_to_dataclass(QuantizeConfig, normalized)
    else:
        raise TypeError("fsdp_turbo.quantization_plan must be a mapping or null.")

    if plan.quant_recipe is None:
        return None
    plan.enable_fsdp_low_precision_all_gather = False
    plan.fsdp_world_size = 1
    plan.quant_gmm = False
    plan.gemm_gradient_accumulation_fusion = False
    plan._recompute_aware = False
    plan.validate()
    return plan


def _extract_selection_impls(selection: object) -> tuple[str | None, list[str]]:
    if selection is None:
        return None, []
    if isinstance(selection, str):
        return selection, []
    if isinstance(selection, Mapping):
        base = selection.get("name") or selection.get("impl")
        overrides = [
            entry.get("name") or entry.get("impl")
            for entry in selection.get("overrides", ())
            if isinstance(entry, Mapping) and (entry.get("name") or entry.get("impl"))
        ]
        return base, overrides
    base = getattr(selection, "name", None) or getattr(selection, "impl", None)
    overrides = [
        override_impl
        for entry in (getattr(selection, "overrides", ()) or ())
        if (override_impl := getattr(entry, "name", None) or getattr(entry, "impl", None)) is not None
    ]
    return base, overrides


def validate_veomni_quant_compatibility(model_config: object, plan: QuantizeConfig | None) -> None:
    """Ensure VeOmni's native low-precision ops and LoRA do not conflict with ``quantization_plan``."""
    if plan is None:
        return
    if getattr(model_config, "lora_config", None):
        raise ValueError("fsdp_turbo.quantization_plan cannot be combined with model.lora_config.")

    ops_impl = getattr(model_config, "ops_implementation", None)
    if ops_impl is None:
        return

    converters = plan.converters or []
    if any(name.startswith("quantize.linear.") for name in converters):
        for field_name in ("linear_implementation", "gated_mlp_implementation"):
            base, overrides = _extract_selection_impls(getattr(ops_impl, field_name, None))
            invalid = [name for name in (base, *overrides) if name is not None and name != "eager"]
            if invalid:
                raise ValueError(
                    f"fsdp_turbo.quantization_plan linear converters require {field_name}='eager' "
                    f"(or unset); got {invalid!r}."
                )

    if any(name.startswith("quantize.moe.") for name in converters):
        base, overrides = _extract_selection_impls(getattr(ops_impl, "moe_implementation", None))
        invalid = [name for name in (base, *overrides) if name in _VEOMNI_QUANTIZING_MOE_IMPLS]
        if invalid:
            raise ValueError(
                "fsdp_turbo.quantization_plan MoE converters cannot be combined with VeOmni quantizing "
                f"moe_implementation={invalid!r}; use 'fused_npu' or 'eager'."
            )


def apply_veomni_quantization_plan(model: nn.Module, plan: QuantizeConfig) -> list[nn.Module]:
    """Run FSDPTurbo's ``apply_quantization_plan`` before FSDP wrapping and collect MoE targets.

    Args:
        model: Unsharded VeOmni model (may reside on ``meta`` device).
        plan: Validated FSDPTurbo ``QuantizeConfig`` (with LP-AG disabled internally).

    Returns:
        List of MoE expert modules converted by ``quantize.moe.*``.

    Raises:
        RuntimeError: If a ``quantize.moe.*`` converter was configured but matched no modules.
        ValueError: If a converted expert module does not expose merged ``gate_up_proj``/``down_proj``.
    """
    apply_quantization_plan(model, plan, efsdp_size=1, weight_quant_fn=None)

    has_moe_converter = any(name.startswith("quantize.moe.") for name in (plan.converters or []))
    quantized_experts: list[nn.Module] = []
    for fqn, module in model.named_modules():
        if getattr(module, "_quant_config", None) is not None and callable(getattr(module, "experts_forward", None)):
            if not (hasattr(module, "gate_up_proj") and hasattr(module, "down_proj")):
                raise ValueError(
                    f"Quantized MoE expert module {fqn!r} must expose merged 'gate_up_proj' and 'down_proj' weights."
                )
            quantized_experts.append(module)

    if has_moe_converter and not quantized_experts:
        raise RuntimeError(
            "fsdp_turbo.quantization_plan configured MoE converters but matched 0 expert modules; "
            "check quant_apply_modules patterns."
        )
    return quantized_experts


def _resolve_ep_group(parallel_state: object) -> object | None:
    ep_enabled = bool(getattr(parallel_state, "ep_enabled", False))
    if not ep_enabled:
        extra_enabled = getattr(parallel_state, "extra_parallel_enabled", None)
        ep_enabled = bool(callable(extra_enabled) and extra_enabled("ep"))
    if not ep_enabled:
        return None
    ep_group = getattr(parallel_state, "ep_group", None)
    if ep_group is None or dist.get_world_size(ep_group) <= 1:
        return None
    return ep_group


def _resolve_compute_device(parallel_state: object, fallback_device: torch.device) -> torch.device:
    if fallback_device.type not in ("cpu", "meta"):
        return fallback_device
    device_mesh = getattr(parallel_state, "device_mesh", None)
    mesh_device_type = getattr(device_mesh, "device_type", None)
    if isinstance(mesh_device_type, str) and mesh_device_type not in ("cpu", "meta"):
        if mesh_device_type == "npu" and hasattr(torch, "npu") and torch.npu.is_available():
            return torch.device("npu", torch.npu.current_device())
        if mesh_device_type == "cuda" and torch.cuda.is_available():
            return torch.device("cuda", torch.cuda.current_device())
        return torch.device(mesh_device_type)
    return fallback_device


def install_turbo_moe_forwards(
    expert_modules: Sequence[nn.Module],
    *,
    parallel_state: object,
    reuse_dispatch_splits: bool = True,
) -> list[tuple[nn.Module, bool, object]]:
    """Reversibly bind FSDPTurbo's quantized MoE forward onto VeOmni-sharded expert modules.

    Args:
        expert_modules: Converted MoE expert modules returned by
            :func:`apply_veomni_quantization_plan`.
        parallel_state: Active VeOmni ``ParallelState`` instance.
        reuse_dispatch_splits: Whether EP dispatch caches split sizes for recompute.

    Returns:
        List of ``(module, had_instance_forward, previous_forward)`` tuples for
        exact restoration via :func:`restore_turbo_moe_forwards`.
    """
    ep_group = _resolve_ep_group(parallel_state)
    quantization_options = {
        "enable_lp_all_gather": False,
        "fsdp_world_size": 1,
        "weight_quant_fn": None,
    }
    saved: list[tuple[nn.Module, bool, object]] = []
    for module in expert_modules:
        local_weight = (
            module.gate_up_proj.to_local() if isinstance(module.gate_up_proj, DTensor) else module.gate_up_proj
        )
        device = _resolve_compute_device(parallel_state, local_weight.device)
        saved.extend(
            bind_experts_forward(
                [module],
                ep_group=ep_group,
                device=device,
                quantization_options=quantization_options,
                reuse_dispatch_splits=reuse_dispatch_splits,
            )
        )
    return saved
