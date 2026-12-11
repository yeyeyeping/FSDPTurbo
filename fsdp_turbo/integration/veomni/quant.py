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
"""Apply FSDPTurbo ``QuantizeConfig`` plans and MoE expert forwards inside VeOmni."""

import types
from collections.abc import Mapping, Sequence
from dataclasses import fields
from typing import Any

import torch
import torch.distributed as dist
from torch import nn
from torch.distributed.tensor import DTensor

from fsdp_turbo.distributed.expert_parallel.dispatcher import (
    alltoall_combine,
    alltoall_dispatch,
    dispatch_preprocess,
    experts_computation,
)
from fsdp_turbo.distributed.expert_parallel.expert_parallel import get_experts_forward_fn
from fsdp_turbo.distributed.expert_parallel.utils import (
    DISPATCH_SPLIT_POLICY_ATTR,
    DispatchSplitPolicy,
    fixed_router_for_debug,
    get_num_global_tokens_per_local_expert,
    normalize_expert_args,
)
from fsdp_turbo.fsdp_turbo_config import EPPlanConfig, QuantizeConfig
from fsdp_turbo.ops.moe import permute, unpermute
from fsdp_turbo.quantization import (
    _uncached_weight_quant,
    apply_quantization_plan,
    inject_quant_ep_callbacks,
)

SUPPORTED_CONVERTERS = frozenset(
    {
        "quantize.linear.mx",
        "quantize.moe.mx",
        "quantize.linear.w8a16",
        "quantize.moe.w8a16",
        "quantize.linear.w4a16",
        "quantize.moe.w4a16",
        "quantize.moe.w4a8",
    }
)
_SUPPORTED_W4A16_LAYOUTS = frozenset({"auto", "in_first", "out_first"})
_VEOMNI_QUANTIZING_MOE_IMPLS = frozenset({"qat", "deepgemm", "torchao", "torchao_ascend", "turbo"})
_ALLOWED_PLAN_KEYS = frozenset(f.name for f in fields(QuantizeConfig) if f.init)
_W4A16_BLOCK_SIZE = 32


def parse_quantization_plan(raw_plan: Mapping[str, Any] | QuantizeConfig | None) -> QuantizeConfig | None:
    """Validate and normalize a VeOmni ``fsdp_turbo.quantization_plan`` setting.

    Low-precision FSDP all-gather is intentionally disabled in this mode so
    parameters remain plain ``nn.Parameter`` tensors across VeOmni's meta
    materialization, streaming weight load, and DCP checkpointing.

    Args:
        raw_plan: Optional mapping or ``QuantizeConfig`` instance.

    Returns:
        Normalized ``QuantizeConfig`` when ``quant_recipe`` is set, otherwise ``None``.

    Raises:
        ValueError: If keys, converter names, or options are invalid or unsupported.
    """
    if raw_plan is None:
        return None
    if isinstance(raw_plan, QuantizeConfig):
        plan_dict = {f.name: getattr(raw_plan, f.name) for f in fields(QuantizeConfig) if f.init}
    elif isinstance(raw_plan, Mapping):
        if not raw_plan:
            return None
        unknown = sorted(set(raw_plan) - _ALLOWED_PLAN_KEYS)
        if unknown:
            raise ValueError(f"Unknown key(s) in fsdp_turbo.quantization_plan: {unknown}.")
        plan_dict = dict(raw_plan)
    else:
        raise TypeError("fsdp_turbo.quantization_plan must be a mapping or null.")

    if plan_dict.get("quant_recipe") is None:
        return None

    enable_lp_ag = plan_dict.get("enable_fsdp_low_precision_all_gather", False)
    if type(enable_lp_ag) is not bool:
        raise ValueError("fsdp_turbo.quantization_plan.enable_fsdp_low_precision_all_gather must be bool.")
    if enable_lp_ag:
        raise ValueError(
            "fsdp_turbo.quantization_plan.enable_fsdp_low_precision_all_gather is not supported yet; set it to false."
        )
    plan_dict["enable_fsdp_low_precision_all_gather"] = False

    converters = plan_dict.get("converters")
    if not isinstance(converters, list) or not converters or any(not isinstance(c, str) for c in converters):
        raise ValueError("fsdp_turbo.quantization_plan.converters must be a non-empty list of converter names.")
    unsupported = [name for name in converters if name not in SUPPORTED_CONVERTERS]
    if unsupported:
        raise ValueError(f"Unsupported converter(s) in fsdp_turbo.quantization_plan: {unsupported}.")

    block_size = plan_dict.get("block_size", _W4A16_BLOCK_SIZE)
    if type(block_size) is not int or block_size <= 0:
        raise ValueError("fsdp_turbo.quantization_plan.block_size must be a positive integer.")

    extra_args = plan_dict.get("extra_args")
    if extra_args is not None and not isinstance(extra_args, dict):
        raise ValueError("fsdp_turbo.quantization_plan.extra_args must be a mapping or null.")

    if any(name.endswith(".w4a16") for name in converters):
        if block_size != _W4A16_BLOCK_SIZE:
            raise ValueError("W4A16 QAT requires block_size=32.")
        layout = (extra_args or {}).get("weight_layout", "auto")
        if layout not in _SUPPORTED_W4A16_LAYOUTS:
            raise ValueError("W4A16 weight_layout must be auto, in_first, or out_first.")

    plan = QuantizeConfig(**plan_dict)
    plan.enable_fsdp_low_precision_all_gather = False
    plan._recompute_aware = False
    return plan


def _extract_selection_impls(selection: object) -> tuple[str | None, list[str]]:
    """Extract the base impl name and any override impl names from a VeOmni op selection."""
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
    overrides = []
    for entry in getattr(selection, "overrides", ()) or ():
        override_impl = getattr(entry, "name", None) or getattr(entry, "impl", None)
        if override_impl is not None:
            overrides.append(override_impl)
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
    has_linear = any(name.startswith("quantize.linear.") for name in converters)
    has_moe = any(name.startswith("quantize.moe.") for name in converters)

    if has_linear:
        for field_name in ("linear_implementation", "gated_mlp_implementation"):
            base, overrides = _extract_selection_impls(getattr(ops_impl, field_name, None))
            invalid = [name for name in (base, *overrides) if name is not None and name != "eager"]
            if invalid:
                raise ValueError(
                    f"fsdp_turbo.quantization_plan linear converters require {field_name}='eager' "
                    f"(or unset); got {invalid!r}."
                )

    if has_moe:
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
        plan: Validated FSDPTurbo ``QuantizeConfig`` (with LP-AG disabled).

    Returns:
        List of MoE expert modules converted by ``quantize.moe.*``.

    Raises:
        RuntimeError: If a ``quantize.moe.*`` converter was configured but matched no modules.
        ValueError: If a converted expert module does not expose fused ``gate_up_proj``/``down_proj``.
    """
    apply_quantization_plan(model, plan, efsdp_size=1, use_weight_cache=False)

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


def _build_local_quant_experts_forward(*, fused: bool):
    """Build a single-rank (ep_size == 1) quantized MoE forward using FSDPTurbo ``experts_computation``."""

    def local_experts_forward(
        self: nn.Module,
        hidden_states: torch.Tensor,
        top_k_index: torch.Tensor,
        top_k_weights: torch.Tensor,
        **kwargs: object,
    ) -> torch.Tensor:
        del kwargs
        top_k_index, top_k_weights = normalize_expert_args(top_k_index, top_k_weights)
        hidden_states_shape = hidden_states.shape
        hidden_dim = getattr(self, "hidden_dim", None)
        hidden_dim = hidden_states.shape[-1] if hidden_dim is None else hidden_dim
        flat_hidden = hidden_states.reshape(-1, hidden_dim)

        gate_up_proj = self.gate_up_proj.to_local() if isinstance(self.gate_up_proj, DTensor) else self.gate_up_proj
        down_proj = self.down_proj.to_local() if isinstance(self.down_proj, DTensor) else self.down_proj

        if flat_hidden.shape[0] == 0:
            return (flat_hidden + gate_up_proj[:0].sum() + down_proj[:0].sum() + top_k_weights.sum()).view(
                *hidden_states_shape
            )

        num_experts = getattr(self, "num_global_experts", None) or getattr(self, "num_experts", gate_up_proj.shape[0])
        use_fused = fused and flat_hidden.device.type == "npu"
        permuted, row_ids = permute(flat_hidden, top_k_index.to(torch.int32), use_eager=not use_fused)
        if use_fused:
            counts = get_num_global_tokens_per_local_expert(top_k_index, num_experts)
        else:
            counts = torch.bincount(top_k_index.reshape(-1), minlength=num_experts)
        projected = experts_computation(
            permuted,
            counts,
            gate_up_proj,
            down_proj,
            fused=use_fused,
            act_limit=getattr(self, "limit", None),
            act_alpha=getattr(self, "alpha", None),
            quant_config=getattr(self, "_quant_config", None),
            weight_owner=self,
        )
        restored = unpermute(projected, row_ids, probs=top_k_weights, use_eager=not use_fused)
        return restored.view(*hidden_states_shape)

    return local_experts_forward


def _resolve_ep_group(parallel_state: object) -> tuple[object | None, int, int]:
    ep_enabled = bool(getattr(parallel_state, "ep_enabled", False))
    if not ep_enabled:
        extra_enabled = getattr(parallel_state, "extra_parallel_enabled", None)
        ep_enabled = bool(callable(extra_enabled) and extra_enabled("ep"))
    if not ep_enabled:
        return None, 1, 0
    ep_group = getattr(parallel_state, "ep_group", None)
    if ep_group is None:
        return None, 1, 0
    ep_size = dist.get_world_size(ep_group)
    if ep_size <= 1:
        return None, 1, 0
    return ep_group, ep_size, dist.get_rank(ep_group)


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

    VeOmni retains ``ParallelPlan`` weight sharding, FSDP2 wrapping, and weight
    materialization; only ``module.forward`` is swapped to drive FSDPTurbo's
    quantized ``experts_forward`` through either EP ``all2all_experts_forward_fn``
    or single-rank ``experts_computation``.

    Args:
        expert_modules: Converted MoE expert modules returned by
            :func:`apply_veomni_quantization_plan`.
        parallel_state: Active VeOmni ``ParallelState`` instance.
        reuse_dispatch_splits: Whether EP dispatch caches split sizes for recompute.

    Returns:
        List of ``(module, had_instance_forward, previous_forward)`` tuples for
        exact restoration in :func:`restore_turbo_moe_forwards`.
    """
    ep_group, ep_size, ep_rank = _resolve_ep_group(parallel_state)
    dispatch_policy = DispatchSplitPolicy(enabled=reuse_dispatch_splits)
    saved: list[tuple[nn.Module, bool, object]] = []

    for module in expert_modules:
        quant_config = getattr(module, "_quant_config", None)
        if quant_config is not None:
            inject_quant_ep_callbacks(
                quant_config,
                {
                    "enable_lp_all_gather": False,
                    "fsdp_world_size": 1,
                    "weight_quant_fn": _uncached_weight_quant,
                },
                dispatch_preprocess,
                alltoall_dispatch,
                alltoall_combine,
                fixed_router_for_debug,
            )

        local_weight = (
            module.gate_up_proj.to_local() if isinstance(module.gate_up_proj, DTensor) else module.gate_up_proj
        )
        device = _resolve_compute_device(parallel_state, local_weight.device)
        num_global_experts = getattr(module, "num_experts", None) or getattr(
            module, "num_global_experts", int(local_weight.shape[0]) * ep_size
        )
        if num_global_experts % ep_size != 0:
            raise ValueError(f"Number of experts ({num_global_experts}) is not divisible by ep_size ({ep_size}).")
        num_local_experts = num_global_experts // ep_size
        module.num_global_experts = num_global_experts
        module.num_local_experts = num_local_experts
        offset = ep_rank * num_local_experts
        module.local_expert_indices = [offset + idx for idx in range(num_local_experts)]
        module.expert_ids_per_ep_rank = torch.arange(
            num_global_experts,
            dtype=torch.int32,
            device=device,
        ).remainder(num_local_experts)
        setattr(module, DISPATCH_SPLIT_POLICY_ATTR, dispatch_policy)

        had_instance_forward = "forward" in module.__dict__
        saved.append((module, had_instance_forward, module.__dict__.get("forward")))

        use_fused = device.type == "npu"
        if ep_group is not None and ep_size > 1:
            ep_plan = EPPlanConfig(
                dispatcher="all2all",
                use_fused_ops=use_fused,
                use_swiglu=True,
                reuse_dispatch_splits=reuse_dispatch_splits,
            )
            forward_fn = get_experts_forward_fn(
                ep_group=ep_group,
                ep_plan=ep_plan,
                dispatcher="all2all",
                module=module,
            )
        else:
            forward_fn = _build_local_quant_experts_forward(fused=use_fused)
        module.forward = types.MethodType(forward_fn, module)

    return saved


def restore_turbo_moe_forwards(saved: list[tuple[nn.Module, bool, object]]) -> None:
    """Restore original ``forward`` attributes on MoE expert modules patched by the adapter."""
    for module, had_instance_forward, previous_forward in saved:
        if had_instance_forward:
            module.__dict__["forward"] = previous_forward
        else:
            module.__dict__.pop("forward", None)
    saved.clear()
