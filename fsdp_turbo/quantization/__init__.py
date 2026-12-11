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
# Copyright (c) Meta Platforms, Inc. and affiliates.

"""Framework quantization entry points.

This package owns framework-level quantization conversion and activates
torchao-ascend (Python package: torchao_ascend) for public quantization APIs. Operator wrappers
import their quantization dependencies lazily so unrelated operations stay
importable when the optional quantization stack is absent.

Importing this package activates torchao-ascend (idempotent) and mounts the
framework-owned feature packages (mxfp8/mxfp8_qat/w4a16/w4a8) into torchao
before their config classes are imported. W8A16 QAT is served by the
mxfp8_qat feature (``MXFP8LinearQATConfig`` / ``MXFP8GMMQATConfig`` with
``weight_only=True``). torchao-ascend owns quantize_
handlers and numerical kernels; converted experts provide experts_forward
and the distributed package wraps them with EP transport.

Non-quantized training works without torchao/torchao-ascend installed: every
torchao import below is guarded and the quantization entry points raise a
clear RuntimeError if a quantized plan is applied without the stack.
"""

from typing import Callable, Optional

import torch
from torch import nn


try:
    import torchao_ascend as _torchao_backend  # noqa: F401  activates NPU patches + feature mounts

    from torchao.quantization import quantize_

    from torchao.mxfp8 import (
        MXFP8GMMConfig,
        MXFP8LinearConfig,
        moe_filter_fn as mxfp8_moe_filter_fn,
        module_filter_fn as mxfp8_module_filter_fn,
    )

    from torchao.mxfp8_qat import (
        MXFP8GMMQATConfig,
        MXFP8LinearQATConfig,
        mxfp8_gmm_qat_filter_fn,
        mxfp8_linear_qat_filter_fn,
    )

    from torchao.w4a16 import (
        W4A16LinearConfig,
        W4A16GMMConfig,
        w4a16_module_filter_fn,
        w4a16_moe_filter_fn,
    )

    from torchao.w4a8 import W4A8QATConfig, w4a8_moe_filter

    from torchao.core.config import AOBaseConfig

    _TORCHAO_AVAILABLE = True
except ImportError:  # pragma: no cover - exercised only without torchao
    _TORCHAO_AVAILABLE = False
    quantize_ = None
    MXFP8GMMConfig = None
    MXFP8LinearConfig = None
    mxfp8_moe_filter_fn = None
    mxfp8_module_filter_fn = None
    MXFP8LinearQATConfig = None
    MXFP8GMMQATConfig = None
    mxfp8_linear_qat_filter_fn = None
    mxfp8_gmm_qat_filter_fn = None
    W4A8QATConfig = None
    w4a8_moe_filter = None
    W4A16LinearConfig = None
    W4A16GMMConfig = None
    w4a16_module_filter_fn = None
    w4a16_moe_filter_fn = None
    AOBaseConfig = None

try:
    from torchao.distributed import (
        PreQuantWeight,
        PostQuantWeight,
        MXFP8WeightPhase,
        ensure_mxfp8_backward_phase,
        mark_module_for_recompute,
        mxfp8_recompute_context,
        register_recompute_aware_group,
        resolve_live_post_quant_weight,
        select_recompute_aware_phase,
    )
except ImportError:
    # Keep cache and non-quantized entry points available without the backend.
    pass

from fsdp_turbo.fsdp_turbo_config import QuantizeConfig
from fsdp_turbo.quantization.cache import cached_weight_quant, clear_weight_cache, hook_optimizer_step


class ModelConvertersContainer:
    """Apply a quantization plan through the registered torchao-ascend handlers."""

    def __init__(self, config: QuantizeConfig) -> None:
        self.config = config

    def convert(self, model: nn.Module) -> None:
        """Quantize matching modules in place, in the plan's converter order."""
        apply_quantization_plan(model, self.config)


def build_model_converter(config: QuantizeConfig) -> ModelConvertersContainer:
    """Keep build_model_converter(plan).convert(model) available to callers."""
    return ModelConvertersContainer(config)


def quant_experts_activation(
    quant_config: AOBaseConfig,
    intermediate_hidden_states: torch.Tensor,
) -> torch.Tensor:
    """W4A16 MoE expert activation (the ``quant_config is not None`` branch)."""
    # Lazy import: dispatcher and quantization reference each other, so they
    # must not import each other at module load time
    from fsdp_turbo.ops.moe import swiglu

    return swiglu(intermediate_hidden_states, dim=-1)


def quant_experts_forward(
    weight_owner: torch.nn.Module,
    hidden_states: torch.Tensor,
    split_list: torch.Tensor,
    gate_up_weights: torch.Tensor,
    down_weights: torch.Tensor,
    activation_fn: Callable[[torch.Tensor], torch.Tensor],
    prepare_down_fn: Optional[Callable] = None,
) -> torch.Tensor:
    """Run the converted experts' quantized projections (the ``quant_config is not None`` branch).

    ``weight_owner.experts_forward`` only exists on experts converted by the
    quantization stack; the dispatcher owns the activation selection and the
    EP balance hook and hands both over as callbacks.
    """
    from fsdp_turbo.quantization.mx_group_gemm import mx_quant_weight_reuse_enabled

    config = getattr(weight_owner, "_quant_config", None)
    if (
        mx_quant_weight_reuse_enabled()
        and isinstance(config, MXFP8GMMConfig)
        and not config.enable_fsdp_low_precision_all_gather
    ):
        return mx_quant_reuse_weight_experts_forward(
            weight_owner,
            hidden_states,
            split_list,
            gate_up_weights,
            down_weights,
            config=config,
            activation_fn=activation_fn,
            prepare_down_fn=prepare_down_fn,
        )
    return weight_owner.experts_forward(
        hidden_states,
        split_list,
        activation_fn=activation_fn,
        gate_up_weight=gate_up_weights,
        down_weight=down_weights,
        prepare_down_fn=prepare_down_fn,
    )


def mx_quant_reuse_weight_experts_forward(
    weight_owner: torch.nn.Module,
    hidden_states: torch.Tensor,
    split_list: torch.Tensor,
    gate_up_weights: torch.Tensor,
    down_weights: torch.Tensor,
    config: MXFP8GMMConfig,
    activation_fn: Callable[[torch.Tensor], torch.Tensor],
    prepare_down_fn: Optional[Callable] = None,
) -> torch.Tensor:
    """Run MX expert projections through the framework GMM within a chunk pair."""
    from fsdp_turbo.quantization.mx_group_gemm import mx_quant_group_gemm

    group_list = torch.cumsum(split_list, dim=0).to(torch.int64)
    grad_enabled = torch.is_grad_enabled()
    intermediate = mx_quant_group_gemm(
        hidden_states,
        gate_up_weights,
        group_list,
        config,
        grad_enabled=grad_enabled,
        weight_owner=weight_owner,
        weight_attr="gate_up_proj",
    )
    intermediate = activation_fn(intermediate)
    if prepare_down_fn is not None:
        down_weights = prepare_down_fn(down_weights)
    return mx_quant_group_gemm(
        intermediate,
        down_weights,
        group_list,
        config,
        grad_enabled=grad_enabled,
        weight_owner=weight_owner,
        weight_attr="down_proj",
    )


def inject_quant_ep_callbacks(
    quant_config: AOBaseConfig,
    quantization_options: dict | None,
    dispatch_preprocess: Callable,
    alltoall_dispatch: Callable,
    alltoall_combine: Callable,
    fixed_router_fn: Callable,
) -> None:
    """Inject the framework EP dispatch callbacks into a quant config.

    The caller gates on ``quant_config is not None``; configs that do not
    have a ``dispatch_preprocess_fn`` attribute (or already have callbacks
    set) are left untouched.
    """
    if not (
        quant_config is not None
        and hasattr(quant_config, "dispatch_preprocess_fn")
        and quant_config.dispatch_preprocess_fn is None
    ):
        return
    for name, value in (quantization_options or {}).items():
        setattr(quant_config, name, value)
    quant_config.dispatch_preprocess_fn = dispatch_preprocess
    quant_config.alltoall_dispatch_fn = alltoall_dispatch
    quant_config.alltoall_combine_fn = alltoall_combine
    quant_config.fixed_router_fn = fixed_router_fn


__all__ = [
    "PreQuantWeight",
    "PostQuantWeight",
    "MXFP8WeightPhase",
    "ensure_mxfp8_backward_phase",
    "mark_module_for_recompute",
    "mxfp8_recompute_context",
    "register_recompute_aware_group",
    "resolve_live_post_quant_weight",
    "select_recompute_aware_phase",
    "ModelConvertersContainer",
    "build_model_converter",
    "cached_weight_quant",
    "clear_weight_cache",
    "hook_optimizer_step",
    "apply_quantization_plan",
    "get_mxfp8linear_config",
    "AOBaseConfig",
    "W4A16GMMConfig",
    "W4A8QATConfig",
    "quant_experts_activation",
    "quant_experts_forward",
    "inject_quant_ep_callbacks",
]


def _uncached_weight_quant(
    weight: torch.Tensor,
    quantizer: Callable[..., object],
    *args,
    cache_source: torch.Tensor | None = None,
    **kwargs,
):
    """Run ``quantizer`` directly without data-pointer caching (safe for transient FSDP unshards)."""
    del cache_source
    return quantizer(weight, *args, **kwargs)


def get_mxfp8linear_config(plan: QuantizeConfig, *, use_weight_cache: bool = True) -> MXFP8LinearConfig:
    """Translate the YAML ``QuantizeConfig`` into a torchao MXFP8 config."""
    quant_mode = "lp_ag" if plan.enable_fsdp_low_precision_all_gather else "jit_quant"
    weight_quant_fn = cached_weight_quant if use_weight_cache else _uncached_weight_quant

    config = MXFP8LinearConfig(
        quant_format=plan.quant_format,
        block_size=plan.block_size,
        mxfp8_ignored_modules=plan.quant_ignored_modules or [],
        mxfp8_apply_modules=plan.quant_apply_modules or [],
        enable_fsdp_low_precision_all_gather=plan.enable_fsdp_low_precision_all_gather,
        fsdp_low_precision_all_gather_mode=plan.fsdp_low_precision_all_gather_mode,
        fsdp_world_size=plan.fsdp_world_size,
        quant_mode=quant_mode,
        weight_quant_fn=weight_quant_fn,
    )
    config._recompute_aware = plan._recompute_aware
    # Inject the framework EP dispatch callbacks so ``MXFP8GMM.ep_forward_fused``
    # can run the AllToAll transport without importing the training framework.
    from fsdp_turbo.distributed.expert_parallel.dispatcher import (
        dispatch_preprocess,
        alltoall_dispatch,
        alltoall_combine,
    )
    from fsdp_turbo.distributed.expert_parallel.utils import fixed_router_for_debug

    config.dispatch_preprocess_fn = dispatch_preprocess
    config.alltoall_dispatch_fn = alltoall_dispatch
    config.alltoall_combine_fn = alltoall_combine
    config.fixed_router_fn = fixed_router_for_debug
    return config


def apply_quantization_plan(
    model: nn.Module,
    plan: QuantizeConfig,
    *,
    efsdp_size: int = 1,
    use_weight_cache: bool = True,
) -> None:
    """Apply the YAML quantization plan: converter name -> torchao quantize_.

    ``efsdp_size`` is the expert-FSDP parallel size; MoE LP-AG falls back to
    jit_quant when it is <= 1 because the LP-AG weight pair stays empty.
    ``use_weight_cache=False`` disables data-pointer caching for transient
    FSDP unsharded buffers when ``reshard_after_forward=True`` without LP-AG.
    """
    # A present-but-null recipe means training stays bf16; honor the legacy
    # contract where converters are ignored in that case.
    if plan.quant_recipe is None:
        return
    if not _TORCHAO_AVAILABLE:
        raise RuntimeError(
            "Quantized training requires the optional torchao/torchao-ascend packages. "
            "Install torchao (PyPI) and torchao-ascend (from the Ascend/torchao-ascend "
            "repository), or remove `quantization.quantization_plan` from the "
            "config for bf16 training."
        )
    weight_quant_fn = cached_weight_quant if use_weight_cache else _uncached_weight_quant
    for name in plan.converters or []:
        if name == "quantize.linear.mx":
            config = get_mxfp8linear_config(plan, use_weight_cache=use_weight_cache)
            quantize_(model, config, filter_fn=mxfp8_module_filter_fn(config))
        elif name == "quantize.moe.mx":
            config = MXFP8GMMConfig.from_linear(get_mxfp8linear_config(plan, use_weight_cache=use_weight_cache))
            # GMM LP-AG needs the weight pair from expert FSDP hooks; with
            # EFSDP=1 it stays empty, so fall back to jit_quant. The nightly
            # also drives GMM weight wrapping from the flag — clear it too.
            if config.quant_mode == "lp_ag" and efsdp_size <= 1:
                config.quant_mode = "jit_quant"
                config.enable_fsdp_low_precision_all_gather = False
            quantize_(model, config, filter_fn=mxfp8_moe_filter_fn(config))
        elif name == "quantize.linear.w8a16":
            config = MXFP8LinearQATConfig(
                block_size=plan.block_size,
                apply_modules=plan.quant_apply_modules or [],
                ignored_modules=plan.quant_ignored_modules or [],
                weight_only=True,
            )
            quantize_(model, config, filter_fn=mxfp8_linear_qat_filter_fn(config))
        elif name == "quantize.moe.w8a16":
            config = MXFP8GMMQATConfig(
                block_size=plan.block_size,
                apply_modules=plan.quant_apply_modules or [],
                ignored_modules=plan.quant_ignored_modules or [],
                weight_only=True,
            )
            quantize_(model, config, filter_fn=mxfp8_gmm_qat_filter_fn(config))
        elif name in ("quantize.linear.w4a16", "quantize.moe.w4a16"):
            is_moe = name == "quantize.moe.w4a16"
            config_type = W4A16GMMConfig if is_moe else W4A16LinearConfig
            layout_args = {"weight_layout": (plan.extra_args or {}).get("weight_layout", "auto")} if is_moe else {}
            config = config_type(
                block_size=plan.block_size,
                w4a16_apply_modules=plan.quant_apply_modules or [],
                w4a16_ignored_modules=plan.quant_ignored_modules or [],
                weight_fakequant_fn=weight_quant_fn,
                **layout_args,
            )
            if is_moe:
                filter_fn = w4a16_moe_filter_fn(config)
            else:
                filter_fn = w4a16_module_filter_fn(config)
            quantize_(model, config, filter_fn=filter_fn)
        elif name == "quantize.moe.w4a8":
            extra = plan.extra_args or {}
            patterns = [p.replace("{*}", "*") for p in (plan.quant_apply_modules or [])]
            w4a8_config = W4A8QATConfig(
                block_size=plan.block_size,
                quantize_weights=extra.get("quantize_weights", True),
                step=extra.get("w4a8_step", "prepare"),
            )
            w4a8_config._recompute_aware = plan._recompute_aware
            # Count filter matches so a no-op prepare fails loudly; the
            # prepare handler patches every module the filter selects.
            matched = 0
            w4a8_filter = w4a8_moe_filter(*patterns)

            def counting_filter(module, fqn, w4a8_filter=w4a8_filter):
                nonlocal matched
                hit = w4a8_filter(module, fqn)
                matched += hit
                return hit

            quantize_(model, w4a8_config, filter_fn=counting_filter)
            if w4a8_config.step == "prepare" and matched == 0:
                raise RuntimeError(
                    "quantize.moe.w4a8 patched 0 modules; check quant_apply_modules "
                    "patterns and the fused gate_up_proj/down_proj layout."
                )
        else:
            raise ValueError(f"Unknown quantization converter: {name}")
