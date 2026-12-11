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
"""Configuration protocols, defaults, and validators for VeOmni integration."""

from dataclasses import dataclass, field
from typing import Any, Literal, Protocol

from fsdp_turbo.integration.veomni.quant import (
    parse_quantization_plan,
    validate_veomni_quant_compatibility,
)


class FSDPTurboOptionsProtocol(Protocol):
    """Configuration surface exposed under ``fsdp_config.fsdp_turbo``."""

    fsdp_implementation: Literal["native", "custom"]
    forward_prefetch_depth: int
    backward_prefetch_depth: int
    prefetch_wait_a2a: bool
    backward_prefetch_on_moe_input: bool
    quantization_plan: dict[str, Any] | None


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
class DefaultTurboOptions:
    """Fallback FSDPTurbo options when none are provided explicitly."""

    fsdp_implementation: Literal["native", "custom"] = "native"
    forward_prefetch_depth: int = 1
    backward_prefetch_depth: int = 1
    prefetch_wait_a2a: bool = False
    backward_prefetch_on_moe_input: bool = False
    quantization_plan: dict[str, Any] | None = None


@dataclass(frozen=True)
class DefaultFSDPConfig:
    """Fallback VeOmni FSDP config used when patching without a model config."""

    fsdp_mode: str = "turbo_fsdp2"
    reshard_after_forward: bool = True
    reshard_after_backward: bool = True
    forward_prefetch: bool = True
    extra_parallel_only: bool = False
    low_precision_reduce_scatter_comm: bool = False
    expert_weight_fp8_all_gather: bool = False
    fsdp_turbo: DefaultTurboOptions = field(default_factory=DefaultTurboOptions)


def validate_fsdp_config(fsdp_config: VeOmniFSDPConfigProtocol) -> None:
    """Validate FSDPTurbo-specific FSDP options and unsupported flag combinations."""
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
    parse_quantization_plan(getattr(options, "quantization_plan", None))


def validate_model_config(model_config: VeOmniModelConfigProtocol) -> None:
    """Validate VeOmni accelerator and FSDP settings for ``turbo_fsdp2`` training."""
    accelerator = model_config.accelerator
    fsdp_config = accelerator.fsdp_config
    validate_fsdp_config(fsdp_config)
    if accelerator.init_device != "meta":
        raise ValueError("Please use model.accelerator.init_device: meta for turbo_fsdp2 training.")
    compile_cfg = getattr(accelerator, "torch_compile", None)
    if getattr(compile_cfg, "enable", False):
        raise ValueError("torch_compile is not supported with fsdp_mode='turbo_fsdp2'.")
    options = fsdp_config.fsdp_turbo
    quant_plan = parse_quantization_plan(getattr(options, "quantization_plan", None))
    validate_veomni_quant_compatibility(model_config, quant_plan)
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
