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
"""Shared model-construction and tensor-layout helpers for examples and system tests."""

import logging

import torch
from torch import nn

from fsdp_turbo.utils.log import print_rank

logger = logging.getLogger(__name__)


def set_attn_implementation(model_config, attn_implementation: str) -> None:
    """Stamp ``attn_implementation`` onto a (possibly nested) HF config.

    Args:
        model_config: HuggingFace ``PretrainedConfig`` (possibly multimodal with
            nested ``text_config`` / ``vision_config``).
        attn_implementation: Attention backend name (e.g. ``"flash_attention_2"``).
    """
    for config in (
        model_config,
        getattr(model_config, "text_config", None),
        getattr(model_config, "vision_config", None),
    ):
        if config is not None:
            config._attn_implementation = attn_implementation


def set_fused_overrides(model_config, config) -> None:
    """Propagate fused-operator switches from ``FSDPTurboConfig`` to HF ``model_config``.

    Args:
        model_config: HuggingFace ``PretrainedConfig`` (possibly multimodal with
            nested ``text_config`` / ``vision_config``) to stamp the switches on.
        config: The :class:`~fsdp_turbo.fsdp_turbo_config.FSDPTurboConfig` whose
            ``model`` and ``distributed.cp_plan`` fields are read.
    """
    import dataclasses
    from fsdp_turbo.ops.flash_attn import register_flash_attention

    register_flash_attention()

    sub_configs = [
        model_config,
        getattr(model_config, "text_config", None),
        getattr(model_config, "vision_config", None),
    ]
    if dataclasses.is_dataclass(config.model):
        fused_fields = [f.name for f in dataclasses.fields(config.model) if f.name.startswith("use_fused_")]
    else:
        fused_fields = [k for k in dir(config.model) if k.startswith("use_fused_")]
    for attr in fused_fields:
        val = getattr(config.model, attr, False)
        if val:
            for sub_cfg in sub_configs:
                if sub_cfg is not None:
                    setattr(sub_cfg, attr, val)


def set_num_hidden_layers(model_config, num_hidden_layers):
    """Reduce the language-model layer count on a (possibly nested) config.

    Walks the top-level config plus ``text_config``/``language_config`` (nested
    multimodal configs) and lowers ``num_hidden_layers`` on the first candidate
    that exposes it. No-op when ``num_hidden_layers`` is ``None``.
    """
    if num_hidden_layers is None:
        return False
    if num_hidden_layers <= 0:
        raise ValueError(f"model.num_hidden_layers must be positive, got {num_hidden_layers}.")

    config_candidates = [
        model_config,
        getattr(model_config, "text_config", None),
        getattr(model_config, "language_config", None),
    ]
    for candidate in config_candidates:
        if candidate is not None and hasattr(candidate, "num_hidden_layers"):
            old_num_layers = candidate.num_hidden_layers
            if num_hidden_layers > old_num_layers:
                raise ValueError(
                    f"model.num_hidden_layers={num_hidden_layers} exceeds "
                    f"checkpoint config num_hidden_layers={old_num_layers}."
                )
            candidate.num_hidden_layers = num_hidden_layers
            print_rank(
                logger.info,
                f"> Reduced language layers: {old_num_layers} -> {num_hidden_layers}",
            )
            return True

    raise ValueError("Cannot find num_hidden_layers in model config.")


def split_kv_b_proj_weight(module: torch.nn.Module) -> tuple[torch.Tensor, torch.Tensor]:
    """Split the fused MLA ``kv_b_proj`` weight into absorbed key/value weights.

    ``kv_b_proj.weight`` is ``[num_heads * (qk_nope_head_dim + v_head_dim),
    kv_lora_rank]``. Returns two ``[num_heads, *, kv_lora_rank]`` views so the
    gradients of both accumulate back into the single parameter.
    """
    from torch.distributed.tensor import DTensor

    weight = module.kv_b_proj.weight
    if isinstance(weight, DTensor):
        # Under FSDP2 the parameter is unsharded before forward, so this is a
        # plain tensor by the time we get here. Reshaping a still-sharded
        # DTensor would silently mix rows across heads, so refuse instead.
        raise NotImplementedError(
            "MLA absorbed attention needs an unsharded kv_b_proj.weight, but it is "
            f"still a DTensor with placements {weight.placements}."
        )
    weight = weight.view(module.num_heads, module.qk_nope_head_dim + module.v_head_dim, module.kv_lora_rank)
    return torch.split(weight, [module.qk_nope_head_dim, module.v_head_dim], dim=1)


def convert_model_dtype(model, dtype):
    """Cast all model parameters and buffers to ``dtype`` in place.

    Only floating-point tensors are cast: integer buffers (e.g. the PLE
    ngram hash buffers ``layer_multipliers`` / ``ngram_heads_vocab_sizes`` /
    ``ngram_heads_offsets``, values ~2.4e13 which do not survive a bf16
    round-trip) must keep their exact ``torch.long`` values, otherwise the
    ngram-id construction silently looks up the wrong embedding rows.
    """
    for param in model.parameters():
        if param.data.dtype.is_floating_point:
            param.data = param.data.to(dtype)
    for buffer in model.buffers():
        if buffer.data.dtype.is_floating_point:
            buffer.data = buffer.data.to(dtype)


def init_submodule_weights(submodule, name="submodule"):
    """Randomly initialize the parameters of a materialized submodule."""
    init_fn = getattr(submodule, "_init_weights", None)
    if init_fn is not None:
        submodule.apply(init_fn)
        print_rank(
            logger.info,
            f"> Initialized {name} via {type(submodule).__name__}._init_weights.",
        )
        return

    print_rank(
        logger.warning,
        f"> {type(submodule).__name__} has no _init_weights; falling back to generic init for {name}.",
    )
    std = getattr(getattr(submodule, "config", None), "initializer_range", None) or 0.02
    for module in submodule.modules():
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=std)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=std)
            if module.padding_idx is not None:
                with torch.no_grad():
                    module.weight[module.padding_idx].zero_()
        elif isinstance(module, nn.LayerNorm):
            if module.weight is not None:
                nn.init.ones_(module.weight)
            if module.bias is not None:
                nn.init.zeros_(module.bias)


def _dense_strides(shape: tuple[int, ...]) -> tuple[int, ...]:
    """Row-major (C-order) strides for ``shape``."""
    strides = []
    running = 1
    for size in reversed(shape):
        strides.append(running)
        running *= size
    return tuple(reversed(strides))


def canonical_contiguous(tensor: torch.Tensor) -> torch.Tensor:
    """Return ``tensor`` with canonical contiguous strides.

    ``Tensor.contiguous()`` only materializes a dense copy when PyTorch reports
    the tensor as non-contiguous. Slices that only shrink a size-1 outer
    dimension stay "contiguous" for PyTorch even though their strides still
    span the parent tensor, and CANN kernels inspect the raw strides and reject
    that layout (e.g. ``key only support non-contiguous tensor on the 0-axis
    with PA_BSND layout``). Compare the full stride tuple so every such view is
    densified.
    """
    tensor = tensor.contiguous()
    if tensor.dim() == 0 or tensor.numel() == 0:
        return tensor
    if tensor.stride() == _dense_strides(tensor.shape):
        return tensor
    return tensor.reshape(-1).clone().view(tensor.shape)
