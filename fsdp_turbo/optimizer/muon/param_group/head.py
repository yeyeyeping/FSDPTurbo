# Copyright (c) 2026, Huawei Technologies Co., Ltd. All rights reserved.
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

"""Packed Q/K/V projections, orthogonalized head by head."""

from __future__ import annotations

import logging
import re
from collections.abc import Mapping, Sequence
from typing import Any

import torch
from torch import nn

from fsdp_turbo.utils.log import print_rank

from ..algorithm import match_update_rms, zeropower_via_newtonschulz5_batched
from .base import MuonParamGroup, NSOptions, ParamSpec, ParamUnit, Update

logger = logging.getLogger(__name__)

_QKV_NAME_RE = re.compile(r"(?:^|\.)(q_proj|k_proj|v_proj)(?:\.weight)?$")
# DeepSeek-V4 / MLA LoRA-up Q: packed [num_heads * head_dim, q_lora_rank].
_Q_B_PROJ_RE = re.compile(r"(?:^|\.)q_b_proj(?:\.weight)?$")
# Lightning Indexer Q uses index_n_heads * index_head_dim, not main attention heads.
_INDEXER_Q_B_PROJ_RE = re.compile(r"(?:^|\.)indexer\.(?:.*\.)?q_b_proj(?:\.weight)?$")


def _qkv_role(name: str) -> str | None:
    """Map a parameter FQN to a QKV role for Per-Head layout.

    Leaf ``q_b_proj`` is treated as packed Q (DeepSeek-V4 / MLA LoRA-up).
    Indexer ``q_b_proj`` is excluded because it uses a separate head layout.
    """
    if _INDEXER_Q_B_PROJ_RE.search(name):
        return None
    if _Q_B_PROJ_RE.search(name):
        return "q_proj"
    match = _QKV_NAME_RE.search(name)
    if match is None:
        return None
    return match.group(1)


def _read_model_config(model: nn.Module) -> Any:
    """Walk wrappers (e.g. FSDPTurbo) to find a model config with head metadata."""
    seen: set[int] = set()
    current: Any = model
    fallback: Any = None
    for _ in range(4):
        if current is None or id(current) in seen:
            break
        seen.add(id(current))
        config = getattr(current, "config", None)
        if config is not None:
            if getattr(config, "num_attention_heads", None) is not None:
                return config
            if fallback is None:
                fallback = config
        current = getattr(current, "model", None)
    return fallback


def resolve_attention_head_dims(
    model: nn.Module,
    *,
    num_attention_heads: int | None = None,
    num_key_value_heads: int | None = None,
    head_dim: int | None = None,
    hidden_size: int | None = None,
) -> tuple[int, int, int]:
    """Return query heads, key/value heads and head width from overrides or model config."""
    config = _read_model_config(model)
    if num_attention_heads is None and config is not None:
        num_attention_heads = getattr(config, "num_attention_heads", None)
    if num_key_value_heads is None and config is not None:
        num_key_value_heads = getattr(config, "num_key_value_heads", None)
    if head_dim is None and config is not None:
        head_dim = getattr(config, "head_dim", None)
    if hidden_size is None and config is not None:
        hidden_size = getattr(config, "hidden_size", None)

    if num_attention_heads is None:
        raise ValueError(
            "num_attention_heads is required for Per-Head Muon "
            "(pass explicitly or set model.config.num_attention_heads)"
        )
    if num_key_value_heads is None:
        num_key_value_heads = num_attention_heads
    if head_dim is None:
        if hidden_size is None:
            raise ValueError("head_dim or hidden_size is required for Per-Head Muon")
        if hidden_size % num_attention_heads != 0:
            raise ValueError(f"hidden_size {hidden_size} not divisible by num_attention_heads {num_attention_heads}")
        head_dim = hidden_size // num_attention_heads
    return int(num_attention_heads), int(num_key_value_heads), int(head_dim)


class HeadParamGroup(MuonParamGroup):
    """Packed attention projections, orthogonalized head by head with per-head RMS scaling.

    A member's layout is ``(num_heads, head_dim)``: its rows are ``num_heads``
    stacked heads of ``head_dim`` rows each.
    """

    split_local_params = True
    indexed_exchange = True

    @classmethod
    def discover(
        cls,
        model: nn.Module,
        params: Sequence[nn.Parameter],
        *,
        num_attention_heads: int | None = None,
        num_key_value_heads: int | None = None,
        head_dim: int | None = None,
        hidden_size: int | None = None,
        **_: Any,
    ) -> dict[int, tuple[int, int]]:
        """Q/K/V projections whose rows are ``heads * head_dim``; others stay with standard Muon."""
        try:
            q_heads, kv_heads, resolved_head_dim = resolve_attention_head_dims(
                model,
                num_attention_heads=num_attention_heads,
                num_key_value_heads=num_key_value_heads,
                head_dim=head_dim,
                hidden_size=hidden_size,
            )
        except ValueError as exc:
            print_rank(logger.warning, f"Per-Head Muon disabled: {exc}. Using standard Muon only.")
            return {}
        names = {id(param): name for name, param in model.named_parameters()}
        layouts: dict[int, tuple[int, int]] = {}
        for param in params:
            name = names.get(id(param), "")
            role = _qkv_role(name)
            if role is None or param.ndim != 2:
                continue
            num_heads = q_heads if role == "q_proj" else kv_heads
            if param.shape[0] != num_heads * resolved_head_dim:
                print_rank(logger.warning, f"Skip Per-Head for {name} (shape mismatch); use standard Muon.")
                continue
            layouts[id(param)] = (num_heads, resolved_head_dim)
        return layouts

    def describe(self, specs: Sequence[ParamSpec]) -> list[ParamUnit]:
        units = []
        for spec in specs:
            grad, (num_heads, head_dim) = spec.param.grad, spec.layout
            group, shard_dim = self.shard_of(spec)
            if grad.ndim != 2 or grad.shape[0] != num_heads * head_dim or shard_dim != 0:
                raise RuntimeError(
                    f"Per-Head Muon requires a [{num_heads} * {head_dim}, cols] matrix, whole or row-sharded; "
                    f"got {spec.name} with shape {tuple(grad.shape)}"
                )
            rows, cols = (int(size) for size in grad.shape)
            steps = int(self.options(spec.param_id)["ns_steps"])
            units.extend(
                ParamUnit(spec.param_id, head_dim, cols, rows, steps, row0=head * head_dim, process_group=group)
                for head in range(num_heads)
            )
        return units

    def compute(self, matrices: torch.Tensor, steps: int, options: NSOptions) -> Update:
        return match_update_rms(
            zeropower_via_newtonschulz5_batched(
                matrices, steps, options.hybrid_ns, options.gram_ns, options.gram_reset_steps
            )
        )

    def effective_lr(self, param: nn.Parameter, options: Mapping[str, Any]) -> float:
        # compute() already scales each head's update by sqrt(max(head_dim, cols)).
        return options["lr"] * options["matched_adamw_rms"]
