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

"""Fused ``[experts, rows, cols]`` weights, one matrix per rank-local expert."""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from typing import Any

import torch
from torch import nn

from ...common.state_residency import local_of
from ..algorithm import adjust_lr_wd_for_muon, zeropower_via_newtonschulz5_batched
from .base import MuonParamGroup, NSOptions, ParamSpec, ParamUnit, Update

_EXPERT_WEIGHT_NAMES = ("gate_up_proj", "down_proj")
_EXPERT_NAME_RE = re.compile(r"(?:^|\.)(gate_up_proj|down_proj)(?:\.weight)?$")


def find_per_expert_params(model: nn.Module) -> set[nn.Parameter]:
    """Fused 3-D expert weights of ``model``."""
    found: set[nn.Parameter] = set()
    for module in model.modules():
        for weight_name in _EXPERT_WEIGHT_NAMES:
            weight = getattr(module, weight_name, None)
            if isinstance(weight, nn.Parameter) and weight.ndim == 3:
                found.add(weight)
    for name, param in model.named_parameters():
        if param.requires_grad and param.ndim == 3 and _EXPERT_NAME_RE.search(name):
            found.add(param)
    return found


class ExpertParamGroup(MuonParamGroup):
    """Fused ``[experts, rows, cols]`` weights, one matrix per rank-local expert."""

    param_group_per_member = True
    indexed_exchange = True
    hsdp_small_scatter_tail = False

    @classmethod
    def discover(cls, model: nn.Module, params: Sequence[nn.Parameter], **_: Any) -> dict[int, None]:
        # Discovery alone claims the weight, so a non-3-D one fails in describe instead of running dense.
        experts = find_per_expert_params(model)
        return {id(param): None for param in params if param in experts}

    def describe(self, specs: Sequence[ParamSpec]) -> list[ParamUnit]:
        units = []
        for spec in specs:
            grad = spec.param.grad
            group, shard_dim = self.shard_of(spec)
            if grad.ndim != 3:
                raise RuntimeError(f"Per-Expert Muon expects [experts, rows, cols]; got {spec.name}")
            if shard_dim != 0:
                raise RuntimeError(f"Per-Expert Muon requires row-sharded expert matrices; got {spec.name}")
            _, rows, cols = (int(size) for size in grad.shape)
            steps = int(self.options(spec.param_id)["ns_steps"])
            units.extend(
                ParamUnit(spec.param_id, rows, cols, rows, steps, index=expert, process_group=group)
                for expert in range(local_of(grad).shape[0])
            )
        return units

    def compute(self, matrices: torch.Tensor, steps: int, options: NSOptions) -> Update:
        return zeropower_via_newtonschulz5_batched(
            matrices, steps, options.hybrid_ns, options.gram_ns, options.gram_reset_steps
        )

    def effective_lr(self, param: nn.Parameter, options: Mapping[str, Any]) -> float:
        if param.ndim < 3:
            raise ValueError(f"per-expert Muon LR scaling expects [E, rows, cols], got {tuple(param.shape)}")
        return adjust_lr_wd_for_muon(options["lr"], options["matched_adamw_rms"], param.shape[1:])
