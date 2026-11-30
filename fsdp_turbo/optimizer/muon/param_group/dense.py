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

"""Whole 2-D weights: the fallback Muon parameter type."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import torch
from torch import nn

from ..algorithm import adjust_lr_wd_for_muon, zeropower_via_newtonschulz5
from .base import MuonParamGroup, NSOptions, ParamSpec, ParamUnit, Update


class DenseParamGroup(MuonParamGroup):
    """Whole 2-D weights, row-sharded or local, each orthogonalized as one matrix."""

    @classmethod
    def match(cls, spec: ParamSpec, options: Mapping[str, Any]) -> bool:
        return spec.param.ndim == 2

    def describe(self, specs: Sequence[ParamSpec]) -> list[ParamUnit]:
        units = []
        for spec in specs:
            grad = spec.param.grad
            group, shard_dim = self.shard_of(spec)
            if grad.ndim != 2 or shard_dim != 0:
                raise RuntimeError(f"Muon owner sharding requires row-sharded or local 2D grads; got {spec.name}")
            rows, cols = (int(size) for size in grad.shape)
            steps = int(self.options(spec.param_id)["ns_steps"])
            units.append(ParamUnit(spec.param_id, rows, cols, rows, steps, process_group=group))
        return units

    def compute(self, matrices: torch.Tensor, steps: int, options: NSOptions) -> Update:
        return [
            zeropower_via_newtonschulz5(matrix, steps, options.hybrid_ns, options.gram_ns, options.gram_reset_steps)
            for matrix in matrices
        ]

    def effective_lr(self, param: nn.Parameter, options: Mapping[str, Any]) -> float:
        return adjust_lr_wd_for_muon(options["lr"], options["matched_adamw_rms"], param.shape)
