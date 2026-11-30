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

"""Registered Muon parameter types, and the assignment of parameters to them."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import replace
from typing import Any

from .base import MuonParamGroup, ParamSpec
from .dense import DenseParamGroup
from .expert import ExpertParamGroup
from .head import HeadParamGroup

_PARAM_GROUP_TYPES: list[type[MuonParamGroup]] = [ExpertParamGroup, HeadParamGroup, DenseParamGroup]


def register_muon_param_group(group_type: type[MuonParamGroup]) -> type[MuonParamGroup]:
    """Add a Muon parameter type ahead of the registered ones; usable as a class decorator.

    Affects only optimizers constructed afterwards. Matching is tried newest
    first, so a new type can claim parameters a built-in type would take.
    """
    if group_type not in _PARAM_GROUP_TYPES:
        _PARAM_GROUP_TYPES.insert(0, group_type)
    return group_type


def registered_param_group_types() -> tuple[type[MuonParamGroup], ...]:
    """The registered types in matching order; an optimizer keeps this snapshot for its lifetime."""
    return tuple(_PARAM_GROUP_TYPES)


def match_param_group(
    spec: ParamSpec, options: Mapping[str, Any], group_types: Sequence[type[MuonParamGroup]]
) -> type[MuonParamGroup] | None:
    """The first of ``group_types`` that claims ``spec``, or ``None``."""
    return next((group_type for group_type in group_types if group_type.match(spec, options)), None)


def plan_options_signature(
    param_groups: Sequence[Mapping[str, Any]], group_types: Sequence[type[MuonParamGroup]]
) -> tuple[Any, ...]:
    """Membership and plan options of every PyTorch group; equal signatures keep groups and plans."""
    keys = tuple(dict.fromkeys(key for group_type in group_types for key in group_type.PLAN_OPTIONS))
    return tuple(
        (tuple(id(param) for param in group["params"]), tuple(group.get(key) for key in keys)) for group in param_groups
    )


def build_param_groups(
    param_groups: Sequence[Mapping[str, Any]],
    group_types: Sequence[type[MuonParamGroup]],
    specs: Mapping[int, ParamSpec],
) -> list[MuonParamGroup]:
    """Assign every parameter to the first of ``group_types`` that matches its spec.

    ``specs`` maps a parameter id to its spec; ``source_group`` is refreshed
    from the current ``param_groups``, and a parameter without a spec gets a
    bare one. Raises ``ValueError`` for a parameter no type accepts.
    """
    specs_by_type: dict[type[MuonParamGroup], list[ParamSpec]] = {}
    for index, group in enumerate(param_groups):
        for param in group["params"]:
            pid = id(param)
            spec = specs.get(pid) or ParamSpec(param, "", index)
            if spec.source_group != index:
                spec = replace(spec, source_group=index)
            group_type = match_param_group(spec, group, group_types)
            if group_type is None:
                raise ValueError(
                    f"Muon requires 2D matrices or 3D expert weights discovered by ExpertParamGroup; "
                    f"got {spec.name or pid!r}"
                )
            specs_by_type.setdefault(group_type, []).append(spec)
    return [group_type(specs, param_groups) for group_type, specs in specs_by_type.items()]
