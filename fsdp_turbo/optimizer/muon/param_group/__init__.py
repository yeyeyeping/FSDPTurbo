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

"""Muon parameter types and the static description of their parameters."""

from .base import MuonParamGroup, NSOptions, ParamSpec, ParamUnit
from .dense import DenseParamGroup
from .expert import ExpertParamGroup
from .head import HeadParamGroup
from .registry import register_muon_param_group

__all__ = [
    "DenseParamGroup",
    "ExpertParamGroup",
    "HeadParamGroup",
    "MuonParamGroup",
    "NSOptions",
    "ParamSpec",
    "ParamUnit",
    "register_muon_param_group",
]
