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
"""MoonEP: perfectly balanced expert parallelism over symmetric memory.

Selected by ``ep_plan.dispatcher = "moonep"``. ``dispatcher`` patches the expert
forward, ``runtime`` owns the symmetric weights and per-step state, ``autograd``
places the collectives in the graph, ``plan`` holds the static-shape layout,
``backend`` / ``backend_npu`` hide all device-specific work, and
``settings`` / ``streams`` / ``trace`` are support. Only the three names below are
imported from outside this package.
"""

from fsdp_turbo.distributed.expert_parallel.moonep.dispatcher import (
    parallelize_moonep_model,
    parallelize_moonep_module,
)
from fsdp_turbo.distributed.expert_parallel.moonep.runtime import MoonEPRuntime

__all__ = ["MoonEPRuntime", "parallelize_moonep_model", "parallelize_moonep_module"]
