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
"""Attach Kimi router-debug handles for the MoonEP dispatcher."""


def attach_gate_debug(modules, ep_modules, ep_group, plan) -> None:
    """Give each Kimi MoE gate the EP group, layer index, and router-debug config."""
    module_names = {id(module): name for name, module in modules.named_modules()}
    for layer_index, module in enumerate(ep_modules):
        name = module_names[id(module)]
        parent = modules.get_submodule(name.rpartition(".")[0])
        gate = getattr(parent, "gate", None)
        if gate is None:
            continue
        object.__setattr__(gate, "_expert_parallel_group", ep_group)
        object.__setattr__(gate, "_router_debug_layer", layer_index)
        object.__setattr__(gate, "_router_debug", plan.router_debug)
