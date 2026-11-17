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
"""Configuration-driven Ulysses function patching."""

from __future__ import annotations

from typing import TYPE_CHECKING

from fsdp_turbo.distributed.context_parallel.patch import (
    apply_function_patch_specs,
    install_model_context_parallel,
)
from fsdp_turbo.distributed.context_parallel.ulysses.kda import get_ulysses_kda_forward
from fsdp_turbo.distributed.context_parallel.ulysses.ulysses_attention import (
    get_ulysses_attention_fn,
    get_ulysses_compressor_attention_fn,
    get_ulysses_transposed_compressor_attention_fn,
)

if TYPE_CHECKING:
    from torch import nn
    from torch.distributed import ProcessGroup

    from fsdp_turbo.fsdp_turbo_config import CPPlanConfig

_ULYSSES_FUNCTION_PATCH_TYPES = {
    "kda": get_ulysses_kda_forward,
    "full_attention": get_ulysses_attention_fn,
    "compressor_full_attention": get_ulysses_compressor_attention_fn,
    "compressor_full_attention_transposed": get_ulysses_transposed_compressor_attention_fn,
}


def ulysses_context_parallelize_modules(
    model: nn.Module, ulysses_group: ProcessGroup, cp_plan: CPPlanConfig
) -> nn.Module:
    """Install Ulysses attention wrappers and recurrent-attention forwards.

    KDA uses the registered Ulysses forward factory and the shared instance
    installer. GDN retains its existing specialized handler. Both require the
    model, while attention entries may target module-level functions.
    """
    apply_function_patch_specs(
        cp_plan.ulysses_function_patches,
        ulysses_group,
        _ULYSSES_FUNCTION_PATCH_TYPES,
        label="Ulysses",
        model=model,
    )
    if any(
        spec["type"] in {"compressor_full_attention", "compressor_full_attention_transposed"}
        for spec in cp_plan.ulysses_function_patches
    ):
        from fsdp_turbo.models.deepseek.deepseek_v4.context_parallel import (
            expose_deepseek_v4_context_parallel_capability,
        )

        expose_deepseek_v4_context_parallel_capability(model)
        install_model_context_parallel(model, ulysses_group, mode="ulysses")
    return model
