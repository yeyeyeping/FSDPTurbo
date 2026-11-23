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
"""Configure model-native KV-AllGather, a packed-TND runtime, or legacy wrappers."""

from __future__ import annotations

from typing import TYPE_CHECKING

from fsdp_turbo.distributed.context_parallel.patch import install_model_context_parallel
from fsdp_turbo.distributed.context_parallel.kv_allgather.kv_allgather_attention import (
    get_kv_allgather_attention_fn,
    get_kv_allgather_compressor_attention_fn,
)
from fsdp_turbo.distributed.context_parallel.kv_allgather.tnd import install_tnd_context_parallel
from fsdp_turbo.distributed.context_parallel.patch import apply_function_patch_specs

if TYPE_CHECKING:
    from collections.abc import Sequence
    from typing import Protocol, TypeVar

    from torch import nn
    from torch.distributed import ProcessGroup

    from fsdp_turbo.distributed.context_parallel.patch import FunctionPatchSpec

    _Model = TypeVar("_Model", bound=nn.Module)

    class _KVAllGatherPlan(Protocol):
        """The normalized plan fields consumed by KV-AllGather."""

        kv_allgather_function_patches: Sequence[FunctionPatchSpec]
        kv_allgather_native: bool


_KV_ALLGATHER_FUNCTION_PATCH_TYPES = {
    "full_attention": get_kv_allgather_attention_fn,
    "compressor_full_attention": get_kv_allgather_compressor_attention_fn,
}


def _uses_native_kv_allgather(model: _Model, cp_plan: _KVAllGatherPlan) -> bool:
    """Whether the model implements KV-AllGather without function patches.

    Native support is declared either by the plan (``kv_allgather_native``,
    for models that read the process group from the parallel state) or by the
    model exposing ``set_context_parallel_group`` (for models that need the
    group injected).
    """
    return cp_plan.kv_allgather_native or callable(getattr(model, "set_context_parallel_group", None))


def kv_allgather_context_parallelize_modules(
    model: _Model, cp_group: ProcessGroup, cp_plan: _KVAllGatherPlan
) -> _Model:
    """Configure native CP through the model API, or install legacy wrappers.

    Native support is the single criterion used by both the plan and the runtime.
    Packed TND is handled before native model setup.
    """
    if getattr(cp_plan, "tnd_enabled", False):
        return install_tnd_context_parallel(model, cp_group, cp_plan)
    if _uses_native_kv_allgather(model, cp_plan):
        if cp_plan.kv_allgather_function_patches:
            raise ValueError("Native KV-AllGather CP cannot be combined with function patches.")
        set_group = getattr(model, "set_context_parallel_group", None)
        if callable(set_group):
            set_group(cp_group)
        return model
    # Qwen4-Exp attention and GDN carry KV-AllGather in their class-forward
    # patches.  The Ulysses patch installer will bind the size-1 Ulysses group
    # when needed; there is no model-level native group setter to call here.
    qwen_embedded_types = {"qsa", "gated_delta_net"}
    ulysses_types = {spec["type"] for spec in getattr(cp_plan, "ulysses_function_patches", [])}
    if not cp_plan.kv_allgather_function_patches and ulysses_types and ulysses_types <= qwen_embedded_types:
        return model
    if not cp_plan.kv_allgather_function_patches:
        raise TypeError(
            "KV-AllGather CP requires model.set_context_parallel_group(group), "
            "cp_plan.kv_allgather_native, or kv_allgather_function_patches."
        )
    apply_function_patch_specs(
        cp_plan.kv_allgather_function_patches,
        cp_group,
        _KV_ALLGATHER_FUNCTION_PATCH_TYPES,
        label="KVAllGather",
        model=model,
    )
    if any(spec["type"] == "compressor_full_attention" for spec in cp_plan.kv_allgather_function_patches):
        from fsdp_turbo.models.deepseek.deepseek_v4.context_parallel import (
            expose_deepseek_v4_context_parallel_capability,
        )

        expose_deepseek_v4_context_parallel_capability(model)
        install_model_context_parallel(model, cp_group, mode="kv_allgather")
    return model
