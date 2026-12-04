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
from typing import TYPE_CHECKING

from fsdp_turbo import models

if TYPE_CHECKING:
    from .qwen3_5 import Qwen3_5ForConditionalGeneration
    from .qwen3_5_moe import Qwen3_5MoeForConditionalGeneration
    from .qwen4_moe import Qwen4MoeForConditionalGeneration

__all__ = ["Qwen3_5ForConditionalGeneration", "Qwen3_5MoeForConditionalGeneration", "Qwen4MoeForConditionalGeneration"]


def __getattr__(name: str) -> type:
    if name not in __all__:
        raise AttributeError(name)
    return getattr(models, name)
