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

from transformers.conversion_mapping import get_checkpoint_conversion_mapping, register_checkpoint_conversion_mapping

from .modeling_qwen4_moe import Qwen4MoeForConditionalGeneration

from fsdp_turbo.models.utils import register_model

# External model classes must opt in to Transformers' packed MoE and PLE conversions.
register_checkpoint_conversion_mapping(
    "Qwen4MoeTextModel", get_checkpoint_conversion_mapping("qwen4_moe_text"), overwrite=True
)
register_model("qwen4_moe")(Qwen4MoeForConditionalGeneration)

__all__ = ["Qwen4MoeForConditionalGeneration"]
