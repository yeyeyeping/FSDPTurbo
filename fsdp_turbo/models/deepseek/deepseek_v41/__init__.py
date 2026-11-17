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

"""DeepSeek-V4.1-Flash training adapter and vendored reference architecture."""

from .adapter import (
    DeepseekV41CausalLMOutput,
    DeepseekV41ForCausalLMAdapter,
    build_deepseek_v41_model,
    build_deepseek_v41_model_args,
    initialize_deepseek_v41_model,
    prepare_deepseek_v41_model_for_fsdp,
)
from .experts import DeepSeekV41Experts
from .mhc import MHCPost, MHCPre
from .processor import DeepSeekV41Processor, prepare_deepseek_v41_tokenizer
from .image_processor import ImageInput
from .state_dict_adapter import (
    DeepSeekV41StateDictAdapter,
    load_deepseek_v41_from_pretrained,
)

__all__ = [
    "DeepseekV41CausalLMOutput",
    "DeepseekV41ForCausalLMAdapter",
    "DeepSeekV41Experts",
    "MHCPost",
    "MHCPre",
    "DeepSeekV41Processor",
    "DeepSeekV41StateDictAdapter",
    "ImageInput",
    "build_deepseek_v41_model",
    "build_deepseek_v41_model_args",
    "initialize_deepseek_v41_model",
    "load_deepseek_v41_from_pretrained",
    "prepare_deepseek_v41_model_for_fsdp",
    "prepare_deepseek_v41_tokenizer",
]
