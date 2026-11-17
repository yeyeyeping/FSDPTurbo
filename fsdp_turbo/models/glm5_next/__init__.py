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


def register_glm5_next():
    """Register repository-local GLM5Next configs and modeling with Transformers.

    Call before loading the config or model with ``trust_remote_code=False``.
    Imports stay lazy so accelerator setup can run before modeling is imported.
    """
    from transformers import AutoConfig, AutoModelForImageTextToText

    from .configuration_glm5_next import Glm5NextConfig, Glm5NextTextConfig, Glm5NextVisionConfig
    from .modeling_glm5_next import Glm5NextForConditionalGeneration

    AutoConfig.register('glm5_next_text', Glm5NextTextConfig, exist_ok=True)
    AutoConfig.register('glm5_next_vision', Glm5NextVisionConfig, exist_ok=True)
    AutoConfig.register('glm5_next', Glm5NextConfig, exist_ok=True)
    AutoModelForImageTextToText.register(Glm5NextConfig, Glm5NextForConditionalGeneration, exist_ok=True)


__all__ = ['register_glm5_next']
