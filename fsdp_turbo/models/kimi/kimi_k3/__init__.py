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


def register_kimi_k3():
    """Register repository-local Kimi configs and modeling with Transformers.

    Call before loading the config or model with ``trust_remote_code=False``.
    Imports stay lazy so accelerator setup can run before modeling is imported.
    """
    from transformers import AutoConfig, AutoModel

    from .configuration_kimi_k3 import KimiK3Config, KimiLinearConfig
    from .modeling_kimi_k3 import KimiK3ForConditionalGeneration

    AutoConfig.register('kimi_linear', KimiLinearConfig, exist_ok=True)
    AutoConfig.register('kimi_k3', KimiK3Config, exist_ok=True)
    AutoModel.register(KimiK3Config, KimiK3ForConditionalGeneration, exist_ok=True)


__all__ = ['register_kimi_k3']
