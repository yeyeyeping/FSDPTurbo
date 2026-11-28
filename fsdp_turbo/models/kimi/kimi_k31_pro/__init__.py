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


def register_kimi_k31_pro() -> None:
    """Register Kimi K3.1 Pro DSA without changing Kimi-K3 registry mappings.

    Imports stay lazy so accelerator setup can precede modeling. The composite
    config constructs its local text config directly; registering the shared
    ``kimi_linear`` key would overwrite the original model's mapping.
    """
    from transformers import AutoConfig, AutoModel

    from .configuration_kimi_k31_pro import KimiK31ProConfig
    from .dsa import KimiK31ProForConditionalGeneration

    AutoConfig.register(KimiK31ProConfig.model_type, KimiK31ProConfig, exist_ok=True)
    AutoModel.register(KimiK31ProConfig, KimiK31ProForConditionalGeneration, exist_ok=True)


__all__ = ['register_kimi_k31_pro']
