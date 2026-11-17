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

import logging
from typing import Callable, Dict, Optional

logger = logging.getLogger(__name__)

_registry: Dict[str, Callable] = {}


class ModelFactory:
    """Create models from HuggingFace or user-registered sources.

    Priority: custom_fn > registered > HuggingFace.

    Usage:
        # HuggingFace (default)
        model = ModelFactory.create("Qwen/Qwen3-30B-A3B", torch_dtype=torch.bfloat16)

        # Register a custom creator
        ModelFactory.register("my_model", my_model_fn)
        model = ModelFactory.create("my_model")

        # Pass custom_fn directly
        model = ModelFactory.create("my_model", custom_fn=my_model_fn)
    """

    @staticmethod
    def register(name: str, custom_fn: Callable):
        """Register a custom model creator.

        Args:
            name: Identifier for the custom creator.
            custom_fn: Callable that returns a model, receives **kwargs.
        """
        _registry[name] = custom_fn
        logger.info("Registered custom model creator: %s", name)

    @staticmethod
    def create(
        source: str,
        custom_fn: Optional[Callable] = None,
        model_class: Optional[str] = None,
        **kwargs,
    ):
        """Create a model.

        Priority: custom_fn > registered > HuggingFace.

        Args:
            source: Model name / path (HuggingFace) or registered name.
            custom_fn: Optional callable that returns a model, receives **kwargs.
            model_class: HuggingFace auto class name (default: AutoModelForCausalLM).
            **kwargs: Forwarded to the underlying create call (e.g. torch_dtype).
        """
        if custom_fn is not None:
            logger.info("Creating model from custom_fn: %s", source)
            return custom_fn(**kwargs)

        if source in _registry:
            logger.info("Creating model from registered source: %s", source)
            return _registry[source](**kwargs)

        import transformers

        cls_name = model_class or "AutoModelForCausalLM"
        auto_cls = getattr(transformers, cls_name)
        logger.info("Creating model from HuggingFace: %s (%s)", source, cls_name)
        return auto_cls.from_pretrained(source, **kwargs)
