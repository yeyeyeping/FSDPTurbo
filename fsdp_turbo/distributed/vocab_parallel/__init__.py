# Copyright 2025 Huawei Technologies Co., Ltd.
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
from .vocab_parallel import get_vp_modules, host_vocab_row_grads, vocab_parallelize_modules
from .vocab_fully_shard_parallel import vocab_fully_shard_modules, is_vfsdp_enabled
from .vp_dispatcher import vocab_parallel_embedding_forward

__all__ = [
    "vocab_parallelize_modules",
    "get_vp_modules",
    "host_vocab_row_grads",
    "vocab_fully_shard_modules",
    "is_vfsdp_enabled",
    "vocab_parallel_embedding_forward",
]
