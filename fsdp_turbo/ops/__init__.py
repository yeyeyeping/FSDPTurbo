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

from fsdp_turbo.ops.registry import (
    _OPERATOR_REGISTRY,
    dispatch_op,
    get_op,
    register_op,
    set_ops_backend_config,
)
import fsdp_turbo.ops.cpu
from fsdp_turbo.ops import (
    block_sparse_attention,
    compressor,
    lightning_indexer,
    mhc,
    sparse_flash_mla,
    sparse_lightning_indexer_kl_loss_grad,
)

try:
    import fsdp_turbo.ops.npu  # noqa: F401
except ImportError:
    pass
try:
    import fsdp_turbo.ops.cuda  # noqa: F401
except ImportError:
    pass

__all__ = [
    'register_op',
    'get_op',
    'dispatch_op',
    'set_ops_backend_config',
    '_OPERATOR_REGISTRY',
    'block_sparse_attention',
    'compressor',
    'lightning_indexer',
    'sparse_flash_mla',
    'sparse_lightning_indexer_kl_loss_grad',
    'mhc',
]
