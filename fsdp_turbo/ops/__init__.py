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
    csa_compress_regions,
    region_attention_logsumexp,
    select_indexer_regions,
    rms_norm_gated,
    text_gated_residual,
    qsa_id2mask,
    clipped_swiglu,
    rms_norm,
    compressor,
    lightning_indexer_v2,
    quant_lightning_indexer_v2,
    sparse_lightning_indexer,
    quant_sparse_lightning_indexer,
    einsum,
    engram_gate,
    fused_matmul,
    hf32_linear,
    kda,
    kda_p2p,
    lightning_indexer,
    mhc,
    mx_to_block_mx_quant,
    sqrtsoftplus_router,
    rope,
    sparse_flash_attention,
    sparse_flash_mla,
    sparse_lightning_indexer_kl_loss_grad,
    vision_flash_attention,
)
from fsdp_turbo.utils.device import get_accelerator_name

try:
    accelerator_name = get_accelerator_name()
except RuntimeError:
    # CPU-only environments keep the legacy "try both optional backends"
    # behaviour so CPU unit tests do not depend on a device.
    accelerator_name = None

if accelerator_name in (None, 'npu'):
    try:
        import fsdp_turbo.ops.npu  # noqa: F401
    except ImportError:
        pass
if accelerator_name in (None, 'cuda'):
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
    'rms_norm_gated',
    'text_gated_residual',
    'qsa_id2mask',
    'block_sparse_attention',
    'csa_compress_regions',
    'region_attention_logsumexp',
    'select_indexer_regions',
    'clipped_swiglu',
    'rms_norm',
    'compressor',
    'lightning_indexer_v2',
    'kda',
    'kda_p2p',
    'quant_lightning_indexer_v2',
    'sparse_lightning_indexer',
    'quant_sparse_lightning_indexer',
    'lightning_indexer',
    'sparse_flash_attention',
    'sparse_flash_mla',
    'sparse_lightning_indexer_kl_loss_grad',
    'mhc',
    'mx_to_block_mx_quant',
    'sqrtsoftplus_router',
    'einsum',
    'engram_gate',
    'fused_matmul',
    'hf32_linear',
    'rope',
    'vision_flash_attention',
]
