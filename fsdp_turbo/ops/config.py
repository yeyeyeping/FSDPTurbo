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

"""Operator backend configuration schemas."""

from dataclasses import dataclass, field

from fsdp_turbo.ops.registry import Backend


@dataclass
class OpsPolicyConfig:
    """Allow explicitly configured operators to fall back by name."""

    enable_fallback: list[str] = field(default_factory=list)


@dataclass
class OpsConfig:
    """Per-operator backend selections and fallback policy."""

    block_sparse_attention: Backend | None = None
    block_sparse_attention_tnd: Backend | None = None
    clipped_swiglu: Backend | None = None
    compressor: Backend | None = None
    csa_compress_regions: Backend | None = None
    einsum: Backend | None = None
    engram_gate: Backend | None = None
    hf32_linear: Backend | None = None
    inplace_rope: Backend | None = None
    lightning_indexer: Backend | None = None
    lightning_indexer_kl_loss: Backend | None = None
    lightning_indexer_v2: Backend | None = None
    mhc_post: Backend | None = None
    mhc_pre_sinkhorn: Backend | None = None
    mhc_pre_sinkhorn_premix: Backend | None = None
    mx_to_block_mx_quant: Backend | None = None
    partial_rope: Backend | None = None
    quant_lightning_indexer_v2: Backend | None = None
    quant_sparse_lightning_indexer: Backend | None = None
    region_attention_logsumexp: Backend | None = None
    rms_norm: Backend | None = None
    rope: Backend | None = None
    rotary_mul: Backend | None = None
    select_indexer_regions: Backend | None = None
    sparse_flash_attention: Backend | None = None
    sparse_flash_mla: Backend | None = None
    sparse_lightning_indexer: Backend | None = None
    sparse_lightning_indexer_kl_loss_grad: Backend | None = None
    sqrtsoftplus_router: Backend | None = None
    text_gated_residual: Backend | None = None
    vision_flash_attention: Backend | None = None
    config: OpsPolicyConfig = field(default_factory=OpsPolicyConfig)
