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
"""CUDA causal flash attention via SDPA.

On CUDA, ``scaled_dot_product_attention`` dispatches to the fused
flash/cuDNN kernels, so the SDPA reference implementation registered for
CPU is reused as the CUDA implementation (including the bottom-right causal
alignment for a query block against a longer K/V prefix). Registering it
here also keeps GPU runs from logging the registry's CPU-fallback warning.
"""

from fsdp_turbo.ops.cpu.flash_attn import causal_flash_attention_cpu
from fsdp_turbo.ops.registry import register_op


@register_op("causal_flash_attention", "cuda")
def causal_flash_attention_cuda(query, key, value, *, scaling=None, dropout=0.0, is_causal=True):
    """SDPA path for CUDA; see the CPU reference for the semantics."""
    return causal_flash_attention_cpu(query, key, value, scaling=scaling, dropout=dropout, is_causal=is_causal)
