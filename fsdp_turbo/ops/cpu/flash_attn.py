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
"""CPU eager attention fallback (matmul + softmax float32).

Numerically identical to transformers ``eager_attention_forward``.
"""

import torch
import torch.nn.functional as F

from fsdp_turbo.ops.registry import register_op


@register_op("flash_attention", "cpu")
def flash_attention_cpu(
    module,
    query,
    key,
    value,
    attention_mask=None,
    *,
    scaling=None,
    dropout=0.0,
    is_causal=True,
    **kwargs,
):
    """Eager attention: matmul + softmax(float32) + matmul.

    Returns output in BSHD ``[B, S, H, D]``.
    """
    if scaling is None:
        scaling = query.shape[-1] ** -0.5

    n_rep = getattr(module, "num_key_value_groups", 1)
    if n_rep > 1:
        b, kv_h, s, d = key.shape
        key = key[:, :, None, :].expand(b, kv_h, n_rep, s, d).reshape(b, kv_h * n_rep, s, d)
        value = value[:, :, None, :].expand(b, kv_h, n_rep, s, d).reshape(b, kv_h * n_rep, s, d)

    attn_weights = torch.matmul(query, key.transpose(2, 3)) * scaling
    if attention_mask is not None:
        attn_weights = attn_weights + attention_mask[:, :, :, : key.shape[-2]]
    elif is_causal:
        causal_mask = torch.ones(attn_weights.shape[-2:], device=query.device, dtype=torch.bool).triu(diagonal=1)
        attn_weights = attn_weights.masked_fill(causal_mask, float("-inf"))

    attn_weights = F.softmax(attn_weights, dim=-1, dtype=torch.float32).to(query.dtype)
    attn_weights = F.dropout(attn_weights, p=dropout, training=module.training)
    attn_output = torch.matmul(attn_weights, value)
    return attn_output.transpose(1, 2).contiguous(), None


def _bottom_right_causal_mask(q_len, kv_len, device):
    """Bool mask (True = attend) for bottom-right aligned causality.

    Query row ``i`` attends key ``j <= i + (kv_len - q_len)``: the query block
    sits at the tail of the K/V prefix. With ``q_len == kv_len`` this is the
    plain causal mask.
    """
    return torch.ones(q_len, kv_len, dtype=torch.bool, device=device).tril(diagonal=kv_len - q_len)


@register_op("causal_flash_attention", "cpu")
def causal_flash_attention_cpu(query, key, value, *, scaling=None, dropout=0.0, is_causal=True):
    """SDPA reference implementation of native-causal flash attention.

    Returns the output in BNSD layout. SDPA's ``is_causal`` is top-left
    aligned, so a query block shorter than the K/V prefix uses an explicit
    bottom-right bool mask instead.
    """
    if scaling is None:
        scaling = query.shape[-1] ** -0.5
    if is_causal and query.shape[-2] != key.shape[-2]:
        return F.scaled_dot_product_attention(
            query,
            key,
            value,
            attn_mask=_bottom_right_causal_mask(query.shape[-2], key.shape[-2], query.device),
            dropout_p=dropout,
            scale=scaling,
        )
    return F.scaled_dot_product_attention(
        query,
        key,
        value,
        attn_mask=None,
        dropout_p=dropout,
        scale=scaling,
        is_causal=is_causal,
    )


@register_op("vision_attention", "cpu")
def vision_attention_cpu(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    query_endpoints: torch.Tensor | tuple[int, ...],
    key_endpoints: torch.Tensor | tuple[int, ...],
) -> torch.Tensor:
    """Portable bidirectional TND attention with independent image boundaries."""
    q_ends = query_endpoints.tolist() if isinstance(query_endpoints, torch.Tensor) else query_endpoints
    k_ends = key_endpoints.tolist() if isinstance(key_endpoints, torch.Tensor) else key_endpoints
    outputs = []
    q_start = k_start = 0
    for q_end, k_end in zip(q_ends, k_ends):
        if q_end > q_start:
            q = query[q_start:q_end].transpose(0, 1)
            k = key[k_start:k_end].transpose(0, 1)
            v = value[k_start:k_end].transpose(0, 1)
            scores = (q.float() @ k.float().transpose(-1, -2)) * (query.shape[-1] ** -0.5)
            outputs.append((scores.softmax(-1).to(v.dtype) @ v).transpose(0, 1))
        q_start, k_start = q_end, k_end
    return torch.cat(outputs)
