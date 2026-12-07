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

"""Portable sparse Flash MLA forward and explicit derivatives."""

import torch

from fsdp_turbo.ops.registry import register_op


def _indexed_sparse_attention(
    query: torch.Tensor,
    key_value: torch.Tensor,
    attention_sink: torch.Tensor,
    topk_indices: torch.Tensor,
    softmax_scale: float,
    attention_mask: torch.Tensor | None = None,
    compressed_key_value: torch.Tensor | None = None,
    compressed_topk_indices: torch.Tensor | None = None,
    compress_ratio: int = 1,
    window_size: int | None = None,
    layout: str = "BSND",
    cu_seqlens: torch.Tensor | None = None,
    cu_seqlens_ori_kv: torch.Tensor | None = None,
    cu_seqlens_cmp_kv: torch.Tensor | None = None,
) -> torch.Tensor:
    """Gather KV rows directly, accumulating repeated selections into the same row."""
    if layout.upper() not in ("BSND", "TND"):
        raise NotImplementedError(f"Unsupported layout {layout!r}; expected BSND or TND.")
    if layout.upper() == "TND":
        if cu_seqlens is None or query.ndim != 3 or key_value.ndim != 2:
            raise ValueError("TND requires Q [T,N,D], KV [T,D] and cu_seqlens")
        bounds = cu_seqlens.tolist()
        if (
            len(bounds) < 2
            or bounds[0] != 0
            or bounds[-1] != query.shape[0]
            or any(b <= a for a, b in zip(bounds[:-1], bounds[1:]))  # noqa: RUF007
        ):
            raise ValueError("cu_seqlens must strictly increase from zero to the token count")
        if cu_seqlens_ori_kv is not None and not torch.equal(cu_seqlens, cu_seqlens_ori_kv):
            raise NotImplementedError("Eager TND currently requires full document KV")
        if key_value.shape[0] != query.shape[0]:
            raise ValueError("Eager TND requires matching query and KV token counts")
        expected_compressed = torch.nn.functional.pad(
            torch.diff(cu_seqlens).div(compress_ratio, rounding_mode="floor").cumsum(0), (1, 0)
        )
        if cu_seqlens_cmp_kv is not None and not torch.equal(cu_seqlens_cmp_kv, expected_compressed):
            raise NotImplementedError("Eager TND requires full document compressed KV")
        if compressed_key_value is not None and compressed_key_value.shape[0] != expected_compressed[-1].item():
            raise ValueError("Compressed KV must match per-document compression lengths")
        if attention_mask is not None:
            raise ValueError("TND uses document boundaries rather than padding masks")
        compressed_offset = 0
        outputs = []
        for start, end in zip(bounds[:-1], bounds[1:]):  # noqa: RUF007
            count = (end - start) // compress_ratio
            compressed = None
            if compressed_key_value is not None:
                compressed = compressed_key_value[compressed_offset : compressed_offset + count].unsqueeze(0)
            outputs.append(
                _indexed_sparse_attention(
                    query[start:end].unsqueeze(0),
                    key_value[start:end].unsqueeze(0),
                    attention_sink,
                    topk_indices[start:end].unsqueeze(0),
                    softmax_scale,
                    compressed_key_value=compressed,
                    compressed_topk_indices=None
                    if compressed_topk_indices is None
                    else compressed_topk_indices[start:end].unsqueeze(0),
                    compress_ratio=compress_ratio,
                ).squeeze(0)
            )
            compressed_offset += count
        return torch.cat(outputs)
    if compressed_key_value is not None:
        if compressed_topk_indices is None:
            compressed_length = compressed_key_value.size(1)
            compressed_topk_indices = torch.arange(compressed_length, device=query.device)
            compressed_topk_indices = compressed_topk_indices.view(1, 1, -1).expand(query.size(0), query.size(1), -1)
            causal_threshold = (torch.arange(query.size(1), device=query.device) + 1) // compress_ratio
            compressed_topk_indices = compressed_topk_indices.masked_fill(
                compressed_topk_indices >= causal_threshold.view(1, -1, 1),
                -1,
            )
        compressed_topk_indices = torch.where(
            compressed_topk_indices >= 0,
            compressed_topk_indices + key_value.size(1),
            compressed_topk_indices,
        )
        topk_indices = torch.cat((topk_indices, compressed_topk_indices), dim=-1)
        key_value = torch.cat((key_value, compressed_key_value), dim=1)
    batch_size, sequence_length = query.shape[:2]
    topk_size = topk_indices.shape[-1]
    topk_indices = topk_indices.to(query.device)
    safe_indices = topk_indices.clamp_min(0).long()
    batch_indices = torch.arange(batch_size, device=key_value.device).view(batch_size, 1, 1)
    selected_key_value = key_value[batch_indices, safe_indices]
    attention_scores = torch.einsum("bshd,bskd->bshk", query, selected_key_value).float() * softmax_scale
    attention_scores = attention_scores.masked_fill(topk_indices.unsqueeze(2) < 0, -torch.inf)
    if attention_mask is not None and key_value.size(1) == attention_mask.size(1):
        selected_key_mask = torch.gather(attention_mask.bool(), 1, safe_indices.flatten(1)).view(
            batch_size, sequence_length, topk_size
        )
        attention_scores = attention_scores.masked_fill(~selected_key_mask.unsqueeze(2), -torch.inf)

    # Materialize expanded views to avoid invalid NPU addresses on long sequences.
    sink_scores = attention_sink.float().view(1, 1, -1, 1).expand(batch_size, sequence_length, -1, -1).contiguous()
    attention_probabilities = torch.softmax(torch.cat((attention_scores.contiguous(), sink_scores), dim=-1), dim=-1)[
        ..., :-1
    ]
    attention_output = torch.einsum(
        "bshk,bskd->bshd",
        attention_probabilities.to(selected_key_value.dtype),
        selected_key_value,
    )
    return attention_output.to(query.dtype)


@torch.no_grad()
def _teacher(query, kv, compressed, window, indices, sinks, scale):
    # Bound temporary scores and gathers for long contexts.
    batch = torch.arange(query.size(0), device=query.device)[:, None, None]
    parts = []

    def scores(q, keys, positions):
        values = keys[batch, positions.clamp_min(0).long()]
        logits = torch.einsum("bshd,bskd->bshk", q.float(), values.float()) * scale
        return logits.masked_fill_(positions.unsqueeze(2) < 0, -torch.inf)

    for q, win, selected in zip(query.split(32, 1), window.split(32, 1), indices.split(32, 1)):
        local = scores(q, kv, win)
        sparse = scores(q, compressed, selected)
        sink = sinks.float().view(1, 1, -1, 1).expand_as(local[..., :1])
        denom = torch.logsumexp(torch.cat((local, sparse, sink), dim=-1), dim=-1, keepdim=True)
        parts.append((sparse - denom).exp().sum(dim=2))
    return torch.cat(parts, dim=1)


@register_op("sparse_flash_mla", "eager")
def sparse_flash_mla_eager(
    query: torch.Tensor,
    key_value: torch.Tensor,
    attention_sink: torch.Tensor,
    topk_indices: torch.Tensor,
    softmax_scale: float,
    *,
    compressed_key_value: torch.Tensor | None = None,
    compressed_topk_indices: torch.Tensor | None = None,
    compress_ratio: int = 4,
    window_size: int | None = 128,
    layout: str = "BSND",
    operation: str = "forward",
    grad_output: torch.Tensor | None = None,
    output: torch.Tensor | None = None,
    softmax_lse: torch.Tensor | None = None,
    attention_mask: torch.Tensor | None = None,
    cu_seqlens: torch.Tensor | None = None,
    cu_seqlens_ori_kv: torch.Tensor | None = None,
    cu_seqlens_cmp_kv: torch.Tensor | None = None,
) -> torch.Tensor | tuple[torch.Tensor, ...]:
    """Dispatch portable attention or explicit derivatives using one backend."""
    if operation == "attention":
        return _indexed_sparse_attention(
            query,
            key_value,
            attention_sink,
            topk_indices,
            softmax_scale,
            attention_mask=attention_mask,
            compressed_key_value=compressed_key_value,
            compressed_topk_indices=compressed_topk_indices,
            compress_ratio=compress_ratio,
            window_size=window_size,
            layout=layout,
            cu_seqlens=cu_seqlens,
            cu_seqlens_ori_kv=cu_seqlens_ori_kv,
            cu_seqlens_cmp_kv=cu_seqlens_cmp_kv,
        )
    if operation == "backward":
        return sparse_flash_mla_backward_eager(
            query,
            key_value,
            attention_sink,
            topk_indices,
            softmax_scale,
            compressed_key_value=compressed_key_value,
            compressed_topk_indices=compressed_topk_indices,
            grad_output=grad_output,
            output=output,
            softmax_lse=softmax_lse,
            compress_ratio=compress_ratio,
            window_size=window_size,
            layout=layout,
        )
    output = _indexed_sparse_attention(
        query,
        key_value,
        attention_sink,
        topk_indices,
        softmax_scale,
        compressed_key_value=compressed_key_value,
        compressed_topk_indices=compressed_topk_indices,
        compress_ratio=compress_ratio,
        window_size=window_size,
        layout=layout,
    )
    indices = torch.cat(
        (
            topk_indices,
            torch.where(
                compressed_topk_indices >= 0,
                compressed_topk_indices + key_value.shape[1],
                compressed_topk_indices,
            ),
        ),
        dim=-1,
    )
    combined = torch.cat((key_value, compressed_key_value), dim=1)
    batch = torch.arange(query.shape[0], device=query.device).view(-1, 1, 1)
    selected = combined[batch, indices.clamp_min(0).long()]
    logits = torch.einsum("bshd,bskd->bshk", query.float(), selected.float()) * softmax_scale
    logits = logits.masked_fill(indices.unsqueeze(2) < 0, -torch.inf)
    sinks = attention_sink.float().view(1, 1, -1, 1).expand(*logits.shape[:-1], 1)
    return output, torch.cat((logits, sinks), dim=-1).logsumexp(-1)


def sparse_flash_mla_backward_eager(
    query: torch.Tensor,
    key_value: torch.Tensor,
    attention_sink: torch.Tensor,
    topk_indices: torch.Tensor,
    softmax_scale: float,
    *,
    compressed_key_value: torch.Tensor,
    compressed_topk_indices: torch.Tensor,
    grad_output: torch.Tensor,
    output: torch.Tensor,
    softmax_lse: torch.Tensor,
    compress_ratio: int = 4,
    window_size: int = 128,
    layout: str = "BSND",
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Recompute the portable attention graph and its detached head-mean teacher."""
    del output, softmax_lse
    with torch.enable_grad():
        inputs = tuple(t.detach().requires_grad_() for t in (query, key_value, compressed_key_value, attention_sink))
        local_query, local_raw, local_compressed, local_sinks = inputs
        result = _indexed_sparse_attention(
            local_query,
            local_raw,
            local_sinks,
            topk_indices,
            softmax_scale,
            compressed_key_value=local_compressed,
            compressed_topk_indices=compressed_topk_indices,
            compress_ratio=compress_ratio,
            window_size=window_size,
            layout=layout,
        )
        gradients = torch.autograd.grad(result, inputs, grad_output)
    teacher = (
        _teacher(
            query,
            key_value,
            compressed_key_value,
            topk_indices,
            compressed_topk_indices,
            attention_sink,
            softmax_scale,
        )
        / query.shape[2]
    )
    return *gradients, teacher
