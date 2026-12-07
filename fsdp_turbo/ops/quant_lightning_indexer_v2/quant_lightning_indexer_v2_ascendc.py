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
"""MXFP4 packing and native QLI/QSLI execution."""

import math

import torch
import torch.nn.functional as F

from fsdp_turbo.ops.registry import register_op

try:
    import cann_ops_transformer as ops
except (ImportError, AttributeError) as error:
    raise ModuleNotFoundError("CANN quantized indexer exports are unavailable") from error

_MXFP4_QUANT_MODE = 5

try:
    import torch_npu

    _ = torch_npu.npu_dynamic_mx_quant, torch_npu.float4_e2m1fn_x2
except (ImportError, AttributeError) as error:
    raise ModuleNotFoundError("TorchNPU MXFP4 quantization is unavailable") from error


def validate_ops_exists(sparse: bool) -> None:
    """Validate the requested native quantized indexer and metadata exports."""
    name = "quant_sparse_lightning_indexer" if sparse else "quant_lightning_indexer"
    try:
        getattr(ops, name)
        getattr(ops, f"{name}_metadata")
    except (ImportError, AttributeError) as error:
        raise ModuleNotFoundError(f"Native {name} and metadata are unavailable") from error


def _pack_mxfp4(x):
    data, scale = torch_npu.npu_dynamic_mx_quant(
        x.contiguous(),
        axis=-1,
        dst_type=torch_npu.float4_e2m1fn_x2,
        block_size=32,
        round_mode="rint",
        scale_alg=2,
        dst_type_max=0.0,
    )
    return (
        data.view(torch.uint8).reshape(*x.shape[:-1], x.shape[-1] // 2).contiguous(),
        scale.view(torch.uint8).reshape(*x.shape[:-1], x.shape[-1] // 64, 2).contiguous(),
    )


def _run_quant_indexer(
    query: torch.Tensor,
    key: torch.Tensor,
    head_weights: torch.Tensor,
    *,
    topk: int,
    compress_ratio: int,
    index_offset: int,
    attention_mask: torch.Tensor | None,
    page_size: int,
    query_start: int | None,
    candidate_topk_blocks: int = -1,
    candidate_block_size: int = -1,
    candidate_block_indices: torch.Tensor | None = None,
    candidate_block_length: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
    """Pack floating inputs and run the requested quantized indexer."""
    sparse = candidate_block_indices is not None
    validate_ops_exists(sparse)
    if query.ndim != 4 or query.shape[2:] != (32, 128):
        raise ValueError(f"MXFP4 indexer query must have shape [B,S,32,128], got {tuple(query.shape)}")
    if key.ndim != 3 or key.shape[0] != query.shape[0] or key.shape[-1] != 128:
        raise ValueError("MXFP4 indexer key must have shape [B,K,128]")
    if head_weights.shape != query.shape[:3]:
        raise ValueError("MXFP4 indexer weights must have shape [B,S,32]")
    if not 1 <= topk <= 8192 or not 1 <= compress_ratio <= 128:
        raise ValueError("MXFP4 indexers require topk in [1,8192] and compress_ratio in [1,128]")
    if page_size <= 0 or page_size > 1024 or page_size % 16:
        raise ValueError("MXFP4 indexers require page_size to be a multiple of 16 in [16,1024]")
    batch, length = query.shape[:2]
    if attention_mask is not None and attention_mask.shape != (batch, length):
        raise ValueError("Indexer attention_mask must have shape [B,S]")
    if attention_mask is not None:
        attention_mask = attention_mask.to(device=query.device)
    if not sparse and (candidate_topk_blocks, candidate_block_size) not in ((-1, -1), (2048, 8)):
        raise ValueError("QLI requires candidate parameters (-1,-1) or (2048,8)")
    if sparse:
        if candidate_block_length is None:
            raise ValueError("candidate_block_length is required with candidate indices")
        if candidate_block_size != 8:
            raise ValueError("QSLI requires candidate_block_size=8")
        if candidate_block_indices.shape != (batch * length, 1, 2048):
            raise ValueError("QSLI candidate indices must have shape [B*S,1,2048]")
        if candidate_block_length.shape != (batch * length, 1):
            raise ValueError("QSLI candidate lengths must have shape [B*S,1]")
    if not length or not key.shape[1]:
        indices = torch.full((batch, length, topk), -1, dtype=torch.int32, device=query.device)
        if not sparse and candidate_topk_blocks > 0:
            candidates = torch.full((batch * length, 1, 2048), -1, dtype=torch.int32, device=query.device)
            lengths = torch.zeros((batch * length, 1), dtype=torch.int32, device=query.device)
            return indices, candidates, lengths
        return indices, None, None
    pages = math.ceil(key.shape[1] / page_size)
    paged_key = F.pad(key, (0, 0, 0, pages * page_size - key.shape[1]))
    paged_key = paged_key.reshape(batch * pages, page_size, 1, 128)
    packed_query, query_scale = _pack_mxfp4(query.reshape(-1, 32, 128))
    packed_key, key_scale = _pack_mxfp4(paged_key)
    block_table = torch.arange(batch * pages, dtype=torch.int32, device=query.device).reshape(batch, pages)
    cu_q = torch.arange(batch + 1, dtype=torch.int32, device=query.device) * length
    used_q = (
        torch.full((batch,), length, dtype=torch.int32, device=query.device)
        if attention_mask is None
        else attention_mask.to(torch.int32).sum(-1, dtype=torch.int32)
    )
    prefix_end = torch.where(used_q > 0, used_q + (query_start or 0), 0)
    used_k = torch.div(prefix_end, compress_ratio, rounding_mode="floor").clamp(max=key.shape[1])
    residual = prefix_end.remainder(compress_ratio) if compress_ratio != 1 else None
    sequence_kwargs = dict(
        cu_seqlens_q=cu_q,
        seqused_q=used_q.contiguous(),
        seqused_k=used_k.contiguous(),
        cmp_residual_k=residual,
        max_seqlen_q=length,
        mask_mode=3,
        cmp_ratio=compress_ratio,
        layout_q="TND",
        layout_k="PA_BBND",
    )
    metadata_kwargs = dict(
        **sequence_kwargs,
        batch_size=batch,
        max_seqlen_k=key.shape[1],
        num_heads_q=32,
        num_heads_k=1,
        head_dim=128,
        topk=topk,
        quant_mode=_MXFP4_QUANT_MODE,
    )
    common_kwargs = dict(
        **sequence_kwargs,
        block_table=block_table,
        output_idx_offset=torch.full((batch * length, 1), index_offset, dtype=torch.int32, device=query.device),
        return_value=0,
    )
    query_scale = query_scale.view(torch.float8_e8m0fnu)
    weights = head_weights.reshape(-1, 32).float().contiguous()
    if sparse:
        candidate_block_indices = candidate_block_indices.to(device=query.device, dtype=torch.int32).contiguous()
        candidate_block_length = candidate_block_length.to(device=query.device, dtype=torch.int32).contiguous()
        metadata = ops.quant_sparse_lightning_indexer_metadata(
            **metadata_kwargs,
            candidate_block_length=candidate_block_length,
            candidate_block_size=candidate_block_size,
        )
        sparse_key = torch.cat(
            (
                packed_key.reshape(batch * pages, page_size // 8, 512),
                key_scale.reshape(batch * pages, page_size // 8, 32),
            ),
            dim=-1,
        ).contiguous()
        indices, _ = ops.quant_sparse_lightning_indexer(
            packed_query,
            sparse_key,
            weights,
            query_scale,
            packed_key.new_empty(0),
            topk=topk,
            quant_mode=_MXFP4_QUANT_MODE,
            candidate_block_indices=candidate_block_indices,
            candidate_block_length=candidate_block_length,
            candidate_block_size=candidate_block_size,
            metadata=metadata,
            **common_kwargs,
        )
        candidates = candidate_lengths = None
    else:
        candidate_kwargs = (
            dict(candidate_topk_blocks=candidate_topk_blocks, candidate_block_size=candidate_block_size)
            if candidate_topk_blocks > 0
            else {}
        )
        metadata = ops.quant_lightning_indexer_metadata(
            **metadata_kwargs,
            **candidate_kwargs,
        )
        outputs = ops.quant_lightning_indexer(
            packed_query,
            packed_key,
            weights,
            query_scale,
            key_scale.view(torch.float8_e8m0fnu),
            topk=topk,
            quant_mode=_MXFP4_QUANT_MODE,
            **candidate_kwargs,
            metadata=metadata,
            **common_kwargs,
        )
        if candidate_topk_blocks > 0:
            indices, _, candidates, candidate_lengths = outputs
        else:
            indices, _ = outputs
            candidates = candidate_lengths = None
    indices = indices.reshape(batch, length, topk)
    if candidates is not None:
        candidates = candidates.reshape(batch * length, 1, -1)
        candidate_lengths = candidate_lengths.reshape(batch * length, 1)
    if attention_mask is not None:
        valid = attention_mask.bool()
        indices = indices.masked_fill(~valid.unsqueeze(-1), -1)
        if candidates is not None:
            candidates = candidates.masked_fill(~valid.reshape(-1, 1, 1), -1)
            candidate_lengths = candidate_lengths.masked_fill(~valid.reshape(-1, 1), 0)
    return indices, candidates, candidate_lengths


@register_op("quant_lightning_indexer_v2", "ascendc", devices=("npu",))
def quant_lightning_indexer_v2_ascendc(
    query: torch.Tensor,
    key: torch.Tensor,
    head_weights: torch.Tensor,
    *,
    topk: int,
    compress_ratio: int,
    index_offset: int = 0,
    attention_mask: torch.Tensor | None = None,
    page_size: int = 128,
    query_start: int | None = None,
    candidate_topk_blocks: int = -1,
    candidate_block_size: int = -1,
    selection_tiles: tuple[int, int] | None = None,
) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
    """Pack floating inputs and run QuantLightningIndexer with optional candidates."""
    return _run_quant_indexer(
        query,
        key,
        head_weights,
        topk=topk,
        compress_ratio=compress_ratio,
        index_offset=index_offset,
        attention_mask=attention_mask,
        page_size=page_size,
        query_start=query_start,
        candidate_topk_blocks=candidate_topk_blocks,
        candidate_block_size=candidate_block_size,
    )
