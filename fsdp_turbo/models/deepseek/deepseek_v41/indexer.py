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

"""Sparse compressed-KV indexing and candidate selection for DeepSeek-V4.1."""

import torch
import torch.nn.functional as F

from fsdp_turbo.ops.lightning_indexer_v2 import lightning_indexer_v2
from fsdp_turbo.ops.quant_lightning_indexer_v2 import quant_lightning_indexer_v2
from fsdp_turbo.ops.sparse_lightning_indexer import sparse_lightning_indexer
from fsdp_turbo.ops.quant_sparse_lightning_indexer import quant_sparse_lightning_indexer

from .layers import ColumnParallelLinear, Linear, RMSNorm, apply_rotary_emb
from .model_args import ModelArgs, _native_indexer, _quantized_indexer
from .runtime import shared_attn
from .utils import _packed_sequence_lengths, _sequence_slices


class Indexer(torch.nn.Module):
    """Keeps the `index_topk` best compressed positions per query.

    A small side attention: fp4 query heads against one shared key per compressed position, scores
    rectified then combined by `weights_proj`. With a candidate source this is the second of two
    levels; candidate block selection is the first.
    """

    def __init__(self, args: ModelArgs, layer_id: int) -> None:
        super().__init__()
        # the index keys are derived from the compressor's latent, so only a layer that compresses
        # its own KV can produce them; every other indexer reads them from that layer's cache
        self.chunking_plan = args.long_sequence_chunking_plan
        self.owns_k = layer_id in args.kv_source_layers
        self.compress_ratio = args.compress_ratios[layer_id]
        self.is_candidate_source = layer_id == args.candidate_source_layer
        self.uses_candidates = 0 <= args.candidate_source_layer < layer_id
        self.candidate_topk_blocks = args.candidate_topk_blocks
        self.candidate_block_size = args.candidate_block_size
        self.quantized_indexer = _quantized_indexer(args.ops)
        self.native_indexer = _native_indexer(args.ops)
        self.indexer_loss_coeff = args.indexer_loss_coeff
        self.lightning_indexer_page_size = args.lightning_indexer_page_size
        self.dim = args.dim
        self.n_heads = args.index_n_heads
        self.n_local_heads = args.index_n_heads
        self.index_head_dim = args.index_head_dim
        self.rope_head_dim = args.rope_head_dim
        self.index_topk = args.index_topk
        self.q_lora_rank = args.q_lora_rank
        self.softmax_scale = self.index_head_dim**-0.5
        if self.quantized_indexer:
            if (self.n_heads, self.index_head_dim) != (32, 128):
                raise ValueError("QLI/QSLI require index_n_heads=32 and index_head_dim=128")
            if not 1 <= self.index_topk <= 8192:
                raise ValueError("QLI/QSLI require index_topk in [1,8192]")
            if not 1 <= self.compress_ratio <= 128:
                raise ValueError("QLI/QSLI require index-source compress ratios in [1,128]")
            if (self.is_candidate_source or self.uses_candidates) and (
                self.candidate_topk_blocks,
                self.candidate_block_size,
            ) != (2048, 8):
                raise ValueError(
                    "QLI/QSLI candidate generation requires candidate_topk_blocks=2048 and candidate_block_size=8"
                )
        self.wq_b = ColumnParallelLinear(self.q_lora_rank, self.n_heads * self.index_head_dim)
        self.weights_proj = ColumnParallelLinear(self.dim, self.n_heads, dtype=torch.bfloat16)
        self.freqs_cis: torch.Tensor | None = None
        if self.owns_k:
            self.wk = Linear(args.head_dim, self.index_head_dim, dtype=torch.bfloat16)
            self.k_norm = RMSNorm(self.index_head_dim, args.norm_eps)

    def select(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        weights: torch.Tensor,
        *,
        index_offset: int,
        query_start: int | None = None,
        reference_decode: bool = False,
        reference_segment: bool = False,
        attention_mask: torch.Tensor | None = None,
        candidates: tuple[torch.Tensor, torch.Tensor] | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
        """Call the configured CSA group.

        reference_segment preserves eager segment TopK ties and causal filtering.
        """
        kwargs = dict(
            topk=self.index_topk,
            compress_ratio=self.compress_ratio,
            index_offset=index_offset,
            query_start=query_start,
            attention_mask=attention_mask,
        )
        quantized = self.quantized_indexer
        if quantized:
            kwargs["page_size"] = self.lightning_indexer_page_size
        if not quantized:
            kwargs["reference_decode"] = reference_decode
            kwargs["reference_segment"] = reference_segment
        if self.uses_candidates:
            if candidates is None or any(value is None for value in candidates):
                raise RuntimeError("Sparse indexer candidates were not published by the source layer")
            rows = query.shape[0] * query.shape[1]
            operation = quant_sparse_lightning_indexer if quantized else sparse_lightning_indexer
            indices = operation(
                query,
                key,
                weights,
                **kwargs,
                candidate_block_indices=candidates[0].reshape(rows, 1, candidates[0].shape[-1]),
                candidate_block_length=candidates[1].reshape(rows, 1),
                candidate_block_size=self.candidate_block_size,
            )
            return indices, None, None
        operation = quant_lightning_indexer_v2 if quantized else lightning_indexer_v2
        if not quantized:
            kwargs.update(score_dtype=None, sort_by_position=True)
        result = operation(
            query,
            key,
            weights,
            **kwargs,
            candidate_topk_blocks=self.candidate_topk_blocks if self.is_candidate_source else -1,
            candidate_block_size=self.candidate_block_size if self.is_candidate_source else -1,
        )
        return (result, None, None) if isinstance(result, torch.Tensor) else result

    def forward(
        self,
        x: torch.Tensor,
        qr: torch.Tensor,
        latent: torch.Tensor | None,
        start_pos: int,
        offset: int,
        *,
        attention_mask: torch.Tensor | None = None,
        cu_seqlens: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """`latent` is this layer's RoPE-free compressed latent, None when this layer does not
        compress or when its current group is still incomplete. An index-key owner turns it into
        index keys here, which has to happen before Attention overwrites that same storage with
        the RoPE'd, quantized values.
        Inputs are complete sequences from position zero; no key history is retained between forwards.
        """
        assert self.freqs_cis is not None
        bsz, seqlen, _ = x.size()
        ratio, end_pos = self.compress_ratio, start_pos + seqlen
        if self.native_indexer and start_pos != 0:
            raise NotImplementedError(
                "Native DS41 lightning indexers are currently integrated for full-sequence prefill/training only"
            )

        packed_lengths = _packed_sequence_lengths(seqlen, cu_seqlens) if start_pos == 0 else None
        if packed_lengths is not None:
            compressed_lengths = [length // ratio for length in packed_lengths]
            index_parts = []
            input_parts = []
            key_parts = []
            candidate_parts = []
            full_index_k = shared_attn.index_k
            packed_slices = zip(_sequence_slices(packed_lengths), _sequence_slices(compressed_lengths))
            for document_index, (token_slice, compressed_slice) in enumerate(packed_slices):
                token_start, token_end = token_slice
                compressed_start, compressed_end = compressed_slice
                part_latent = None if latent is None else latent[:, compressed_start:compressed_end]
                if not self.owns_k:
                    # pylint: disable-next=unsubscriptable-object
                    shared_attn.publish("index_k", full_index_k[:, compressed_start:compressed_end])
                if self.uses_candidates:
                    if shared_attn.packed_candidates is None:
                        raise RuntimeError("Packed candidate masks were not published by the source layer.")
                    # pylint: disable-next=unsubscriptable-object
                    candidate_ids, candidate_lengths = shared_attn.packed_candidates[document_index]
                    shared_attn.publish("candidate_block_indices", candidate_ids)
                    shared_attn.publish("candidate_block_length", candidate_lengths)
                part_indices = self(
                    x[:, token_start:token_end],
                    qr[:, token_start:token_end],
                    part_latent,
                    0,
                    offset,
                    attention_mask=None if attention_mask is None else attention_mask[:, token_start:token_end],
                )
                if part_indices.shape[-1] < self.index_topk:
                    part_indices = F.pad(part_indices, (0, self.index_topk - part_indices.shape[-1]), value=-1)
                index_parts.append(part_indices)
                if self.indexer_loss_coeff and start_pos == 0 and self.training and torch.is_grad_enabled():
                    input_parts.append(shared_attn.indexer_inputs)
                if self.is_candidate_source:
                    candidate_parts.append((shared_attn.candidate_block_indices, shared_attn.candidate_block_length))
                if self.owns_k:
                    # pylint: disable-next=unsubscriptable-object
                    key_parts.append(shared_attn.index_k[:, : compressed_end - compressed_start])
            if self.owns_k:
                shared_attn.publish("index_k", torch.cat(key_parts, dim=1))
            else:
                shared_attn.publish("index_k", full_index_k)
            if self.is_candidate_source:
                shared_attn.publish("packed_candidates", candidate_parts)
            if input_parts:
                shared_attn.publish("indexer_inputs", tuple(torch.cat(parts, dim=1) for parts in zip(*input_parts)))
            return torch.cat(index_parts, dim=1)

        # latent is None while a group is still filling up, so there is nothing to publish yet
        if self.owns_k and latent is not None:
            # a latent stands for the first token of its group, so group j takes position j * ratio
            freqs = (
                self.freqs_cis[: seqlen - seqlen % ratio : ratio]
                if start_pos == 0
                else self.freqs_cis[start_pos + 1 - ratio].unsqueeze(0)
            )
            k = self.k_norm(self.wk(latent))
            k = apply_rotary_emb(k, freqs)
            shared_attn.publish("index_k", k)

        q = self.wq_b(qr).unflatten(-1, (self.n_local_heads, self.index_head_dim))
        q = apply_rotary_emb(
            q,
            self.freqs_cis[start_pos:end_pos],
        )
        # pylint: disable-next=unsubscriptable-object
        index_k = shared_attn.index_k[:bsz, : end_pos // ratio]
        weights = self.weights_proj(x) * (self.softmax_scale * self.n_heads**-0.5)

        if self.indexer_loss_coeff and start_pos == 0 and self.training and torch.is_grad_enabled():
            # Keep the differentiable triple paired with the indices published by this source.
            shared_attn.publish("indexer_inputs", (q, index_k, weights))

        candidates = (
            (shared_attn.candidate_block_indices, shared_attn.candidate_block_length) if self.uses_candidates else None
        )
        idxs, candidate_ids, candidate_lengths = self.select(
            q,
            index_k,
            weights,
            index_offset=offset,
            query_start=None if self.native_indexer else start_pos,
            attention_mask=attention_mask,
            candidates=candidates,
        )
        if self.is_candidate_source:
            shared_attn.publish(
                "candidate_block_indices", candidate_ids.reshape(bsz, seqlen, 1, candidate_ids.shape[-1])
            )
            shared_attn.publish("candidate_block_length", candidate_lengths.reshape(bsz, seqlen, 1))
        return idxs


def canonical_index_order(indices: torch.Tensor) -> torch.Tensor:
    """Sort valid indices ascending and move ``-1`` padding to the end.

    The fused operator keeps its own top-k order; the eager path sorts. Sparse
    attention accumulates in the given order, so canonicalising the valid
    entries removes an order-only difference without putting ``-1`` at the head
    (which the kernel rejects).
    """
    if indices.numel() == 0:
        return indices
    padding_sort_key = torch.iinfo(indices.dtype).max
    ordered = indices.masked_fill(indices < 0, padding_sort_key).sort(dim=-1).values
    return torch.where(ordered == padding_sort_key, torch.full_like(ordered, -1), ordered)
