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
"""Packed-TND attention over a context-parallel KV prefix.

The query is this rank's segment ``[q_lo, q_hi)``; the KV prefix is assembled
across the CP group by the injected ``TNDRuntime``. Compressed rows and index
keys are exchanged pre-RoPE, like the raw KV stream.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from fsdp_turbo.ops.einsum import einsum
from fsdp_turbo.ops.lightning_indexer import fused_lightning_indexer
from fsdp_turbo.ops.sparse_flash_mla import indexed_sparse_attention

from .attention import Attention
from .indexer import (
    _compute_index_score,
    _topk_by_position,
    canonical_index_order,
    select_candidate_blocks,
)
from .layers import apply_rotary_emb
from .model_args import ModelArgs
from .runtime import ContextParallelAttentionState, TNDDocumentState, _tnd_indexer_state


@dataclass
class _DocumentProjection:
    """Per-document tensors this rank owns before anything is exchanged."""

    segment: object  # distributed DocumentSegment (duck-typed)
    xs: torch.Tensor  # local token slice feeding the projections
    qr: torch.Tensor  # q LoRA output, reused by the indexer
    query: torch.Tensor | None  # Tiled attention projects Q inside the checkpoint.
    freqs_q: torch.Tensor  # this document's RoPE coefficients
    kv_pre: torch.Tensor  # pre-RoPE KV rows produced locally


class CPAttention(Attention):
    """Attention that reads the KV prefix from an injected TND runtime."""

    cp_runtime = None

    def __init__(self, layer_id: int, args: ModelArgs) -> None:
        super().__init__(layer_id, args)
        self.enable_long_sequence_chunking = args.enable_long_sequence_chunking
        self.reuse_tnd_indexer_on_recompute = args.reuse_tnd_indexer_on_recompute

    def forward(
        self,
        x: torch.Tensor,
        start_pos: int,
        *,
        cp_state: ContextParallelAttentionState | None = None,
        **kwargs: object,
    ) -> torch.Tensor | tuple[torch.Tensor, ContextParallelAttentionState]:
        """Return a fresh cross-layer state when called from a TND decoder block."""
        if self.cp_runtime is None:
            return super().forward(x, start_pos, cp_state=cp_state, **kwargs)
        if self.cp_runtime.plan is None or not self.cp_runtime.plan.docs:
            # Missing plan means the trainer did not split; treat it as a config error.
            raise RuntimeError(
                "CPAttention received a batch without a packed-TND plan; set "
                "data.sfa_layout='TND' and keep batch_size=1."
            )
        if cp_state is None:
            return self.forward_tnd(x)
        documents = {key: dict(values) for key, values in cp_state.tnd_documents.items()}
        output = self.forward_tnd(x, documents)
        return output, cp_state._replace(tnd_documents=documents)

    # --- Pipeline ---

    def forward_tnd(self, x: torch.Tensor, state: TNDDocumentState | None = None) -> torch.Tensor:
        """Evaluate local document segments, publishing into the caller-owned state."""
        if x.shape[1] == 0:
            return x
        plan = self.cp_runtime.plan
        projections = self._project_documents(x, plan)
        raw_by_doc, raw_stream, row_ranges = self._exchange_raw(projections, plan)
        latent_by_doc, latent_stream = self._exchange_latent(projections, plan)
        state = self.cp_runtime.shared if state is None else state
        if self.query_tile_size:
            return self._tiled_documents(
                projections, plan, raw_by_doc, raw_stream, latent_by_doc, latent_stream, row_ranges, state
            )
        operands = self._assemble_documents(
            projections, plan, raw_by_doc, raw_stream, latent_by_doc, latent_stream, row_ranges, state
        )
        return self._apply_attention(projections, *operands)

    def _project_documents(self, x: torch.Tensor, plan) -> list[_DocumentProjection]:
        projections = []
        for segment in plan.docs:
            doc_start = plan.cu_ends[segment.doc_id]
            local_lo = doc_start + segment.q_lo - plan.local_start
            length = segment.q_hi - segment.q_lo
            xs = x[:, local_lo : local_lo + length]
            qr = self.q_norm(self.wq_a(xs))
            query = None if self.query_tile_size else self.wq_b(qr).unflatten(-1, (self.n_local_heads, self.head_dim))
            freqs_q = self.freqs_cis[segment.q_lo : segment.q_hi]
            if query is not None:
                query = apply_rotary_emb(query, freqs_q)
            projections.append(
                _DocumentProjection(
                    segment=segment,
                    xs=xs,
                    qr=qr,
                    query=query,
                    freqs_q=freqs_q,
                    kv_pre=self.kv_norm(self.wkv(xs)),
                )
            )
        return projections

    def _exchange_raw(self, projections, plan):
        """Assemble the pre-RoPE raw KV rows every local document needs."""
        runtime = self.cp_runtime
        if plan.exchange_style != "halo_prefix":
            return None, runtime.gather_stream(torch.cat([p.kv_pre for p in projections], dim=1)), None
        row_ranges = plan.row_ranges(1)
        raw_by_doc = runtime.gather_document_rows({p.segment.doc_id: p.kv_pre for p in projections}, 1, "raw")
        return raw_by_doc, None, row_ranges

    def _exchange_latent(self, projections, plan):
        """Assemble the compressed rows this rank reads, pre-RoPE as well."""
        ratio = self.compress_ratio
        if not ratio or not self.is_kv_source:
            return None, None
        runtime = self.cp_runtime
        if plan.exchange_style != "halo_prefix":
            local_latent = [self.compressor(p.xs, 0) for p in projections]
            return None, runtime.gather_stream(torch.cat(local_latent, dim=1), ratio=ratio)
        latent_by_doc = runtime.gather_document_rows(
            {p.segment.doc_id: self.compressor(p.xs, 0) for p in projections}, ratio, "cmp"
        )
        return latent_by_doc, None

    def _assemble_documents(
        self, projections, plan, raw_by_doc, raw_stream, latent_by_doc, latent_stream, row_ranges, state
    ):
        """Per-document attention operands plus the packed operator metadata."""
        window = self.window_size
        ratio = self.compress_ratio
        runtime = self.cp_runtime
        device = projections[0].xs.device

        query_parts, raw_parts, comp_parts, cmp_parts = [], [], [], []
        for projection in projections:
            segment = projection.segment
            buffer_start = 0 if plan.exchange_style == "full_prefix" else max(0, segment.q_lo - (window - 1))
            if raw_by_doc is not None:
                row_lo = row_ranges[segment.doc_id][0]
                raw = raw_by_doc[segment.doc_id][:, buffer_start - row_lo : segment.q_hi - row_lo]
            else:
                doc_start = plan.cu_ends[segment.doc_id]
                raw = raw_stream[:, doc_start + buffer_start : doc_start + segment.q_hi]
            # Keep the gathered pre-RoPE stream unchanged for other readers.
            raw = raw.clone()
            raw = apply_rotary_emb(raw, self.freqs_cis[buffer_start : segment.q_hi])

            query_parts.append(projection.query)
            raw_parts.append(raw)
            if not ratio:
                continue
            compressed, indices = self._compressed_rows(projection, plan, latent_by_doc, latent_stream, state)
            comp_parts.append(compressed)
            cmp_parts.append(indices)

        cu_q, cu_kv, cu_cmp = runtime.cu_seqlens(ratio, device)
        positions = runtime.window_positions(plan, device).reshape(-1, window)
        return (
            torch.cat(query_parts, dim=1).reshape(-1, self.n_local_heads, self.head_dim),
            torch.cat(raw_parts, dim=1).reshape(-1, self.head_dim),
            torch.cat(comp_parts, dim=1).reshape(-1, self.head_dim) if ratio else None,
            torch.cat(cmp_parts, dim=1).reshape(-1, cmp_parts[0].shape[-1]) if ratio else None,
            positions,
            (cu_q, cu_kv, cu_cmp),
        )

    def _compressed_rows(self, projection, plan, latent_by_doc, latent_stream, state):
        """Compressed KV and index top-k for one document."""
        segment = projection.segment
        ratio = self.compress_ratio
        device = projection.xs.device
        rows = segment.q_hi // ratio
        compress_state = state.setdefault(("compress", ratio), {})
        index_key_state = state.setdefault(("index_k", ratio), {})
        topk_state = state.setdefault(("topk", ratio), {})
        candidate_state = state.setdefault(("candidates",), {})

        if self.is_kv_source:
            if latent_by_doc is not None:
                latent = latent_by_doc[segment.doc_id][:, :rows]
            else:
                base = plan.prefix_start(segment.doc_id, ratio)
                latent = latent_stream[:, base : base + rows]
            compressed = latent.clone()
            compressed = apply_rotary_emb(compressed, self.freqs_cis[: rows * ratio : ratio])
            compress_state[segment.doc_id] = compressed
            if self.is_index_source:
                index_key = self.indexer.k_norm(self.indexer.wk(latent))
                index_key = apply_rotary_emb(index_key, self.freqs_cis[: rows * ratio : ratio])
                index_key_state[segment.doc_id] = index_key
        else:
            compressed = compress_state[segment.doc_id]

        if not self.is_index_source:
            return compressed, topk_state[segment.doc_id]

        indexer = self.indexer
        if indexer.use_fused_lightning_indexer:
            indices, candidates = self._index_document(
                projection, index_key_state[segment.doc_id], candidate_state.get(segment.doc_id)
            )
            if indexer.is_candidate_source:
                candidate_state[segment.doc_id] = candidates
            topk_state[segment.doc_id] = indices
            return compressed, indices
        query_index = indexer.wq_b(projection.qr).unflatten(-1, (indexer.n_local_heads, indexer.index_head_dim))
        query_index = apply_rotary_emb(query_index, projection.freqs_q)
        weights = indexer.weights_proj(projection.xs) * (indexer.softmax_scale * indexer.n_heads**-0.5)
        score = _compute_index_score(query_index, index_key_state[segment.doc_id], weights)
        visible = ((segment.q_lo + torch.arange(1, segment.q_hi - segment.q_lo + 1, device=device)) // ratio).unsqueeze(
            -1
        )
        score = score.masked_fill(torch.arange(rows, device=device) >= visible, -torch.inf)
        if indexer.is_candidate_source:
            candidate_state[segment.doc_id] = select_candidate_blocks(
                score,
                visible,
                indexer.candidate_topk_blocks,
                indexer.candidate_block_size,
            )
        elif indexer.uses_candidates:
            score = score.masked_fill(~candidate_state[segment.doc_id], -torch.inf)
        values, selected = _topk_by_position(score, min(indexer.index_topk, rows))
        indices = canonical_index_order(torch.where(values > -torch.inf, selected, -1)).int()
        # Short documents yield narrower rows; pad to one width before concatenation.
        width = indices.shape[-1]
        if width < indexer.index_topk:
            indices = torch.nn.functional.pad(indices, (0, indexer.index_topk - width), value=-1)
        topk_state[segment.doc_id] = indices
        return compressed, indices

    @torch.no_grad()
    def _index_document(self, projection, keys, candidates):
        state = _tnd_indexer_state(self.cp_runtime) if self.reuse_tnd_indexer_on_recompute else {}
        cache = state.get("cache")
        position = state.get("position")
        segment = projection.segment
        key = (self.layer_id, segment.doc_id, segment.q_lo, segment.q_hi)
        if position is not None:
            if position >= len(cache) or cache[position][0] != key:
                raise RuntimeError("TND indexer replay does not match the forward layer/document order.")
            state["position"] += 1
            return cache[position][1]
        result = self._compute_fused_index_tiles(projection, keys, candidates)
        if cache is not None:
            cache.append((key, result))
        return result

    def _compute_fused_index_tiles(self, projection, keys, candidates):
        indexer = self.indexer
        segment = projection.segment
        length = segment.q_hi - segment.q_lo
        ratio = self.compress_ratio
        streaming = self.enable_long_sequence_chunking and indexer.chunking_plan.index_query_tile > 0
        if streaming:
            tile = indexer.chunking_plan.index_query_tile
            tile_size = max(ratio, tile // ratio * ratio)
        else:
            tile_size = length
        indices_parts, candidate_parts, length_parts = [], [], []
        for lo in range(0, length, tile_size):
            hi = min(lo + tile_size, length)
            query = indexer.wq_b(projection.qr[:, lo:hi]).unflatten(-1, (indexer.n_local_heads, indexer.index_head_dim))
            query = apply_rotary_emb(query, projection.freqs_q[lo:hi])
            weights = indexer.weights_proj(projection.xs[:, lo:hi]) * (indexer.softmax_scale * indexer.n_heads**-0.5)
            options = {}
            if indexer.uses_candidates:
                options = dict(
                    candidate_block_size=indexer.candidate_block_size,
                    candidate_block_indices=candidates[0][lo:hi] if streaming else candidates[0],
                    candidate_block_length=candidates[1][lo:hi] if streaming else candidates[1],
                )
            elif indexer.is_candidate_source:
                options = dict(
                    candidate_topk_blocks=indexer.candidate_topk_blocks,
                    candidate_block_size=indexer.candidate_block_size,
                )
            if not streaming:
                # Preserve the BSND candidate-kernel path on devices without QLI/QSLI.
                query = F.pad(query, (0, 0, 0, 0, segment.q_lo, 0))
                weights = F.pad(weights, (0, 0, segment.q_lo, 0))
            indices, blocks, lengths = fused_lightning_indexer(
                query,
                keys[:, : (segment.q_lo + hi) // ratio],
                weights,
                topk=indexer.index_topk,
                compress_ratio=ratio,
                index_offset=0,
                attention_mask=None,
                page_size=indexer.lightning_indexer_page_size,
                **({"query_start": segment.q_lo + lo} if streaming else {}),
                **options,
            )
            if not streaming:
                return canonical_index_order(indices[:, segment.q_lo : segment.q_hi]), (blocks, lengths)
            indices_parts.append(canonical_index_order(indices))
            if blocks is not None:
                candidate_parts.append(blocks)
                length_parts.append(lengths)
        if candidate_parts:
            width = max(part.shape[-1] for part in candidate_parts)
            candidates = (
                torch.cat([F.pad(part, (0, width - part.shape[-1]), value=-1) for part in candidate_parts]),
                torch.cat(length_parts),
            )
        return torch.cat(indices_parts, dim=1), candidates

    def _tiled_documents(
        self, projections, plan, raw_by_doc, raw_stream, latent_by_doc, latent_stream, row_ranges, state
    ):
        outputs = []
        for projection in projections:
            segment = projection.segment
            buffer_start = 0 if raw_by_doc is None else row_ranges[segment.doc_id][0]
            if raw_by_doc is None:
                base = plan.cu_ends[segment.doc_id]
                raw = raw_stream[:, base + buffer_start : base + segment.q_hi]
            else:
                base = row_ranges[segment.doc_id][0]
                raw = raw_by_doc[segment.doc_id][:, buffer_start - base : segment.q_hi - base]
            raw = raw.clone()
            raw = apply_rotary_emb(raw, self.freqs_cis[buffer_start : segment.q_hi])
            compressed, indices = (
                self._compressed_rows(projection, plan, latent_by_doc, latent_stream, state)
                if self.compress_ratio
                else (None, None)
            )
            length = segment.q_hi - segment.q_lo
            alignment = self.compress_ratio or 1
            tile_size = max(alignment, self.query_tile_size // alignment * alignment)
            for lo in range(0, length, tile_size):
                hi = min(lo + tile_size, length)
                outputs.append(
                    checkpoint(
                        self._attention_tile,
                        projection.qr[:, lo:hi],
                        projection.freqs_q[lo:hi],
                        raw,
                        compressed,
                        None if indices is None else indices[:, lo:hi],
                        segment.q_lo + lo,
                        segment.q_lo + hi,
                        buffer_start,
                        use_reentrant=False,
                    )
                )
        return torch.cat(outputs, dim=1)

    def _attention_tile(self, latent, freqs, raw, compressed, indices, start, end, buffer_start):
        query = self.wq_b(latent).unflatten(-1, (self.n_local_heads, self.head_dim))
        query = apply_rotary_emb(query, freqs)
        # Right-align each query tile against its own causal KV prefix.
        raw_start = max(buffer_start, start - self.window_size + 1)
        raw = raw[:, raw_start - buffer_start : end - buffer_start].contiguous().view(-1, self.head_dim)
        cmp_length = end // self.compress_ratio if self.compress_ratio else 0
        cmp = compressed[:, :cmp_length].contiguous().view(-1, self.head_dim) if cmp_length else None
        positions = torch.arange(start, end, device=query.device)[:, None] - self.window_size + 1
        positions = positions + torch.arange(self.window_size, device=query.device)
        positions = torch.where(positions >= raw_start, positions - raw_start, -1).int()

        def bounds(count: int) -> torch.Tensor:
            return torch.tensor([0, count], dtype=torch.int32, device=query.device)

        output = (
            indexed_sparse_attention(
                query.reshape(-1, self.n_local_heads, self.head_dim),
                raw,
                self.attn_sink,
                positions,
                self.softmax_scale,
                compressed_key_value=cmp,
                compressed_topk_indices=indices.reshape(-1, indices.shape[-1]) if cmp_length else None,
                compress_ratio=self.compress_ratio if cmp_length else 1,
                window_size=self.window_size,
                layout="TND",
                cu_seqlens=bounds(end - start),
                cu_seqlens_ori_kv=bounds(raw.shape[0]),
                cu_seqlens_cmp_kv=bounds(cmp_length) if cmp_length else None,
            )
            .clone()
            .unsqueeze(0)
        )
        output = apply_rotary_emb(output, freqs, True)
        output = output.view(1, end - start, self.n_local_groups, -1)
        grouped = einsum("bsgd,grd->bsgr", output, self.wo_a.weight.view(self.n_local_groups, self.o_lora_rank, -1))
        return self.wo_b(grouped.flatten(2)).to(latent.dtype)

    def _apply_attention(self, projections, query, raw, compressed, indices, positions, cu_seqlens) -> torch.Tensor:
        ratio = self.compress_ratio
        model_dtype = projections[0].xs.dtype
        cu_q, cu_kv, cu_cmp = cu_seqlens

        output = indexed_sparse_attention(
            query,
            raw,
            self.attn_sink,
            positions,
            self.softmax_scale,
            compressed_key_value=compressed,
            compressed_topk_indices=indices,
            compress_ratio=ratio or 1,
            window_size=self.window_size,
            layout="TND",
            cu_seqlens=cu_q,
            cu_seqlens_ori_kv=cu_kv,
            cu_seqlens_cmp_kv=cu_cmp if ratio else None,
        )

        outputs = []
        offset = 0
        for projection in projections:
            length = projection.segment.q_hi - projection.segment.q_lo
            attention_output = output[offset : offset + length]
            offset += length
            attention_output = attention_output.clone().unsqueeze(0)
            attention_output = apply_rotary_emb(attention_output, projection.freqs_q, True)
            attention_output = attention_output.view(1, length, self.n_local_groups, -1)
            grouped = einsum(
                "bsgd,grd->bsgr",
                attention_output,
                self.wo_a.weight.view(self.n_local_groups, self.o_lora_rank, -1),
            )
            outputs.append(self.wo_b(grouped.flatten(2)))
        return torch.cat(outputs, dim=1).to(model_dtype)
