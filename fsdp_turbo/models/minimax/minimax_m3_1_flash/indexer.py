# Copyright 2026 the MiniMax AI Team and HuggingFace Team. All rights reserved.
# Copyright (c) 2026, Huawei Technologies Co., Ltd. All rights reserved.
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
"""MiniMax lightning indexer and block selection."""

import torch
import torch.nn.functional as F
from torch import nn
from transformers.cache_utils import Cache

from .configuration_minimax_m3_1_flash import MiniMaxM31FlashTextConfig
from .layers import MiniMaxM31FlashRMSNorm, apply_rotary_pos_emb


class MiniMaxM31FlashIndexer(nn.Module):
    r"""Lightning Indexer for MiniMax M3 sparse attention.

    Scores each query against every key with a small `index_n_heads`-head
    dot-product branch, then max-pools those per-key scores into *blocks* of
    `index_block_size` keys and keeps, per query, the top-`index_topk_blocks`
    key blocks plus the `index_local_blocks` blocks immediately preceding the
    query (always visible). Selection therefore happens at the granularity of a
    *block of keys* rather than individual keys: the expensive main attention
    only has to attend the handful of selected key blocks, which is what makes
    it block-sparse (and cheaper) on long sequences.

    The `index_local_blocks` boosting their score so they always win key slots, the
    same way the deployment block-sparse kernel (MiniMax `topk_sparse`) does it.

    `forward` returns the per-query selected key-block indices
    `[B, S_q, index_topk_blocks]`. Valid indices are left-packed and `-1`
    right-pads the unused slots (future/empty blocks), and the local boost makes
    selections deduplicated -- the exact contract the block-sparse attention
    kernel consumes (it counts the valid entries, then reads them sequentially
    and would double-count a repeated block). The eager/SDPA path instead calls
    `build_block_mask`, which expands the indices into the dense
    `[B, 1, S_q, S_k]` additive mask the standard attention interface expects
    (`0` at every allowed (query, key) pair, `-inf` elsewhere).

    Like DeepSeek-V4's indexer this is purely a *selection* branch: it has no
    value projection and produces no residual output of its own (the upstream
    checkpoint disables the index-value path on every sparse layer).

    TODO: blocks are anchored to absolute key *slots* (the contiguous reshape in
    `forward` and `q_block = slot // block_size`), so left-padding shifts the block
    boundaries and the selection diverges from an unpadded run -- only right-padding
    is equivalent (same limitation as DeepSeek-V4; see `test_right_padding_does_not_leak`
    / the skipped `test_left_padding_compatibility`). For *true* left-padding equivalence
    we'd make blocking content-relative instead of slot-relative:
      1. derive block ids from `position_ids` (content positions, 0 at each row's first
         real token) rather than from absolute slots, and
      2. replace the contiguous `view(..., num_key_blocks, block_size).amax(-1)` key pool
         with a per-row position-binned pool (e.g. `scatter_reduce` over `key_position //
         block_size`), so pad never shifts the boundaries, and
      3. mask padded keys' scores to `-inf` before the pool so a pad key can't win a block
         a top-k slot.
    """

    def __init__(self, config: MiniMaxM31FlashTextConfig, layer_idx: int):
        super().__init__()
        self.config = config
        self.layer_idx = layer_idx
        self.head_dim = config.index_head_dim
        self.num_heads = config.index_n_heads
        self.block_size = config.index_block_size
        self.topk_blocks = config.index_topk_blocks
        self.local_blocks = config.index_local_blocks
        self.q_proj = nn.Linear(config.hidden_size, config.index_n_heads * config.index_head_dim, bias=False)
        self.k_proj = nn.Linear(config.hidden_size, config.index_head_dim, bias=False)
        self.q_norm = MiniMaxM31FlashRMSNorm(config.index_head_dim, eps=config.rms_norm_eps)
        self.k_norm = MiniMaxM31FlashRMSNorm(config.index_head_dim, eps=config.rms_norm_eps)
        self.chunk_size = config.index_chunk_size
        self.enable_msa_fast_opt = config.enable_msa_fast_opt
        self.enable_indexer_bf16 = config.enable_indexer_bf16
        self.msa_direct_fwd_cache_layer_num = config.msa_direct_fwd_cache_layer_num
        self._recompute_cached_indices: torch.Tensor | None = None

    def _block_scores(
        self,
        idx_q: torch.Tensor,
        idx_k: torch.Tensor,
        position_ids: torch.Tensor,
        num_key_blocks: int,
    ) -> torch.Tensor:
        """Pool causal indexer scores without keeping the full S_q x S_k matrix."""
        batch, _, q_len, _ = idx_q.shape
        k_len = idx_k.shape[2]

        # Cached decoding and local_blocks=0 need token-level masking inside the
        # current key block. Keep the exact original path for those cases.
        if q_len != k_len or self.local_blocks < 1:
            pad = num_key_blocks * self.block_size - k_len
            scores = torch.matmul(idx_q, idx_k.transpose(-1, -2))
            k_positions = torch.arange(k_len, device=idx_q.device)
            token_future = k_positions[None, None, None, :] > position_ids[:, None, :, None]
            scores = scores.masked_fill(token_future, float("-inf"))
            if pad:
                scores = F.pad(scores, (0, pad), value=float("-inf"))
            scores = scores.view(batch, self.num_heads, q_len, num_key_blocks, self.block_size)
            return scores.amax(dim=-1).amax(dim=1)

        block_scores = idx_q.new_full((batch, q_len, num_key_blocks), float("-inf"))
        block_ids = torch.arange(num_key_blocks, device=idx_q.device)

        for start in range(0, q_len, self.chunk_size):
            end = min(start + self.chunk_size, q_len)
            key_blocks = -(-end // self.block_size)
            available = min(k_len, key_blocks * self.block_size)

            partial = torch.matmul(
                idx_q[:, :, start:end],
                idx_k[:, :, :available].transpose(-1, -2),
            )
            if available < key_blocks * self.block_size:
                partial = F.pad(
                    partial,
                    (0, key_blocks * self.block_size - available),
                    value=float("-inf"),
                )
            partial = partial.view(batch, self.num_heads, end - start, key_blocks, self.block_size)
            partial = partial.amax(dim=-1).amax(dim=1)

            q_block = position_ids[:, start:end] // self.block_size
            visible = block_ids[:key_blocks][None, None, :] <= q_block[..., None]
            block_scores[:, start:end, :key_blocks] = torch.where(visible, partial, float("-inf"))

        return block_scores

    def forward(
        self,
        hidden_states: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        past_key_values: Cache | None,
        position_ids: torch.Tensor,
    ) -> torch.Tensor:
        fast_opt = self.enable_msa_fast_opt and self.training and past_key_values is None
        if fast_opt and self._recompute_cached_indices is not None:
            cached = self._recompute_cached_indices
            self._recompute_cached_indices = None
            return cached

        with torch.no_grad():
            batch, q_len, _ = hidden_states.shape
            idx_q = self.q_proj(hidden_states).view(batch, q_len, -1, self.head_dim)
            idx_q = self.q_norm(idx_q).transpose(1, 2)  # [B, H_idx, Sq, D]
            idx_k = self.k_proj(hidden_states).view(batch, q_len, 1, self.head_dim)
            idx_k = self.k_norm(idx_k).transpose(1, 2)  # [B, 1, Sq, D]
            cos, sin = position_embeddings
            idx_q, idx_k = apply_rotary_pos_emb(idx_q, idx_k, cos[..., : self.head_dim], sin[..., : self.head_dim])

            if past_key_values is not None:
                idx_k = past_key_values.layers[self.layer_idx].update_index(idx_k)

            k_len = idx_k.shape[2]
            num_key_blocks = -(-k_len // self.block_size)  # ceil-div
            if self.enable_indexer_bf16 and idx_q.dtype in (
                torch.float16,
                torch.bfloat16,
            ):
                score_q, score_k = idx_q, idx_k
            else:
                score_q, score_k = idx_q.float(), idx_k.float()
            block_scores = self._block_scores(
                score_q, score_k, position_ids, num_key_blocks
            )  # -> [B, S_q, num_key_blocks]

            q_block = position_ids // self.block_size  # [B, S_q]

            if self.local_blocks > 0:
                local = torch.arange(self.local_blocks, device=idx_q.device)
                local_idx = (q_block[..., None] - local.view(1, 1, -1)).clamp(min=0)  # [B, S_q, local]
                block_scores.scatter_(-1, local_idx, float("inf"))

            # Slots that fall on a future/empty block keep their `-inf`
            # score, which top-k sorts to the end, so tagging them `-1` yields left-packed block indices
            # with `-1` right-padding which is the format expect by block-sparse attention kernel.
            topk = min(self.topk_blocks, num_key_blocks)
            topk_scores, topk_indices = block_scores.topk(topk, dim=-1)  # [B, S_q, topk]
            result = topk_indices.masked_fill(topk_scores == float("-inf"), -1)
            if fast_opt:
                result._allow_direct_fwd_cache = self.layer_idx < self.msa_direct_fwd_cache_layer_num
                self._recompute_cached_indices = result
            return result

    def build_block_mask(
        self,
        block_indices: torch.Tensor,
        attention_mask: torch.Tensor | None,
        key_length: int,
        dtype: torch.dtype,
        device: torch.device,
        position_ids: torch.Tensor,
    ) -> torch.Tensor:
        """
        We build the full 4D attention mask (Batch, query, key, head)
        """
        batch, q_len, _ = block_indices.shape
        num_key_blocks = -(-key_length // self.block_size)

        # Scatter the kept blocks to `0`; `-1` slots land in a throwaway column we drop afterwards.
        safe = block_indices.masked_fill(block_indices < 0, num_key_blocks)
        bias = block_indices.new_full((batch, q_len, num_key_blocks + 1), float("-inf"), dtype=dtype)
        bias.scatter_(-1, safe, 0.0)
        bias = bias[..., :num_key_blocks]

        block_keep = (
            (bias == 0.0)
            .unsqueeze(-1)
            .expand(batch, q_len, num_key_blocks, self.block_size)
            .reshape(batch, q_len, -1)[..., :key_length]
            .unsqueeze(1)
        )

        # The selected blocks only say which key blocks are visible, so the token-level
        # causal mask is always applied on top of any padding or 4D mask.
        k_positions = torch.arange(key_length, device=device)
        token_future = k_positions[None, None, None, :] > position_ids[:, None, :, None]  # [B, 1, S_q, S_k]
        keep = block_keep & ~token_future
        if attention_mask is not None:
            if attention_mask.ndim == 2:  # padding mask, 1 = valid key
                allowed = attention_mask.bool()[:, None, None, :key_length]
            elif attention_mask.dtype == torch.bool:  # 4D, True = visible
                allowed = attention_mask
            else:  # 4D additive mask, 0 = visible
                allowed = attention_mask == 0
            keep = keep & allowed
        min_dtype = torch.finfo(dtype).min
        return torch.zeros(keep.shape, dtype=dtype, device=device).masked_fill(~keep, min_dtype)


__all__ = ["MiniMaxM31FlashIndexer"]
