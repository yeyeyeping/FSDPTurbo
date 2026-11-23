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

"""Compressed KV projection and pooling for DeepSeek-V4.1 attention."""

import math

import torch
from torch import nn

from fsdp_turbo.ops.compressor import compressor

from .layers import Linear, RMSNorm
from .model_args import ModelArgs
from .utils import _packed_sequence_lengths, _sequence_slices


class Compressor(nn.Module):
    """Pools `compress_ratio` consecutive tokens into one KV latent with a learned softmax gate.

    Returns the latent before RoPE, or None while a group is still filling up -- so during decode it
    only yields every `compress_ratio` steps, holding the partial group in `state_cache`.
    Pre-RoPE is deliberate: the indexer needs the unrotated form, so Attention rotates afterwards.
    """

    def __init__(self, args: ModelArgs, layer_id: int) -> None:
        super().__init__()
        compress_ratio = args.compress_ratios[layer_id]
        head_dim = args.head_dim
        self.compress_ratio = compress_ratio
        self.head_dim = head_dim
        self.norm = RMSNorm(head_dim, args.norm_eps)
        # ratio 1 is a plain projection, so it stays in the checkpoint's bf16; the softmax pooling
        # above ratio 1 runs in fp32, so those weights are promoted to fp32 to match
        self.wkv = Linear(args.dim, head_dim, dtype=torch.float32 if compress_ratio > 1 else torch.bfloat16)
        if compress_ratio > 1:
            self.wgate = Linear(args.dim, head_dim, dtype=torch.float32)
            self.state_block_size = min(args.max_seq_len, 1024)
            self._decode_table_shape = (
                args.max_batch_size,
                math.ceil(args.max_seq_len / self.state_block_size),
            )
            # Training receives CP-local tokens; defer storage until their actual shape is known.
            self.register_buffer("state_cache", None, persistent=False)
            self.register_buffer("state_block_table", None, persistent=False)
            self.register_buffer("ape", torch.zeros(compress_ratio, head_dim, dtype=torch.float32), persistent=False)

    def forward(
        self, x: torch.Tensor, start_pos: int, *, cu_seqlens: torch.Tensor | None = None
    ) -> torch.Tensor | None:
        """Compress complete groups without crossing packed document boundaries."""
        bsz, seqlen, _ = x.size()
        ratio, dtype = self.compress_ratio, x.dtype
        packed_lengths = _packed_sequence_lengths(seqlen, cu_seqlens) if start_pos == 0 else None
        if packed_lengths is not None:
            compressed_parts = [self(x[:, start:end], 0) for start, end in _sequence_slices(packed_lengths)]
            if any(part is None for part in compressed_parts):
                raise ValueError(
                    f"Every packed TND document must contain at least one complete compression group for ratio {ratio}."
                )
            return torch.cat(compressed_parts, dim=1)
        if ratio == 1:  # one token per group: nothing to pool, so no gate and no fp32
            return self.norm(self.wkv(x))

        positions = torch.full((bsz,), start_pos, dtype=torch.int32, device=x.device)
        used_state_blocks = math.ceil((start_pos + seqlen) / self.state_block_size)
        table_shape = (bsz, used_state_blocks) if self.training and start_pos == 0 else self._decode_table_shape
        if self.state_block_table is None or self.state_block_table.shape != table_shape:
            state_blocks = math.prod(table_shape)
            # Block zero is reserved by the operator; inference keeps its full decode capacity.
            self.state_cache = x.new_zeros(
                1 + state_blocks, self.state_block_size, 2 * self.head_dim, dtype=torch.float32
            )
            self.state_block_table = torch.arange(1, 1 + state_blocks, dtype=torch.int32, device=x.device).reshape(
                table_shape
            )
        state_block_table = self.state_block_table[:bsz, :used_state_blocks].contiguous()
        compressed = compressor(
            x,
            self.wkv.weight,
            self.wgate.weight,
            self.state_cache,
            state_block_table,
            self.ape,
            compress_ratio=ratio,
            start_pos=positions,
        )
        if start_pos == 0:
            complete_groups = seqlen // ratio
            if complete_groups == 0:
                return None
            compressed = compressed[:, :complete_groups]
        elif (start_pos + seqlen) % ratio != 0:
            return None
        return self.norm(compressed.to(dtype))
