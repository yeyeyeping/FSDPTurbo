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

"""PyTorch reference for the compressed-KV operator."""

import torch
import torch.nn.functional as F

from fsdp_turbo.ops.registry import register_op


@register_op("compressor", "eager")
def compressor_eager(
    x: torch.Tensor,
    wkv: torch.Tensor,
    wgate: torch.Tensor,
    state_cache: torch.Tensor,
    state_block_table: torch.Tensor,
    ape: torch.Tensor,
    *,
    compress_ratio: int,
    start_pos: torch.Tensor,
) -> torch.Tensor:
    """Pool ``compress_ratio`` tokens into one gated KV latent.

    Mirrors the CANN operator contract: FP32 projections, a per-slot ``ape``
    bias on the gate scores, and a per-token state cache addressed through
    ``state_block_table``. Only tokens before ``start_pos`` (decode) are read
    back from the cache, so prefill groups stay on the autograd graph.
    Gradients stop at the cache boundary: like the CANN backward, they are
    recomputed from the current chunk and never flow through ``state_cache``.
    """
    batch_size, seqlen, _ = x.shape
    head_dim = wkv.shape[0]
    block_size = state_cache.shape[1]
    # Accumulate both projection gradients in FP32 before casting back to x.dtype.
    projected_inputs = x.float()
    projected_kv = F.linear(projected_inputs, wkv.float())
    projected_score = F.linear(projected_inputs, wgate.float())
    outputs = []
    for batch in range(batch_size):
        begin = int(start_pos[batch])
        kv = projected_kv[batch]
        positions = begin + torch.arange(seqlen, device=x.device)
        score = projected_score[batch] + ape[positions % compress_ratio]

        block_ids = state_block_table[batch][positions // block_size]
        rows = positions % block_size
        state_cache[block_ids, rows, :head_dim] = kv.detach()
        state_cache[block_ids, rows, head_dim:] = score.detach()

        first_group = begin // compress_ratio
        group_count = (begin + seqlen) // compress_ratio - first_group
        if group_count == 0:
            outputs.append(x.new_empty((0, head_dim), dtype=torch.float32))
        elif begin % compress_ratio == 0:
            kv_groups = kv[: group_count * compress_ratio].unflatten(0, (group_count, compress_ratio))
            score_groups = score[: group_count * compress_ratio].unflatten(0, (group_count, compress_ratio))
            outputs.append((kv_groups * score_groups.softmax(dim=1)).sum(dim=1))
        else:  # the first group started before this chunk: finish it from the cache
            pooled = []
            for group in range(first_group, first_group + group_count):
                absolute = torch.arange(group * compress_ratio, (group + 1) * compress_ratio, device=x.device)
                local = absolute - begin
                inside = local >= 0
                kv_group = kv[local[inside]]
                score_group = score[local[inside]]
                if not inside.all():
                    cached = state_cache[
                        state_block_table[batch][absolute[~inside] // block_size],
                        absolute[~inside] % block_size,
                    ]
                    kv_group = torch.cat((cached[:, :head_dim], kv_group))
                    score_group = torch.cat((cached[:, head_dim:], score_group))
                pooled.append((kv_group * score_group.softmax(dim=0)).sum(dim=0))
            outputs.append(torch.stack(pooled))
    return torch.stack(outputs)
