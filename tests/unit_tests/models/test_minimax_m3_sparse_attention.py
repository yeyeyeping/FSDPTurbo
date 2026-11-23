# Copyright (c) 2026, Huawei Technologies Co., Ltd. All rights reserved.
"""CPU semantic test for block-sparse attention."""

import torch

from fsdp_turbo.ops.block_sparse_attention import block_sparse_attention
from fsdp_turbo.ops.block_sparse_attention.block_sparse_attention_ascendc import (
    _bnkq_from_csr_meta,
    _build_backward_bnkq,
    _fast_csr_and_bnkq_meta,
)


def test_all_blocks_match_full_causal_attention():
    torch.manual_seed(0)
    query = torch.randn(1, 2, 5, 4)
    key = torch.randn(1, 1, 5, 4)
    value = torch.randn(1, 1, 5, 4)
    block_indices = torch.tensor([[[0, 1, 2], [0, 1, 2], [0, 1, 2], [0, 1, 2], [0, 1, 2]]])
    scale = 0.5

    actual = block_sparse_attention(query, key, value, block_indices, scale, block_size=2, topk_blocks=3)

    repeated_key = key.repeat_interleave(2, dim=1)
    repeated_value = value.repeat_interleave(2, dim=1)
    scores = torch.matmul(query, repeated_key.transpose(-1, -2)).float() * scale
    causal = torch.triu(torch.ones(5, 5, dtype=torch.bool), diagonal=1)
    scores = scores.masked_fill(causal, -torch.inf)
    probabilities = torch.softmax(scores, dim=-1).to(value.dtype)
    expected = torch.matmul(probabilities, repeated_value).transpose(1, 2)

    torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-6)


def test_fast_csr_and_bnkq_meta_matches_reference_backward_bnkq():
    block_size = 4
    kv_len = 16
    num_kv_blocks = kv_len // block_size
    num_kv_heads = 4
    positions = torch.arange(kv_len, dtype=torch.int32)
    q_blocks = positions // block_size
    offsets = torch.arange(2, dtype=torch.int32)
    starts = (q_blocks - 1).clamp_min(0)
    indices = starts[:, None] + offsets[None, :]
    valid = indices <= q_blocks[:, None]
    block_indices = torch.where(valid, indices, torch.full_like(indices, -1)).unsqueeze(0)
    block_indices = block_indices.expand(2, -1, -1).contiguous()

    (
        _row_ptr,
        _q_indices,
        _slot_indices,
        sorted_rows,
        row_ptr_1h,
        q_indices_1h,
        counts_1h,
        keep,
    ) = _fast_csr_and_bnkq_meta(block_indices, num_kv_heads, block_size, kv_len)
    actual_indices, actual_count = _bnkq_from_csr_meta(
        sorted_rows,
        row_ptr_1h,
        q_indices_1h,
        counts_1h,
        keep,
        batch=2,
        num_kv_heads=num_kv_heads,
        num_kv_blocks=num_kv_blocks,
        q_len=kv_len,
    )
    expected_indices, expected_count = _build_backward_bnkq(block_indices, num_kv_heads, num_kv_blocks)

    assert torch.equal(actual_indices, expected_indices)
    assert torch.equal(actual_count, expected_count)
