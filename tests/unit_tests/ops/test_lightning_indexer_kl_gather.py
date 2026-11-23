# Copyright (c) 2026, Huawei Technologies Co., Ltd. All rights reserved.
"""CPU equivalence test for the chunked DSA indexer KL loss.

At long sequence lengths the CPU reference switches from the dense masked
reference to a row-chunked implementation. The chunked path must match the
dense one in loss and in the gradients of the indexer inputs, which is what
this test pins down without needing an accelerator.
"""

import math
import unittest
from unittest import mock

import torch

from fsdp_turbo.ops.lightning_indexer import lightning_indexer_eager as indexer_reference
from fsdp_turbo.ops.lightning_indexer import lightning_indexer_kl_loss

SEQ_LEN = 8
TOPK = 4
INDEX_HEADS = 2
QUERY_HEADS = 2
HEAD_DIM = 8
ROPE_DIM = 4
KV_WIDTH = 8
SOFTMAX_SCALE = 1.0 / math.sqrt(QUERY_HEADS * HEAD_DIM)


def build_inputs():
    torch.manual_seed(0)
    return (
        (torch.randn(1, SEQ_LEN, QUERY_HEADS, KV_WIDTH) * 0.5).to(torch.bfloat16),
        (torch.randn(1, SEQ_LEN, 1, KV_WIDTH) * 0.5).to(torch.bfloat16),
        (torch.randn(1, SEQ_LEN, INDEX_HEADS, HEAD_DIM) * 0.5).to(torch.bfloat16),
        (torch.randn(1, SEQ_LEN, 1, HEAD_DIM) * 0.5).to(torch.bfloat16),
        (torch.randn(1, SEQ_LEN, INDEX_HEADS) * 0.5).to(torch.bfloat16),
        # Top-k selections are unique per row; the masked reference deduplicates.
        torch.stack([torch.randperm(SEQ_LEN)[:TOPK] for _ in range(SEQ_LEN)]).unsqueeze(0).to(torch.int32),
        (torch.randn(1, SEQ_LEN, QUERY_HEADS, ROPE_DIM) * 0.5).to(torch.bfloat16),
        (torch.randn(1, SEQ_LEN, 1, ROPE_DIM) * 0.5).to(torch.bfloat16),
    )


def run_loss(loss_fn):
    """Run ``loss_fn`` on fresh leaves and return the loss plus indexer grads."""
    query, key, query_index, key_index, head_weights, topk_indices, query_rope, key_rope = build_inputs()
    leaves = [t.clone().requires_grad_(True) for t in (query_index, key_index, head_weights)]
    loss = loss_fn(
        query,
        key,
        leaves[0],
        leaves[1],
        leaves[2],
        topk_indices,
        query_rope,
        key_rope,
        SOFTMAX_SCALE,
    )
    loss.backward()
    return loss.detach(), [leaf.grad for leaf in leaves]


def dense_reference(query, key, query_index, key_index, head_weights, topk_indices, query_rope, key_rope, scale):
    return indexer_reference._kl_loss_dense(
        query_index,
        key_index.squeeze(2),
        head_weights,
        query,
        key.squeeze(2),
        query_rope,
        key_rope.squeeze(2),
        topk_indices,
        scale,
    )


def chunked_reference(query, key, query_index, key_index, head_weights, topk_indices, query_rope, key_rope, scale):
    return indexer_reference._kl_loss_chunked(
        query_index,
        key_index.squeeze(2),
        head_weights,
        query,
        key.squeeze(2),
        query_rope,
        key_rope.squeeze(2),
        topk_indices,
        scale,
    )


def public_op(query, key, query_index, key_index, head_weights, topk_indices, query_rope, key_rope, scale):
    return lightning_indexer_kl_loss(
        query_index,
        key_index,
        head_weights,
        query,
        key,
        query_rope=query_rope,
        key_rope=key_rope,
        indices=topk_indices,
        maximum=None,
        denominator=None,
        scale=scale,
    )


class LightningIndexerKlLossTests(unittest.TestCase):
    def assert_grads_close(self, actual, expected):
        for name, got, want in zip(("query_index", "key_index", "head_weights"), actual, expected):
            self.assertIsNotNone(got, name)
            torch.testing.assert_close(got.float(), want.float(), rtol=5e-2, atol=1e-3, msg=name)

    def test_chunked_path_matches_dense_reference(self):
        loss_dense, grads_dense = run_loss(dense_reference)
        loss_chunked, grads_chunked = run_loss(chunked_reference)
        torch.testing.assert_close(loss_chunked.float(), loss_dense.float(), rtol=1e-4, atol=1e-5)
        self.assert_grads_close(grads_chunked, grads_dense)

    def test_public_op_dispatches_to_the_chunked_path(self):
        loss_dense, grads_dense = run_loss(dense_reference)
        with mock.patch.object(indexer_reference, "_DENSE_KL_LIMIT_BYTES", 0):
            loss_chunked, grads_chunked = run_loss(public_op)
        torch.testing.assert_close(loss_chunked.float(), loss_dense.float(), rtol=1e-4, atol=1e-5)
        self.assert_grads_close(grads_chunked, grads_dense)


if __name__ == "__main__":
    unittest.main()
