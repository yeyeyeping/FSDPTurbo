"""The tiled CP indexer must match the eager path on short reference inputs."""

from types import SimpleNamespace

import pytest
import torch

from fsdp_turbo.models.deepseek.deepseek_v41 import context_parallel as cp
from fsdp_turbo.models.deepseek.deepseek_v41.indexer import _compute_index_score, canonical_index_order
from fsdp_turbo.models.deepseek.deepseek_v41.model_args import LongSequenceChunkingPlan
from fsdp_turbo.ops.registry import get_op
from fsdp_turbo.utils.env import env_flag


def _reference(indexer, query, key, weights, start, total, candidates=None):
    ratio = indexer.compress_ratio
    length = query.shape[1]
    scores = _compute_index_score(query, key, weights)
    visible = (torch.arange(start + 1, start + length + 1) // ratio).view(1, -1, 1)
    scores.masked_fill_(torch.arange(total // ratio) >= visible, -torch.inf)
    if indexer.is_candidate_source:
        candidates = cp._select_candidate_blocks(
            scores, visible, indexer.candidate_topk_blocks, indexer.candidate_block_size
        )
    elif indexer.uses_candidates:
        scores.masked_fill_(~candidates, -torch.inf)
    values, positions = cp._topk_by_position(scores, min(indexer.index_topk, total // ratio))
    positions = torch.where(values > -torch.inf, positions + total, -1)
    return canonical_index_order(positions).int(), candidates


def test_streamed_scores_and_compact_candidates_match_eager():
    plan = LongSequenceChunkingPlan(index_query_tile=3, candidate_query_tile=2, index_key_tile=4)
    torch.manual_seed(7)
    batch, length, total, heads, dim = 2, 8, 16, 3, 4
    query = torch.randn(batch, length, heads, dim)
    weights = torch.randn(batch, length, heads)

    for ratio in (1, 2):
        key = torch.randn(batch, total // ratio, dim)
        indexer = SimpleNamespace(
            chunking_plan=plan,
            compress_ratio=ratio,
            index_topk=3,
            is_candidate_source=False,
            uses_candidates=False,
            candidate_block_size=2,
            candidate_topk_blocks=2,
        )
        for start in (0, length):
            expected, _ = _reference(indexer, query, key, weights, start, total)
            actual, _ = cp._stream_indexer_forward(indexer, query, key, weights, start, total, None)
            torch.testing.assert_close(actual, expected)
            valid = actual >= 0
            assert not ((~valid[..., :-1]) & valid[..., 1:]).any()

    key = torch.randn(batch, total, dim)
    source = SimpleNamespace(
        chunking_plan=plan,
        compress_ratio=1,
        index_topk=3,
        is_candidate_source=True,
        uses_candidates=False,
        candidate_block_size=2,
        candidate_topk_blocks=2,
    )
    consumer = SimpleNamespace(
        chunking_plan=plan,
        compress_ratio=1,
        index_topk=3,
        is_candidate_source=False,
        uses_candidates=True,
        candidate_block_size=2,
        candidate_topk_blocks=2,
    )
    for start in (0, length):
        expected, dense_candidates = _reference(source, query, key, weights, start, total)
        actual, compact_candidates = cp._stream_indexer_forward(source, query, key, weights, start, total, None)
        torch.testing.assert_close(actual, expected)
        restored = torch.zeros_like(dense_candidates)
        for block in range(total // source.candidate_block_size):
            restored[..., block * 2 : (block + 1) * 2] = (compact_candidates == block).any(-1, keepdim=True)
        torch.testing.assert_close(restored, dense_candidates)

        consumer_weights = torch.randn_like(weights)
        expected, _ = _reference(consumer, query, key, consumer_weights, start, total, dense_candidates)
        actual, _ = cp._stream_indexer_forward(consumer, query, key, consumer_weights, start, total, compact_candidates)
        torch.testing.assert_close(actual, expected)


def test_streamed_topk_breaks_equal_scores_by_global_position():
    plan = LongSequenceChunkingPlan(index_query_tile=2, index_key_tile=4)
    indexer = SimpleNamespace(
        chunking_plan=plan,
        compress_ratio=1,
        index_topk=3,
        is_candidate_source=False,
        uses_candidates=False,
        candidate_block_size=2,
        candidate_topk_blocks=2,
    )
    query = torch.zeros(1, 4, 2, 4)
    key = torch.zeros(1, 12, 4)
    weights = torch.ones(1, 4, 2)
    expected, _ = _reference(indexer, query, key, weights, start=8, total=12)
    actual, _ = cp._stream_indexer_forward(indexer, query, key, weights, start=8, total=12, candidates=None)
    torch.testing.assert_close(actual, expected)


@pytest.mark.parametrize(
    "device_type",
    [
        "cpu",
        pytest.param("npu", marks=pytest.mark.skipif(not env_flag("RUN_NPU_TESTS"), reason="requires A5 QLI/QSLI")),
    ],
)
@torch.no_grad()
def test_fused_cp_indexer_matches_full_sequence_and_reuses_candidates(device_type, monkeypatch):
    """Compare both CP shards with a single full fused call, through source and consumer layers."""
    if device_type == "npu":
        from fsdp_turbo.ops.npu.lightning_indexer import _get_npu_device_name, _select_lightning_indexer_backend

        device = torch.accelerator.current_accelerator()
        assert device is not None and device.type == "npu"
        if _select_lightning_indexer_backend(_get_npu_device_name(torch.empty(0, device=device))) != "quant":
            pytest.skip("this CP path targets the Ascend950 quant backend")
        batch, total, heads, dim, topk, block_size, blocks = 2, 2048, 32, 128, 512, 8, 2048
        dtype = torch.bfloat16
    else:
        device = torch.device("cpu")
        batch, total, heads, dim, topk, block_size, blocks = 2, 32, 3, 4, 5, 2, 2
        dtype = torch.float32
    torch.manual_seed(53)
    ratio, length = 2, total // 2
    query = torch.randn(batch, total, heads, dim, dtype=dtype, device=device)
    weights = torch.randn(batch, total, heads, dtype=dtype, device=device)
    key = torch.randn(batch, total // ratio, dim, dtype=dtype, device=device)
    freqs = torch.ones(total, 1, device=device, dtype=torch.complex64)
    mask = torch.ones(batch, total, dtype=torch.bool, device=device)
    mask[0, -3:] = False  # nonzero compression remainder on the last shard
    mask[1, length:] = False  # second sample has no valid Q on that shard
    indexer = SimpleNamespace(
        use_fused_lightning_indexer=True,
        owns_k=False,
        wq_b=torch.nn.Identity(),
        weights_proj=torch.nn.Identity(),
        n_heads=heads,
        n_local_heads=heads,
        index_head_dim=dim,
        rope_head_dim=2,
        softmax_scale=heads**0.5,
        compress_ratio=ratio,
        index_topk=topk,
        candidate_block_size=block_size,
        candidate_topk_blocks=blocks,
        lightning_indexer_page_size=128,
    )
    op = get_op("fused_lightning_indexer", device.type)
    if device_type == "cpu":
        monkeypatch.setattr(cp, "fused_lightning_indexer", op)
    else:
        assert op.__module__ == "fsdp_turbo.ops.npu.lightning_indexer"
    full_candidates = (None, None)
    shard_candidates = [None, None]
    for source, consumer in ((False, False), (True, False), (False, True), (False, True)):
        indexer.is_candidate_source, indexer.uses_candidates = source, consumer
        expected, ids, lengths = op(
            query,
            key,
            weights,
            topk=topk,
            compress_ratio=ratio,
            index_offset=total,
            attention_mask=mask,
            page_size=128,
            candidate_topk_blocks=blocks if source else -1,
            candidate_block_size=block_size if source or consumer else -1,
            candidate_block_indices=full_candidates[0],
            candidate_block_length=full_candidates[1],
        )
        if source:
            full_candidates = (ids, lengths)
        slices = []
        for rank in (0, 1):
            start = rank * length
            rows = slice(start, start + length)
            actual, returned_key, next_candidates, _ = cp._indexer_forward(
                indexer,
                weights[:, rows],
                query[:, rows].flatten(-2).clone(),
                None,
                freqs,
                start,
                total,
                None,
                key,
                shard_candidates[rank],
                attention_mask=mask[:, rows],
            )
            shard_candidates[rank] = next_candidates
            assert returned_key is key
            if source:
                assert isinstance(next_candidates, tuple)
                _, shard_lengths = next_candidates
                got_lengths = shard_lengths.reshape(batch, length)
                want_lengths = lengths.reshape(batch, total)[:, rows].masked_fill(~mask[:, rows], 0)
                torch.testing.assert_close(got_lengths, want_lengths)
            if consumer:
                assert next_candidates is not None
            slices.append(actual)
        actual = torch.cat(slices, dim=1)
        expected = canonical_index_order(expected.masked_fill(~mask.unsqueeze(-1), -1))
        torch.testing.assert_close(canonical_index_order(actual), expected)
        visible = (torch.arange(1, total + 1, device=device) // ratio).view(1, -1, 1)
        assert ((actual == -1) | ((actual >= total) & (actual < total + visible))).all()
        weights = -weights
