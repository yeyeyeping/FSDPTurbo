"""The fused CP indexer must match full-sequence selection."""

from types import SimpleNamespace
from functools import partial

import pytest
import torch

from fsdp_turbo.models.deepseek.deepseek_v41 import context_parallel as cp
from fsdp_turbo.models.deepseek.deepseek_v41.indexer import Indexer, canonical_index_order
from fsdp_turbo.ops import registry
from fsdp_turbo.utils.env import env_flag


@pytest.mark.parametrize(
    "device_type",
    [
        "cpu",
        pytest.param("npu", marks=pytest.mark.skipif(not env_flag("RUN_NPU_TESTS"), reason="requires A5 QLI/QSLI")),
    ],
)
@torch.no_grad()
def test_cp_indexer_matches_full_sequence_and_reuses_candidates(device_type):
    """Compare both CP shards with a single full fused call, through source and consumer layers."""
    if device_type == "npu":
        device = torch.accelerator.current_accelerator()
        assert device is not None and device.type == "npu"
        name = torch.accelerator.get_device_name(device.index).upper()
        if "ASCEND950" not in name and "ASCEND910_95" not in name:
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
        quantized_indexer=device_type == "npu",
        native_indexer=device_type == "npu",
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
    registry.set_ops_backend_config({})
    indexer.select = partial(Indexer.select, indexer)
    full_candidates = (None, None)
    shard_candidates = [None, None]
    for source, consumer in ((False, False), (True, False), (False, True), (False, True)):
        indexer.is_candidate_source, indexer.uses_candidates = source, consumer
        expected, ids, lengths = indexer.select(
            query,
            key,
            weights,
            index_offset=total,
            query_start=0,
            attention_mask=mask,
            candidates=full_candidates if consumer else None,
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
                want_lengths = lengths.reshape(batch, total)[:, rows]
                if indexer.quantized_indexer:
                    want_lengths = want_lengths.masked_fill(~mask[:, rows], 0)
                torch.testing.assert_close(got_lengths, want_lengths)
            if consumer:
                assert next_candidates is not None
            slices.append(actual)
        actual = torch.cat(slices, dim=1)
        if indexer.quantized_indexer:
            expected = expected.masked_fill(~mask.unsqueeze(-1), -1)
        expected = canonical_index_order(expected)
        torch.testing.assert_close(canonical_index_order(actual), expected)
        visible = (torch.arange(1, total + 1, device=device) // ratio).view(1, -1, 1)
        assert ((actual == -1) | ((actual >= total) & (actual < total + visible))).all()
        weights = -weights
    if device_type == "npu":
        for operation in ("quant_lightning_indexer_v2", "quant_sparse_lightning_indexer"):
            implementation = registry._CALLABLE_CACHE[operation]["npu"]
            assert implementation.__module__ == f"fsdp_turbo.ops.{operation}.{operation}_ascendc"
