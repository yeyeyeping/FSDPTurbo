# Copyright (c) 2026, Huawei Technologies Co., Ltd. All rights reserved.
"""Unit tests for the Ulysses x KV-AllGather nesting primitives."""

import unittest
from unittest import mock

import torch

from fsdp_turbo.distributed.context_parallel.batch import (
    balanced_cp_indices,
    load_balanced_chunk_ids,
    split_sequence_batch_balanced,
    split_tensor_to_cp_group,
)
from fsdp_turbo.distributed.context_parallel.kv_allgather.kv_allgather_context_parallel import (
    kv_allgather_context_parallelize_modules,
)
from fsdp_turbo.distributed.context_parallel.kv_allgather.utils import (
    gather_kv_axis_and_reorder,
    interleave_macro_blocks,
    regroup_macro_blocks,
)
from fsdp_turbo.ops.lightning_indexer import lightning_indexer_topk
from fsdp_turbo.ops.sparse_flash_attention.sparse_flash_attention_eager import sparse_flash_attention_eager
from fsdp_turbo.fsdp_turbo_config import CPPlanConfig, DataConfig, DistributedConfig, FSDPTurboConfig
from tests.unit_tests.fake_parallel_state import FakeParallelState


class BalancedSplitTests(unittest.TestCase):
    def test_reorder_ids(self):
        self.assertEqual(load_balanced_chunk_ids(2).tolist(), [0, 2, 3, 1])
        self.assertEqual(load_balanced_chunk_ids(4).tolist(), [0, 2, 4, 6, 7, 5, 3, 1])

    def test_rank_indices(self):
        expected = {
            (0, 0): [0, 1, 12, 13],
            (0, 1): [2, 3, 14, 15],
            (1, 0): [4, 5, 8, 9],
            (1, 1): [6, 7, 10, 11],
        }
        for (k, u), want in expected.items():
            got = balanced_cp_indices(16, 2, 2, k, u)
            self.assertEqual(got.tolist(), want)

    def test_ulysses_size_one_degenerates_to_flat_kvallgather(self):
        # K=2, U=1: rank 0 owns macro chunks 0 and 3; rank 1 owns 1 and 2.
        self.assertEqual(balanced_cp_indices(16, 2, 1, 0, 0).tolist(), list(range(0, 4)) + list(range(12, 16)))
        self.assertEqual(balanced_cp_indices(16, 2, 1, 1, 0).tolist(), list(range(4, 8)) + list(range(8, 12)))

    def test_invalid_divisibility(self):
        with self.assertRaisesRegex(ValueError, "divisible"):
            balanced_cp_indices(10, 2, 2, 0, 0)

    def test_split_dispatch_uses_the_balanced_scheme(self):
        parallel_state = FakeParallelState(kvallgather_size=2, ulysses_size=2, kvallgather_rank=1, ulysses_rank=0)
        tensor = torch.arange(16).view(1, 16)
        batch = {
            "input_ids": tensor,
            "attention_mask": torch.ones(1, 16, dtype=torch.long),
            "position_ids": tensor,
        }
        with mock.patch(
            "fsdp_turbo.distributed.parallel_state.get_parallel_state",
            return_value=parallel_state,
        ):
            split = split_tensor_to_cp_group(tensor, group=object(), dim=1)
            got = split_sequence_batch_balanced(batch, group=object())
        torch.testing.assert_close(split, torch.tensor([[4, 5, 8, 9]]))
        for key in ("input_ids", "position_ids"):
            torch.testing.assert_close(got[key], torch.tensor([[4, 5, 8, 9]]))
        torch.testing.assert_close(got["attention_mask"], torch.ones(1, 4, dtype=torch.long))


class MacroBlockTests(unittest.TestCase):
    def test_regroup_and_interleave(self):
        ulysses_size, micro_len = 2, 2
        # Rank-major gather order [A0, B0, A1, B1].
        gathered = torch.tensor([0, 1, 12, 13, 2, 3, 14, 15])
        regrouped = regroup_macro_blocks(gathered, 0, ulysses_size, micro_len)
        self.assertEqual(regrouped.tolist(), [0, 1, 2, 3, 12, 13, 14, 15])
        back = interleave_macro_blocks(regrouped, 0, ulysses_size, micro_len)
        torch.testing.assert_close(back, gathered)

    def test_gather_kv_axis_reorders_paired_chunks(self):
        # K=2, s=4. The K-axis gather yields [M0, M3, M1, M2].
        gathered = torch.tensor(
            [
                [0, 1, 2, 3],
                [12, 13, 14, 15],
                [4, 5, 6, 7],
                [8, 9, 10, 11],
            ]
        ).reshape(1, 16)
        local = torch.tensor([[0, 1, 2, 3, 12, 13, 14, 15]])
        with mock.patch(
            "fsdp_turbo.distributed.context_parallel.kv_allgather.utils.kv_allgather",
            return_value=gathered,
        ):
            got = gather_kv_axis_and_reorder(local, kv_group=object(), seq_dim=1, kv_size=2)
        torch.testing.assert_close(got, torch.arange(16).view(1, 16))


class PrefixAttentionTests(unittest.TestCase):
    @staticmethod
    def _dense_reference(query, key_value, query_rope, key_rope, topk_indices, scale, offset):
        key_latent = key_value.squeeze(2)
        scores = torch.einsum("bshr,btr->bsht", query.float(), key_latent.float())
        scores = scores + torch.einsum("bshd,btd->bsht", query_rope.float(), key_rope.squeeze(2).float())
        scores = scores * scale
        q_len = query.shape[1]
        k_len = key_value.shape[1]
        key_positions = torch.arange(k_len)
        query_positions = torch.arange(q_len) + offset
        causal = key_positions.view(1, 1, 1, -1) > query_positions.view(1, -1, 1, 1)
        scores = scores.masked_fill(causal, float("-inf"))
        selected = torch.zeros_like(scores, dtype=torch.bool)
        batch, _, heads, _ = scores.shape
        topk = topk_indices.shape[-1]
        selected.scatter_(-1, topk_indices.unsqueeze(2).expand(batch, q_len, heads, topk), True)
        scores = scores.masked_fill(~selected, float("-inf"))
        probs = torch.softmax(scores, dim=-1)
        return torch.einsum("bsht,btr->bshr", probs, key_latent)

    def test_query_offset_matches_dense_causal_reference(self):
        torch.manual_seed(0)
        batch, k_len, q_len, heads, rank, rope_dim = 1, 8, 4, 2, 4, 2
        offset = k_len - q_len
        query = torch.randn(batch, q_len, heads, rank)
        key_value = torch.randn(batch, k_len, 1, rank)
        query_rope = torch.randn(batch, q_len, heads, rope_dim)
        key_rope = torch.randn(batch, k_len, 1, rope_dim)
        # Each query row selects its last two causal keys.
        topk = torch.stack([torch.arange(q_len) + offset - 1, torch.arange(q_len) + offset], dim=-1).unsqueeze(0)

        got, _, _ = sparse_flash_attention_eager(
            query,
            key_value,
            key_value,
            topk,
            0.3,
            rope_head_dim=rope_dim,
            query_rope=query_rope,
            key_rope=key_rope,
            return_softmax_stats=True,
            query_offset=offset,
        )
        want = self._dense_reference(query, key_value, query_rope, key_rope, topk, 0.3, offset)
        torch.testing.assert_close(got, want, rtol=1e-5, atol=1e-6)

    def test_prefix_rejects_misaligned_query_block(self):
        query = torch.randn(1, 4, 2, 4)
        key_value = torch.randn(1, 8, 1, 4)
        query_rope = torch.randn(1, 4, 2, 2)
        key_rope = torch.randn(1, 8, 1, 2)
        topk = torch.zeros(1, 4, 2, dtype=torch.long)
        with self.assertRaisesRegex(ValueError, "suffix of the key prefix"):
            sparse_flash_attention_eager(
                query,
                key_value,
                key_value,
                topk,
                0.3,
                rope_head_dim=2,
                query_rope=query_rope,
                key_rope=key_rope,
                return_softmax_stats=True,
                query_offset=0,
            )


class PrefixIndexerTests(unittest.TestCase):
    def test_prefix_topk_matches_full_sequence_rows(self):
        torch.manual_seed(1)
        batch, total_len, q_len, heads, dim, topk = 1, 8, 4, 2, 4, 2
        offset = total_len - q_len
        key = torch.randn(batch, total_len, 1, dim)
        query = torch.randn(batch, q_len, heads, dim)
        weights = torch.randn(batch, q_len, heads)

        full_query = torch.randn(batch, total_len, heads, dim)
        full_weights = torch.randn(batch, total_len, heads)
        full_query[:, offset:] = query
        full_weights[:, offset:] = weights
        positions = torch.arange(offset, total_len).unsqueeze(0)
        full_positions = torch.arange(total_len).unsqueeze(0)

        prefix_topk, _ = lightning_indexer_topk(query, key, weights, topk, position_ids=positions, return_scores=True)
        full_topk, _ = lightning_indexer_topk(
            full_query, key, full_weights, topk, position_ids=full_positions, return_scores=True
        )
        # The prefix call sees exactly the same causal keys for rows 4..7.
        self.assertTrue(torch.equal(prefix_topk.squeeze(2), full_topk.squeeze(2)[:, offset:]))


class KvallgatherConfigTests(unittest.TestCase):
    def test_native_allows_empty_patches(self):
        FSDPTurboConfig(
            data=DataConfig(max_seq_length=16, batch_size=1),
            distributed=DistributedConfig(
                fully_shard_parallel_size=4,
                kv_allgather_parallel_size=2,
                ulysses_parallel_size=2,
                cp_plan=CPPlanConfig(kv_allgather_native=True, ulysses_function_patches=[]),
            ),
        )

    def test_divisibility_is_validated(self):
        with self.assertRaisesRegex(ValueError, "divisible"):
            FSDPTurboConfig(
                data=DataConfig(max_seq_length=12, batch_size=1),
                distributed=DistributedConfig(
                    kv_allgather_parallel_size=2,
                    ulysses_parallel_size=2,
                    cp_plan=CPPlanConfig(kv_allgather_native=True),
                ),
            )

    def test_batch_size_must_be_one(self):
        with self.assertRaisesRegex(ValueError, "micro batch size 1"):
            FSDPTurboConfig(
                data=DataConfig(max_seq_length=16, batch_size=2),
                distributed=DistributedConfig(
                    kv_allgather_parallel_size=2,
                    cp_plan=CPPlanConfig(kv_allgather_native=True),
                ),
            )


class NativeKvAllgatherSelectionTests(unittest.TestCase):
    def _plan(self, native=False, patches=None):
        return CPPlanConfig(
            kv_allgather_native=native,
            kv_allgather_function_patches=[] if patches is None else patches,
            ulysses_function_patches=[],
        )

    def test_plan_flag_selects_native_without_model_hook(self):
        model = torch.nn.Identity()
        self.assertIs(kv_allgather_context_parallelize_modules(model, object(), self._plan(native=True)), model)

    def test_model_hook_selects_native_and_receives_the_group(self):
        class Model(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.group = None

            def set_context_parallel_group(self, group):
                self.group = group

        model = Model()
        group = object()
        self.assertIs(kv_allgather_context_parallelize_modules(model, group, self._plan()), model)
        self.assertIs(model.group, group)

    def test_native_support_rejects_function_patches(self):
        with self.assertRaisesRegex(ValueError, "cannot be combined with function patches"):
            kv_allgather_context_parallelize_modules(
                torch.nn.Identity(), object(), self._plan(native=True, patches=[{}])
            )

    def test_missing_native_support_requires_patches(self):
        with self.assertRaisesRegex(TypeError, "kv_allgather_native"):
            kv_allgather_context_parallelize_modules(torch.nn.Identity(), object(), self._plan())

    def test_patch_path_is_kept_for_legacy_models(self):
        model = torch.nn.Identity()
        spec = {"target_functions": ["a.b.attention"], "type": "full_attention"}
        with mock.patch(
            "fsdp_turbo.distributed.context_parallel.kv_allgather."
            "kv_allgather_context_parallel.apply_function_patch_specs"
        ) as apply_patches:
            kv_allgather_context_parallelize_modules(model, object(), self._plan(patches=[spec]))
        apply_patches.assert_called_once()


if __name__ == "__main__":
    unittest.main()
