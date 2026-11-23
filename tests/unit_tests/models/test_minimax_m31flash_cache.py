# Copyright (c) 2026, Huawei Technologies Co., Ltd. All rights reserved.
"""CPU regression tests for the MiniMax-M3 sparse cache layer."""

import pytest
import torch

from fsdp_turbo.models.minimax.minimax_m3_1_flash.layers import (
    MiniMaxM31FlashSparseCacheLayer,
)


def filled_layer(length):
    layer = MiniMaxM31FlashSparseCacheLayer()
    keys = torch.randn(1, 1, length, 4)
    layer.update(keys, keys.clone())
    layer.update_index(torch.randn(1, 1, length, 4))
    return layer


@pytest.mark.parametrize("max_length", [6, 0, -3, -10, 20])
def test_crop_keeps_index_keys_aligned_with_kv_cache(max_length):
    layer = filled_layer(10)

    layer.crop(max_length)

    assert layer.idx_keys.shape[-2] == layer.get_seq_length()


@pytest.mark.parametrize(("max_length", "expected_length"), [(6, 6), (-3, 7), (20, 10)])
def test_crop_resolves_negative_lengths_once(max_length, expected_length):
    layer = filled_layer(10)

    layer.crop(max_length)

    assert layer.get_seq_length() == expected_length
    assert layer.idx_keys.shape[-2] == expected_length
