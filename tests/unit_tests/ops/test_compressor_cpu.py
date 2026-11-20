# Copyright (c) 2026, Huawei Technologies Co., Ltd. All rights reserved.

import pytest
import torch

from fsdp_turbo.ops.compressor import fused_compressor


def _reference(x, wkv, wgate, ape, ratio):
    kv = x.float() @ wkv.float().t()
    score = x.float() @ wgate.float().t() + ape[torch.arange(x.size(1)) % ratio]
    complete = x.size(1) // ratio
    kv = kv[:, : complete * ratio].unflatten(1, (complete, ratio))
    score = score[:, : complete * ratio].unflatten(1, (complete, ratio))
    return (kv * score.softmax(dim=2)).sum(dim=2)


def _inputs(seqlen, head_dim=4, hidden=6, ratio=2, seed=0):
    generator = torch.Generator().manual_seed(seed)
    x = torch.randn(1, seqlen, hidden, generator=generator)
    wkv = torch.randn(head_dim, hidden, generator=generator) * 0.1
    wgate = torch.randn(head_dim, hidden, generator=generator) * 0.1
    ape = torch.randn(ratio, head_dim, generator=generator) * 0.1
    return x, wkv, wgate, ape


def _state(block_count, block_size, head_dim):
    # Block id 0 is reserved, so the cache holds one extra row.
    state = torch.zeros(block_count + 1, block_size, 2 * head_dim)
    table = torch.arange(1, block_count + 1, dtype=torch.int32).reshape(1, block_count)
    return state, table


@pytest.mark.parametrize("ratio", [2, 4])
@pytest.mark.parametrize("seqlen", [4, 9])
def test_prefill_matches_reference(ratio, seqlen):
    x, wkv, wgate, ape = _inputs(seqlen, ratio=ratio)
    state, table = _state(4, 8, wkv.size(0))

    output = fused_compressor(
        x,
        wkv,
        wgate,
        state,
        table,
        ape,
        compress_ratio=ratio,
        start_pos=torch.zeros(1, dtype=torch.int32),
    )

    torch.testing.assert_close(output, _reference(x, wkv, wgate, ape, ratio))


def test_prefill_gradients_match_reference():
    ratio = 2
    x, wkv, wgate, ape = _inputs(6, ratio=ratio)
    state, table = _state(2, 8, wkv.size(0))

    leaves = [tensor.detach().clone().requires_grad_() for tensor in (x, wkv, wgate)]
    output = fused_compressor(
        *leaves,
        state,
        table,
        ape,
        compress_ratio=ratio,
        start_pos=torch.zeros(1, dtype=torch.int32),
    )
    output.square().sum().backward()

    reference_leaves = [tensor.detach().clone().requires_grad_() for tensor in (x, wkv, wgate)]
    _reference(*reference_leaves, ape, ratio).square().sum().backward()

    for fused_leaf, reference_leaf in zip(leaves, reference_leaves):
        torch.testing.assert_close(fused_leaf.grad, reference_leaf.grad, rtol=1e-5, atol=1e-6)


def test_decode_finishes_a_group_from_the_cache():
    ratio = 2
    x, wkv, wgate, ape = _inputs(2, ratio=ratio)
    state, table = _state(1, 4, wkv.size(0))

    first = fused_compressor(
        x[:, :1],
        wkv,
        wgate,
        state,
        table,
        ape,
        compress_ratio=ratio,
        start_pos=torch.zeros(1, dtype=torch.int32),
    )
    assert first.shape == (1, 0, wkv.size(0))

    output = fused_compressor(
        x[:, 1:],
        wkv,
        wgate,
        state,
        table,
        ape,
        compress_ratio=ratio,
        start_pos=torch.ones(1, dtype=torch.int32),
    )

    torch.testing.assert_close(output, _reference(x, wkv, wgate, ape, ratio))
