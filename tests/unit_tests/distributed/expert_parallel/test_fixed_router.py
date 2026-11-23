# Copyright (c) 2026, Huawei Technologies Co., Ltd. All rights reserved.
"""Unit tests for the EP fixed-router debug helper.

These tests are CPU-only and exercise the deterministic round-robin route
that ``fixed_router_for_debug`` regenerates on every forward.
"""

import torch

from fsdp_turbo.distributed.expert_parallel.utils import fixed_router_for_debug


def test_fixed_router_route_is_round_robin_with_uniform_weights():
    num_tokens, top_k, num_global_experts = 1000, 8, 256
    empty_index = torch.empty(num_tokens, top_k, dtype=torch.int64)
    empty_weights = torch.empty(num_tokens, top_k, dtype=torch.float32)

    index, weights = fixed_router_for_debug(empty_index, empty_weights, num_global_experts)
    assert index.shape == (num_tokens, top_k)
    assert weights.shape == (num_tokens, top_k)
    assert torch.allclose(weights, torch.full_like(weights, 1.0 / top_k))

    token_ids = torch.arange(num_tokens).unsqueeze(1)
    choices = torch.arange(top_k).unsqueeze(0)
    assert torch.equal(index, (token_ids + choices) % num_global_experts)


def test_fixed_router_route_handles_1d_topk():
    num_tokens, num_global_experts = 10, 8
    empty_index = torch.empty(num_tokens, dtype=torch.int64)
    empty_weights = torch.empty(num_tokens, dtype=torch.float32)

    index, weights = fixed_router_for_debug(empty_index, empty_weights, num_global_experts)
    assert index.shape == (num_tokens,)
    assert weights.shape == (num_tokens,)
    assert torch.equal(index, torch.arange(num_tokens) % num_global_experts)
    assert torch.allclose(weights, torch.ones(num_tokens))
