# Copyright (c) 2026, Huawei Technologies Co., Ltd. All rights reserved.
"""CPU regression tests for MiniMax-M3 indexer block selection."""

import textwrap

import pytest
import torch

from fsdp_turbo.fsdp_turbo_config import (
    ModelConfig,
    _dict_to_dataclass,
    load_config_from_yaml,
)
from fsdp_turbo.models.minimax.minimax_m3_1_flash.configuration_minimax_m3_1_flash import (
    MiniMaxM31FlashConfig,
    MiniMaxM31FlashTextConfig,
)
from fsdp_turbo.models.minimax.minimax_m3_1_flash.model import _fix_minimax_m3_1_flash_config
from fsdp_turbo.models.minimax.minimax_m3_1_flash.modeling_minimax_m3_1_flash import (
    MiniMaxM31FlashIndexer,
)


def make_indexer(chunk_size, **config_kwargs):
    config = MiniMaxM31FlashTextConfig(
        hidden_size=12,
        num_hidden_layers=1,
        index_n_heads=2,
        index_head_dim=6,
        index_block_size=4,
        index_topk_blocks=3,
        index_local_blocks=1,
        index_chunk_size=chunk_size,
        layer_types=["minimax_m3_sparse"],
        **config_kwargs,
    )
    return MiniMaxM31FlashIndexer(config, layer_idx=0)


@pytest.mark.parametrize("chunk_size", [1, 3, 4])
def test_chunked_prefill_matches_full_block_selection(chunk_size):
    torch.manual_seed(0)
    indexer = make_indexer(chunk_size)
    hidden_states = torch.randn(2, 11, 12)
    position_ids = torch.arange(11)[None, :].expand(2, -1)
    cos = torch.ones(2, 11, 6)
    sin = torch.zeros(2, 11, 6)

    with torch.no_grad():
        expected = indexer(hidden_states, (cos, sin), None, position_ids)
        indexer.chunk_size = 128
        actual = indexer(hidden_states, (cos, sin), None, position_ids)

    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


def test_cached_decode_uses_the_exact_full_score_path():
    torch.manual_seed(1)
    indexer = make_indexer(1)
    idx_q = torch.randn(1, 2, 1, 6)
    idx_k = torch.randn(1, 1, 11, 6)
    position_ids = torch.tensor([[10]])
    num_key_blocks = 3

    scores = torch.matmul(idx_q, idx_k.transpose(-1, -2))
    scores = torch.nn.functional.pad(
        scores,
        (0, num_key_blocks * indexer.block_size - 11),
        value=float("-inf"),
    )
    expected = scores.view(1, 2, 1, num_key_blocks, indexer.block_size).amax(dim=-1).amax(dim=1)

    actual = indexer._block_scores(idx_q, idx_k, position_ids, num_key_blocks)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


def selected_everything(batch, q_len, num_blocks):
    return torch.arange(num_blocks)[None, None, :].expand(batch, q_len, -1)


def test_block_mask_applies_token_causality_with_padding_mask():
    indexer = make_indexer(8)
    q_len = k_len = 8
    position_ids = torch.arange(q_len)[None, :]
    padding_mask = torch.ones(1, k_len, dtype=torch.long)

    mask = indexer.build_block_mask(
        selected_everything(1, q_len, 2),
        padding_mask,
        k_len,
        torch.float32,
        torch.device("cpu"),
        position_ids,
    )

    allowed = mask == 0
    expected = torch.tril(torch.ones(q_len, k_len, dtype=torch.bool))
    assert torch.equal(allowed[0, 0], expected)


def test_block_mask_hides_padding_keys_for_zero_one_mask():
    indexer = make_indexer(8)
    q_len = k_len = 8
    position_ids = torch.arange(q_len)[None, :]
    padding_mask = torch.tensor([[1, 1, 1, 1, 1, 1, 0, 0]])

    mask = indexer.build_block_mask(
        selected_everything(1, q_len, 2),
        padding_mask,
        k_len,
        torch.float32,
        torch.device("cpu"),
        position_ids,
    )

    allowed = mask == 0
    assert not allowed[0, 0, :, 6:].any()
    assert allowed[0, 0, 5, :6].all()


def test_block_mask_accepts_bool_and_additive_four_dimensional_masks():
    indexer = make_indexer(8)
    q_len = k_len = 8
    position_ids = torch.arange(q_len)[None, :]
    causal = torch.tril(torch.ones(q_len, k_len, dtype=torch.bool))[None, None]
    additive = torch.zeros(1, 1, q_len, k_len).masked_fill(~causal, torch.finfo(torch.float32).min)
    blocks = selected_everything(1, q_len, 2)

    from_bool = indexer.build_block_mask(blocks, causal, k_len, torch.float32, torch.device("cpu"), position_ids)
    from_additive = indexer.build_block_mask(blocks, additive, k_len, torch.float32, torch.device("cpu"), position_ids)

    assert torch.equal(from_bool == 0, causal)
    assert torch.equal(from_additive == 0, causal)


def test_indexer_recompute_cache_reuses_and_clears_indices():
    indexer = make_indexer(4, enable_msa_fast_opt=True, msa_direct_fwd_cache_layer_num=1).train()
    hidden_states = torch.randn(1, 8, 12)
    position_ids = torch.arange(8)[None, :]
    cos = torch.ones(1, 8, 6)
    sin = torch.zeros(1, 8, 6)

    first = indexer(hidden_states, (cos, sin), None, position_ids)
    assert indexer._recompute_cached_indices is first
    assert first._allow_direct_fwd_cache is True

    second = indexer(hidden_states + 10.0, (cos, sin), None, position_ids)
    assert second is first
    assert indexer._recompute_cached_indices is None

    disabled = make_indexer(4, enable_msa_fast_opt=False).train()
    out = disabled(hidden_states, (cos, sin), None, position_ids)
    assert disabled._recompute_cached_indices is None
    assert not hasattr(out, "_allow_direct_fwd_cache")


@pytest.mark.parametrize(
    "plan_kwargs, match",
    [
        ({"index_chunk_size": 0}, "index_chunk_size"),
        ({"index_chunk_size": True}, "index_chunk_size"),
        ({"enable_msa_fast_opt": "yes"}, "enable_msa_fast_opt"),
        ({"msa_direct_fwd_cache_layer_num": -1}, "msa_direct_fwd_cache_layer_num"),
        ({"index_topk_blocks": 0}, "index_topk_blocks"),
    ],
)
def test_minimax_plan_config_rejects_invalid_values(plan_kwargs, match):
    model_args = _dict_to_dataclass(ModelConfig, {"minimax_plan": plan_kwargs}, allow_unknown_config=True)
    with pytest.raises(ValueError, match=match):
        _fix_minimax_m3_1_flash_config(
            MiniMaxM31FlashConfig(text_config=MiniMaxM31FlashTextConfig(index_topk_blocks=16)),
            model_args=model_args,
            feature_args=None,
        )


def test_minimax_plan_yaml_propagates_to_text_config(tmp_path):
    yaml_file = tmp_path / "config.yaml"
    yaml_file.write_text(
        textwrap.dedent(
            """
            model:
              attn_implementation: minimax_m3_msa
              minimax_plan:
                index_chunk_size: 512
                enable_skip_fa_indexer: true
                enable_fa_build_block_mask: true
                enable_msa_fast_opt: false
                enable_indexer_bf16: true
                msa_direct_fwd_cache_layer_num: 4
                index_topk_blocks: 7
            """
        ),
        encoding="utf-8",
    )
    turbo_cfg = load_config_from_yaml(yaml_file)
    assert turbo_cfg.model.minimax_plan["index_chunk_size"] == 512  # pylint: disable=no-member
    hf_cfg = _fix_minimax_m3_1_flash_config(
        MiniMaxM31FlashConfig(text_config=MiniMaxM31FlashTextConfig(index_topk_blocks=16)),
        model_args=turbo_cfg.model,
        feature_args=turbo_cfg,
    )
    text_cfg = hf_cfg.text_config
    assert text_cfg.index_chunk_size == 512
    assert text_cfg.enable_skip_fa_indexer is True
    assert text_cfg.enable_fa_build_block_mask is True
    assert text_cfg.enable_msa_fast_opt is False
    assert text_cfg.enable_indexer_bf16 is True
    assert text_cfg.msa_direct_fwd_cache_layer_num == 4
    assert text_cfg.index_topk_blocks == 7
