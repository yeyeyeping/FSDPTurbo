# Copyright (c) 2026, Huawei Technologies Co., Ltd. All rights reserved.
"""CPU tests for padding handling in the MiniMax-M3 text model."""

import pytest
import torch
from transformers import AutoConfig, AutoModelForCausalLM, AutoModelForImageTextToText

from fsdp_turbo.models.minimax.minimax_m3_1_flash import register_minimax_m3_1_flash
from fsdp_turbo.models.minimax.minimax_m3_1_flash.configuration_minimax_m3_1_flash import (
    LEGACY_MINIMAX_M3_VL_MODEL_TYPE,
    LEGACY_MINIMAX_M3_VL_TEXT_MODEL_TYPE,
    LEGACY_MINIMAX_M3_VL_VISION_MODEL_TYPE,
    MiniMaxM31FlashConfig,
    MiniMaxM31FlashTextConfig,
    MiniMaxM31FlashVisionConfig,
)
from fsdp_turbo.models.minimax.minimax_m3_1_flash.modeling_minimax_m3_1_flash import (
    MiniMaxM31FlashTextModel,
)

SEQUENCE_LENGTH = 12
VALID_LENGTH = 9


def make_text_model(attn_implementation):
    config = MiniMaxM31FlashTextConfig(
        vocab_size=64,
        hidden_size=32,
        intermediate_size=16,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
        num_experts_per_tok=2,
        num_local_experts=4,
        dense_intermediate_size=32,
        shared_intermediate_size=16,
        rotary_dim=4,
        index_n_heads=2,
        index_head_dim=8,
        index_block_size=4,
        index_topk_blocks=2,
        index_local_blocks=1,
        max_position_embeddings=64,
        rope_parameters={
            "rope_type": "default",
            "rope_theta": 10000.0,
            "partial_rotary_factor": 0.5,
        },
        layer_types=["full_attention", "minimax_m3_sparse"],
        mlp_layer_types=["dense", "dense"],
        bos_token_id=1,
        eos_token_id=2,
    )
    config._attn_implementation = attn_implementation
    return MiniMaxM31FlashTextModel(config).eval()


def padded_attention_mask():
    attention_mask = torch.ones(1, SEQUENCE_LENGTH, dtype=torch.long)
    attention_mask[:, VALID_LENGTH:] = 0
    return attention_mask


@pytest.mark.parametrize("attn_implementation", ["eager", "sdpa"])
def test_valid_tokens_do_not_depend_on_padding_tokens(attn_implementation):
    torch.manual_seed(0)
    model = make_text_model(attn_implementation)
    input_ids = torch.randint(0, 64, (1, SEQUENCE_LENGTH))
    other_padding = input_ids.clone()
    other_padding[:, VALID_LENGTH:] = (other_padding[:, VALID_LENGTH:] + 1) % 64
    attention_mask = padded_attention_mask()

    with torch.no_grad():
        first = model(input_ids=input_ids, attention_mask=attention_mask, use_cache=False)
        second = model(input_ids=other_padding, attention_mask=attention_mask, use_cache=False)

    torch.testing.assert_close(
        first.last_hidden_state[:, :VALID_LENGTH],
        second.last_hidden_state[:, :VALID_LENGTH],
        rtol=1e-5,
        atol=1e-5,
    )


def test_msa_rejects_padded_batches():
    model = make_text_model("eager")
    model.config._attn_implementation = "minimax_m3_msa"
    input_ids = torch.randint(0, 64, (1, SEQUENCE_LENGTH))

    with pytest.raises(ValueError, match="does not support padded batches"):
        model(input_ids=input_ids, attention_mask=padded_attention_mask(), use_cache=False)


def make_msa_model(attn_implementation):
    register_minimax_m3_1_flash()
    config = MiniMaxM31FlashTextConfig(
        vocab_size=64,
        hidden_size=32,
        intermediate_size=16,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=128,
        num_experts_per_tok=2,
        num_local_experts=4,
        dense_intermediate_size=32,
        shared_intermediate_size=16,
        rotary_dim=64,
        index_n_heads=2,
        index_head_dim=8,
        index_block_size=4,
        index_topk_blocks=3,
        index_local_blocks=1,
        max_position_embeddings=64,
        rope_parameters={
            "rope_type": "default",
            "rope_theta": 10000.0,
            "partial_rotary_factor": 0.5,
        },
        layer_types=["minimax_m3_sparse", "minimax_m3_sparse"],
        mlp_layer_types=["dense", "dense"],
        bos_token_id=1,
        eos_token_id=2,
    )
    config._attn_implementation = attn_implementation
    return MiniMaxM31FlashTextModel(config).eval()


def test_msa_can_be_selected_and_matches_dense_when_all_blocks_are_kept():
    torch.manual_seed(0)
    eager_model = make_msa_model("eager")
    msa_model = make_msa_model("minimax_m3_msa")
    msa_model.load_state_dict(eager_model.state_dict())
    input_ids = torch.randint(0, 64, (1, SEQUENCE_LENGTH))

    with torch.no_grad():
        expected = eager_model(input_ids=input_ids, use_cache=False)
        actual = msa_model(input_ids=input_ids, use_cache=False)

    torch.testing.assert_close(actual.last_hidden_state, expected.last_hidden_state, rtol=1e-4, atol=1e-4)


@pytest.mark.parametrize(
    ("legacy_model_type", "config_class"),
    [
        (LEGACY_MINIMAX_M3_VL_MODEL_TYPE, MiniMaxM31FlashConfig),
        (LEGACY_MINIMAX_M3_VL_TEXT_MODEL_TYPE, MiniMaxM31FlashTextConfig),
        (LEGACY_MINIMAX_M3_VL_VISION_MODEL_TYPE, MiniMaxM31FlashVisionConfig),
    ],
)
def test_released_config_model_types_load_canonical_flash_configs(legacy_model_type, config_class):
    register_minimax_m3_1_flash()

    assert isinstance(AutoConfig.for_model(legacy_model_type), config_class)


def test_released_configs_have_local_auto_model_mappings():
    register_minimax_m3_1_flash()
    multimodal_type = type(AutoConfig.for_model(LEGACY_MINIMAX_M3_VL_MODEL_TYPE))
    text_type = type(AutoConfig.for_model(LEGACY_MINIMAX_M3_VL_TEXT_MODEL_TYPE))

    assert multimodal_type in AutoModelForImageTextToText._model_mapping
    assert text_type in AutoModelForCausalLM._model_mapping
