# Copyright 2026 Huawei Technologies Co., Ltd.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Compare real KDA/MLA packing with independent image/text documents."""

import pytest
import torch

from fsdp_turbo.models.kimi.kimi_k3.configuration_kimi_k3 import KimiK3Config
from fsdp_turbo.models.kimi.kimi_k3.modeling_kimi_k3 import KimiK3ForConditionalGeneration


@pytest.fixture(name="model")
def build_model(monkeypatch):
    """Use the real model with small CPU dimensions and both attention types."""
    from fsdp_turbo.models.kimi.kimi_k3 import kimi_moe_patch, modeling_kimi_k3, modeling_kimi_linear

    for module in (kimi_moe_patch, modeling_kimi_k3, modeling_kimi_linear):
        monkeypatch.setattr(module, "get_accelerator_name", lambda: "cpu")
    config = KimiK3Config(
        media_placeholder_token_id=63,
        text_config=dict(
            vocab_size=64,
            hidden_size=32,
            intermediate_size=64,
            num_hidden_layers=2,
            num_attention_heads=2,
            head_dim=16,
            num_experts=4,
            num_experts_per_token=2,
            num_shared_experts=1,
            moe_intermediate_size=16,
            hidden_act="silu",
            q_lora_rank=16,
            kv_lora_rank=16,
            qk_nope_head_dim=16,
            qk_rope_head_dim=8,
            v_head_dim=16,
            mla_use_nope=True,
            use_cache=False,
            use_grouped_expert_matmul=False,
            use_eager_situ_glu=True,
            linear_attn_config={
                "kda_layers": [1],
                "full_attn_layers": [2],
                "head_dim": 16,
                "num_heads": 2,
                "short_conv_kernel_size": 4,
            },
        ),
        vision_config=dict(
            patch_size=2,
            init_pos_emb_height=4,
            init_pos_emb_width=4,
            init_pos_emb_time=1,
            pos_emb_type="divided_fixed",
            vt_hidden_size=32,
            vt_num_attention_heads=2,
            vt_num_hidden_layers=1,
            vt_intermediate_size=64,
            mm_hidden_size=32,
            text_hidden_size=32,
            merge_kernel_size=[2, 2],
            merge_type="sd2_tpool",
            mm_projector_type="patchmergerv2",
            projector_ln_eps=1e-5,
            projector_hidden_act="gelu",
            norm_type="rmsnorm",
            qkv_hidden_size=96,
            attn_bias=False,
            linear_bias=False,
            patch_embed_proj_bias=False,
        ),
    )
    config.text_config._attn_implementation = "eager"
    config.vision_config._attn_implementation = "eager"
    torch.manual_seed(42)
    return KimiK3ForConditionalGeneration(config).eval()


@pytest.mark.parametrize("padding", [0, 2])
def test_packed_logits_loss_and_gradients_match_separate_documents(model, padding):
    """Image expansion, KDA resets, MLA isolation and label shifts must agree."""
    tokens = torch.tensor([[3, 63, 4, 5, 6, 7, 63, 8, 9] + [0] * padding])
    labels = tokens.masked_fill(tokens == 0, -100)
    original_labels = labels.clone()
    pixels = torch.randn(32, 3, 2, 2, requires_grad=True)
    grids = torch.tensor([[1, 4, 4], [1, 4, 4]])
    packed = model(
        input_ids=tokens,
        attention_mask=tokens.ne(0),
        labels=labels,
        pixel_values=pixels,
        grid_thws=grids,
        cu_seqlens=torch.tensor([[0, 5, tokens.shape[1]]], dtype=torch.int32),
        use_cache=False,
    )
    first = model(
        input_ids=tokens[:, :5],
        attention_mask=tokens[:, :5].ne(0),
        labels=labels[:, :5],
        pixel_values=pixels[:16],
        grid_thws=grids[:1],
        use_cache=False,
    )
    second = model(
        input_ids=tokens[:, 5:],
        attention_mask=tokens[:, 5:].ne(0),
        labels=labels[:, 5:],
        pixel_values=pixels[16:],
        grid_thws=grids[1:],
        use_cache=False,
    )
    expected_logits = torch.cat((first.logits, second.logits), dim=1)
    torch.testing.assert_close(packed.logits[:, :15], expected_logits[:, :15], rtol=1e-4, atol=1e-5)
    expected_loss = (first.loss * 3 + second.loss * 2) / 5
    torch.testing.assert_close(packed.loss, expected_loss, rtol=1e-4, atol=1e-5)
    torch.testing.assert_close(labels, original_labels)
    parameters = (
        pixels,
        model.language_model.lm_head.weight,
        model.language_model.model.layers[0].self_attn.q_proj.weight,
    )
    actual_gradients = torch.autograd.grad(packed.loss, parameters)
    expected_gradients = torch.autograd.grad(expected_loss, parameters)
    for actual, expected in zip(actual_gradients, expected_gradients):
        assert torch.isfinite(actual).all()
        torch.testing.assert_close(actual, expected, rtol=2e-3, atol=2e-5)


def test_second_document_does_not_depend_on_first_document(model):
    """Changing preceding tokens and image patches cannot affect the next document."""
    tokens = torch.tensor([[3, 63, 4, 5, 6, 7, 63, 8, 9]])
    pixels = torch.randn(32, 3, 2, 2, requires_grad=True)
    kwargs = dict(
        attention_mask=torch.ones_like(tokens),
        grid_thws=torch.tensor([[1, 4, 4], [1, 4, 4]]),
        cu_seqlens=torch.tensor([0, 5, 9], dtype=torch.int32),
        use_cache=False,
    )
    original = model(input_ids=tokens, pixel_values=pixels, **kwargs).logits[:, 8:]
    changed_tokens = tokens.clone()
    changed_tokens[:, 0] = 17
    changed_pixels = pixels.detach().clone()
    changed_pixels[:16] += 2
    changed = model(input_ids=changed_tokens, pixel_values=changed_pixels, **kwargs).logits[:, 8:]
    torch.testing.assert_close(original, changed, rtol=1e-5, atol=1e-6)
    gradients = torch.autograd.grad(original.square().sum(), pixels)[0]
    torch.testing.assert_close(gradients[:16], torch.zeros_like(gradients[:16]), rtol=0, atol=0)
    assert gradients[16:].abs().sum() > 0


@pytest.mark.parametrize("boundaries", [[1, 4, 8], [0, 4, 7], [0, 4, 4, 8]])
def test_invalid_document_boundaries_are_rejected(model, boundaries):
    """Reject malformed boundaries at the VLM entry point."""
    with pytest.raises(ValueError, match="strictly increase"):
        model(
            input_ids=torch.ones(1, 8, dtype=torch.long),
            cu_seqlens=torch.tensor(boundaries, dtype=torch.int32),
            use_cache=False,
        )


def test_packing_rejects_cache_and_multiple_rows(model):
    """The initial packing contract is single-row training without a cache."""
    for shape, cache in [((1, 8), True), ((2, 8), False)]:
        with pytest.raises(ValueError, match="micro_batch_size=1"):
            model(
                input_ids=torch.ones(shape, dtype=torch.long),
                cu_seqlens=torch.tensor([0, 4, 8], dtype=torch.int32),
                use_cache=cache,
            )


@pytest.mark.parametrize("chunk_loss", [False, True])
def test_custom_ignore_index_matches_default(model, chunk_loss):
    """Boundary masking, valid-token counting and cross entropy share the configured value."""
    model.enable_chunk_loss = chunk_loss
    tokens = torch.tensor([[3, 63, 4, 5, 6, 7, 63, 8, 9]])
    kwargs = dict(
        input_ids=tokens,
        attention_mask=torch.ones_like(tokens),
        pixel_values=torch.randn(32, 3, 2, 2),
        grid_thws=torch.tensor([[1, 4, 4], [1, 4, 4]]),
        cu_seqlens=torch.tensor([0, 5, 9], dtype=torch.int32),
        use_cache=False,
    )
    baseline = model(labels=tokens.clone(), **kwargs).loss
    model.config.ignore_index = -1
    assert torch.isfinite(baseline).item()
    custom = model(labels=tokens.clone(), **kwargs).loss
    torch.testing.assert_close(custom, baseline, rtol=1e-5, atol=1e-6)
