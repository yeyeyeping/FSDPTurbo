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

"""Packed V4 agrees with independent documents, including compressor boundaries."""

import pytest
import torch

from fsdp_turbo.models.deepseek.deepseek_v4.modeling import DeepseekV4Config, DeepseekV4ForCausalLM
from fsdp_turbo.ops import registry
from fsdp_turbo.ops.registry import set_ops_backend_config


@pytest.fixture(autouse=True)
def isolate_backends(monkeypatch):
    monkeypatch.setattr(registry, '_OPS_BACKEND_CONFIG', {})
    monkeypatch.setattr(registry, '_CALLABLE_CACHE', {})


def config():
    return DeepseekV4Config(
        vocab_size=32,
        hidden_size=16,
        moe_intermediate_size=8,
        num_hidden_layers=3,
        layer_types=['sliding_attention', 'compressed_sparse_attention', 'heavily_compressed_attention'],
        num_attention_heads=2,
        head_dim=8,
        q_lora_rank=8,
        o_lora_rank=4,
        o_groups=1,
        index_n_heads=2,
        index_head_dim=8,
        index_topk=2,
        sliding_window=4,
        partial_rotary_factor=0.5,
        hc_mult=2,
        n_routed_experts=2,
        num_experts_per_tok=1,
        n_shared_experts=1,
        num_hash_layers=0,
        num_nextn_predict_layers=0,
        use_fused_lightning_indexer=False,
        indexer_loss_coeff=0.0,
        use_cache=False,
    )


@pytest.mark.parametrize('lengths', [(7, 9), (129, 131), (268, 292), (1, 7)])
@pytest.mark.parametrize('checkpointed', [False, True])
def test_packed_matches_independent_logits_loss_and_gradients(lengths, checkpointed):
    set_ops_backend_config(
        {name: 'eager' for name in ['sparse_flash_mla', 'rms_norm', 'mhc_pre_sinkhorn', 'mhc_post', 'clipped_swiglu']}
    )
    torch.manual_seed(42)
    cfg = config()
    cfg._attn_implementation = 'eager'
    model = DeepseekV4ForCausalLM(cfg).train()
    if checkpointed:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant': False})
    ids = torch.randint(0, cfg.vocab_size, (1, sum(lengths)))
    ends = torch.tensor(lengths).cumsum(0)
    packed = model(ids, labels=ids, sfa_layout='TND', actual_seq_len=ends)
    references = [model(part).logits for part in ids.split(lengths, dim=1)]
    torch.testing.assert_close(packed.logits, torch.cat(references, 1), atol=2e-6, rtol=2e-5)
    numerator = sum(
        torch.nn.functional.cross_entropy(logits[:, :-1].flatten(0, 1), part[:, 1:].flatten(), reduction='sum')
        for logits, part in zip(references, ids.split(lengths, 1))
    )
    loss = numerator / (sum(lengths) - len(lengths))
    torch.testing.assert_close(packed.loss, loss)
    packed.loss.backward()
    gradients = {name: param.grad.clone() for name, param in model.named_parameters() if param.grad is not None}
    model.zero_grad(set_to_none=True)
    loss.backward()
    for name, param in model.named_parameters():
        if name in gradients:
            torch.testing.assert_close(param.grad, gradients[name], atol=3e-6, rtol=3e-4)
    changed = ids.clone()
    changed[:, : lengths[0]] = (changed[:, : lengths[0]] + 1) % cfg.vocab_size
    result = model(changed, sfa_layout='TND', actual_seq_len=ends)
    torch.testing.assert_close(result.logits[:, lengths[0] :], packed.logits[:, lengths[0] :], atol=0, rtol=0)


@pytest.mark.parametrize('ends', [[], [0, 8], [4, 4, 8], [7], [9]])
def test_invalid_boundaries_are_rejected(ends):
    model = DeepseekV4ForCausalLM(config())
    with pytest.raises(ValueError, match='actual_seq_len'):
        model(
            torch.ones(1, 8, dtype=torch.long), sfa_layout='TND', actual_seq_len=torch.tensor(ends, dtype=torch.int32)
        )


@pytest.mark.parametrize('lengths', [(8, 16), (7, 9), (129, 94)])
@pytest.mark.parametrize('checkpointed', [False, True])
def test_indexer_loss_is_weighted_by_document_tokens(lengths, checkpointed):
    set_ops_backend_config(
        {name: 'eager' for name in ['sparse_flash_mla', 'rms_norm', 'mhc_pre_sinkhorn', 'mhc_post', 'clipped_swiglu']}
    )
    torch.manual_seed(7)
    cfg = config()
    cfg.indexer_loss_coeff = 1.0
    cfg._attn_implementation = 'eager'
    model = DeepseekV4ForCausalLM(cfg).train()
    if checkpointed:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant': False})
    ids = torch.randint(0, cfg.vocab_size, (1, sum(lengths)))
    packed = model(ids, labels=ids, sfa_layout='TND', actual_seq_len=torch.tensor(lengths).cumsum(0))
    references = [
        model(part, labels=part, indexer_loss_scale=length / sum(lengths))
        for part, length in zip(ids.split(lengths, 1), lengths)
    ]
    expected = sum(result.indexer_loss * length / sum(lengths) for result, length in zip(references, lengths))
    torch.testing.assert_close(packed.indexer_loss, expected, atol=1e-6, rtol=1e-5)
    packed.loss.backward()
    params = dict(model.named_parameters())
    gradients = {name: p.grad.clone() for name, p in params.items() if '.indexer.' in name and p.grad is not None}
    assert gradients
    model.zero_grad(set_to_none=True)
    for result in references:
        result.loss.backward()
    for name, expected in gradients.items():
        torch.testing.assert_close(params[name].grad, expected, atol=2e-6, rtol=3e-4)


@pytest.mark.parametrize('lengths', [(7, 9), (129, 94), (268, 292)])
def test_padded_bsnd_benchmark_baseline_matches_independent_documents(lengths):
    set_ops_backend_config(
        {name: 'eager' for name in ['sparse_flash_mla', 'rms_norm', 'mhc_pre_sinkhorn', 'mhc_post', 'clipped_swiglu']}
    )
    torch.manual_seed(42)
    cfg = config()
    cfg.index_topk = 512
    cfg._attn_implementation = 'eager'
    model = DeepseekV4ForCausalLM(cfg).eval()
    ids = torch.randint(0, cfg.vocab_size, (len(lengths), max(lengths)))
    mask = torch.arange(max(lengths)).unsqueeze(0) < torch.tensor(lengths).unsqueeze(1)
    labels = ids.masked_fill(~mask, -100)
    with torch.no_grad():
        padded = model(ids, labels=labels, attention_mask=mask.long())
        expected_loss = 0
        for index, length in enumerate(lengths):
            document = ids[index : index + 1, :length]
            independent = model(document, labels=document)
            torch.testing.assert_close(padded.logits[index, :length], independent.logits[0], atol=2e-6, rtol=2e-5)
            expected_loss += independent.loss * (length - 1) / (sum(lengths) - len(lengths))
        torch.testing.assert_close(padded.loss, expected_loss)
