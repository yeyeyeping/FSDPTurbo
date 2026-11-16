# Copyright (c) 2026, Huawei Technologies Co., Ltd. All rights reserved.
"""DeepSeek CP forward uses the chunked head and normalizes over global targets."""

from types import SimpleNamespace
from unittest import mock

import torch
import torch.nn.functional as F

from fsdp_turbo.distributed.context_parallel.loss import cp_chunk_lm_loss
from fsdp_turbo.models.deepseek.deepseek_v41.adapter import DeepseekV41ForCausalLMAdapter


class _Backbone(torch.nn.Module):
    def __init__(self, hidden_states):
        super().__init__()
        self.head = torch.nn.Linear(hidden_states.size(-1), 7, bias=False)
        self.head.compute_dtype = torch.float32
        self.engram_hash = None
        self.hidden_states = hidden_states

    def forward_backbone(self, *_args, **_kwargs):
        return self.hidden_states, None, None


def test_deepseek_cp_forward_uses_chunked_head_and_global_token_count():
    torch.manual_seed(29)
    full_hidden = torch.randn(1, 6, 4)
    labels = torch.tensor([[0, 1, 2, 3, 4]], dtype=torch.long)

    model = DeepseekV41ForCausalLMAdapter(
        _Backbone(full_hidden[:, :3]), SimpleNamespace(vision_enabled=False), chunk_loss=True, chunk_loss_size=2
    )
    cp_group = object()
    model._kv_cp_group = cp_group
    weight = model.model.head.weight
    remote_loss_sum = F.cross_entropy(
        F.linear(full_hidden[:, 3:], weight).float().reshape(-1, 7),
        torch.tensor([4, -100, -100]),
        reduction="sum",
    ).detach()
    expected = (
        F.cross_entropy(
            F.linear(full_hidden, weight).float().reshape(-1, 7),
            torch.tensor([1, 2, 3, 4, -100, -100]),
            reduction="sum",
        )
        / 4
    )
    reductions = iter((remote_loss_sum, torch.tensor(1)))

    def fake_all_reduce(tensor, **_kwargs):
        tensor.add_(next(reductions).to(tensor.device))

    with (
        mock.patch("torch.distributed.is_initialized", return_value=True),
        mock.patch("torch.distributed.get_world_size", return_value=2),
        mock.patch("torch.distributed.get_rank", return_value=0),
        mock.patch("torch.distributed.all_reduce", side_effect=fake_all_reduce),
        mock.patch("fsdp_turbo.distributed.context_parallel.loss.cp_chunk_lm_loss", wraps=cp_chunk_lm_loss) as cp_loss,
        mock.patch(
            "fsdp_turbo.models.deepseek.deepseek_v41.context_parallel.prepare_cp_inputs",
            return_value=(None, slice(None), torch.ones_like(labels, dtype=torch.bool), None),
        ),
    ):
        output = model(input_ids=labels, labels=labels)

    assert output.logits is None
    cp_loss.assert_called_once()
    torch.testing.assert_close(output.loss, expected)
