"""CP shared-expert chunking must match the full MoE output and gradients."""

import pytest
import torch
from torch import nn

from fsdp_turbo.models.deepseek.deepseek_v41.layers import MoE, SharedExpertOverlapMoE
from fsdp_turbo.models.deepseek.deepseek_v41.model_args import ModelArgs


class _Gate(nn.Module):
    def forward(self, hidden_states, image_mask=None):
        weights = hidden_states[:, :1].sigmoid()
        indices = torch.zeros_like(weights, dtype=torch.long)
        return weights, indices


class _RoutedExperts(nn.Module):
    def __init__(self):
        super().__init__()
        self.proj = nn.Linear(4, 4, bias=False)

    def forward(self, hidden_states, indices, weights, *, dispatch_overlap=None):
        if dispatch_overlap is not None:
            dispatch_overlap()
        return self.proj(hidden_states).float() * weights.float()


@pytest.mark.parametrize("moe_cls", [MoE, SharedExpertOverlapMoE])
def test_chunked_shared_expert_matches_full_moe_forward_and_backward(moe_cls):
    torch.manual_seed(11)
    moe = moe_cls(layer_id=0, args=ModelArgs(dim=4, moe_inter_dim=7, swiglu_limit=2.0))
    moe.gate = _Gate()
    moe.experts = _RoutedExperts()
    moe.shared_experts.float()
    for parameter in moe.parameters():
        nn.init.uniform_(parameter, -0.3, 0.3)

    inputs = torch.randn(2, 5, 4)
    upstream = torch.randn_like(inputs)
    full_inputs = inputs.detach().requires_grad_()
    full_output = moe(full_inputs)
    full_gradients = torch.autograd.grad(full_output, (full_inputs, *moe.parameters()), upstream)

    chunk_inputs = inputs.detach().requires_grad_()
    observed_chunk_sizes = []
    hook = moe.shared_experts.register_forward_pre_hook(
        lambda module, args: observed_chunk_sizes.append(args[0].shape[0])
    )
    chunk_output = moe(chunk_inputs, shared_expert_chunk_size=3)
    hook.remove()
    chunk_gradients = torch.autograd.grad(chunk_output, (chunk_inputs, *moe.parameters()), upstream)

    assert observed_chunk_sizes == [3, 3, 3, 1]
    torch.testing.assert_close(chunk_output, full_output)
    for actual, expected in zip(chunk_gradients, full_gradients, strict=True):
        torch.testing.assert_close(actual, expected)
