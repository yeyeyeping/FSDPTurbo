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

"""PyPTO-Pro backend for packed Engram WKV."""

from functools import lru_cache

import torch

from fsdp_turbo.ops.registry import register_op
from .engram_gate_eager import add_engram_residual


@lru_cache(maxsize=1)
def _load_kernels():
    try:
        from ._pypto import engram_backward_wrapper, engram_forward_wrapper
    except ImportError as error:
        raise ModuleNotFoundError("PyPTO Engram requires pypto_pro.") from error
    return engram_forward_wrapper, engram_backward_wrapper


def _validate_inputs(hidden, memory, key_gamma, query_gamma, *weights):
    if (
        hidden.ndim != 4
        or hidden.numel() == 0
        or hidden.shape[-2] != 4
        or hidden.shape[-1] not in (1024, 1280, 1536, 2048, 2560, 5120)
        or memory.shape[-1] == 0
        or memory.shape[-1] % 128
        or (memory.shape[-1] > 1280 and memory.shape[-1] != 6144)
        or any(tensor.dtype != torch.bfloat16 for tensor in (hidden, memory, key_gamma, query_gamma, *weights))
    ):
        raise ValueError("PyPTO Engram requires supported BF16 WKV dimensions.")


def engram_forward_pypto(
    hidden_states: torch.Tensor,
    embeddings: torch.Tensor,
    key_proj_weights: torch.Tensor,
    value_proj_weights: torch.Tensor,
    key_gamma: torch.Tensor,
    query_gamma: torch.Tensor,
    clamp_value: float = 1e-6,
    eps: float = 1e-6,
) -> tuple[torch.Tensor, ...]:
    """Run the PyPTO forward kernel and return its backward statistics."""
    _validate_inputs(hidden_states, embeddings, key_gamma, query_gamma, key_proj_weights, value_proj_weights)
    forward, _ = _load_kernels()
    return forward(
        hidden_states.contiguous(),
        embeddings.contiguous(),
        key_proj_weights.contiguous(),
        value_proj_weights.contiguous(),
        key_gamma.contiguous(),
        query_gamma.contiguous(),
        clamp_value=clamp_value,
        eps=eps,
    )


def engram_backward_pypto(
    grad_output: torch.Tensor,
    hidden_states: torch.Tensor,
    embeddings: torch.Tensor,
    key_proj_weights: torch.Tensor,
    value_proj_weights: torch.Tensor,
    key_gamma: torch.Tensor,
    query_gamma: torch.Tensor,
    scores: torch.Tensor,
    gates: torch.Tensor,
    keys: torch.Tensor,
    value: torch.Tensor,
    clamp_value: float = 1e-6,
    eps: float = 1e-6,
    pretransposed_weights: bool = False,
) -> tuple[torch.Tensor, ...]:
    """Run the PyPTO backward kernel against the saved forward statistics."""
    _validate_inputs(hidden_states, embeddings, key_gamma, query_gamma, key_proj_weights, value_proj_weights)
    _, backward = _load_kernels()
    return backward(
        grad_output.contiguous(),
        hidden_states.contiguous(),
        embeddings.contiguous(),
        key_proj_weights.contiguous(),
        value_proj_weights.contiguous(),
        key_gamma.contiguous(),
        query_gamma.contiguous(),
        scores,
        gates,
        keys,
        value,
        clamp_value=clamp_value,
        eps=eps,
        pretransposed_weights=pretransposed_weights,
    )


class _PyPTOEngramWkv(torch.autograd.Function):
    """Packed-wkv Engram block assembled over paired PyPTO kernels.

    The fused kernels cover the projection/RMSNorm/gating math; the DS4.1
    packed ``wkv`` Linear (key/value split and gradient repack), the
    dead-token mask and the residual add are glue assembled here:

    * forward materializes the ``[M, De, H]`` key and ``[De, H]`` value
      projection weights for the forward kernel;
    * backward consumes the packed parameter's contiguous ``[M, H, De]`` /
      ``[H, De]`` slice views directly (``pretransposed_weights=True``),
      skipping the wrapper transposes;
    * masked rows pass through as residual-only: the gate path is zeroed at
      them while the upstream gradient still reaches ``hidden_states``.
    """

    @staticmethod
    def forward(
        ctx,
        hidden_states,
        memory,
        wkv_weight,
        key_gamma,
        query_gamma,
        eps,
        clamp_value,
        token_mask,
    ):
        head_count, dim = key_gamma.shape
        key_weight, value_weight = wkv_weight.split([head_count * dim, dim], dim=0)
        key_proj_weight = key_weight.reshape(head_count, dim, -1).transpose(1, 2).contiguous()
        value_proj_weight = value_weight.t().contiguous()

        forward, _ = _load_kernels()
        value_out, scores, keys, value, gates = forward(
            hidden_states.contiguous(),
            memory.contiguous(),
            key_proj_weight,
            value_proj_weight,
            key_gamma.contiguous(),
            query_gamma.contiguous(),
            clamp_value=clamp_value,
            eps=eps,
        )
        if token_mask is not None:
            value_out = value_out * token_mask[:, :, None, None]

        output = add_engram_residual(hidden_states, value_out)
        # Backward consumes the weights as zero-copy views of the packed
        # parameter, so the fwd-only materialized projections are not saved.
        ctx.save_for_backward(
            hidden_states,
            memory,
            wkv_weight,
            key_gamma.contiguous(),
            query_gamma.contiguous(),
            scores,
            gates,
            keys,
            value,
            token_mask if token_mask is not None else torch.empty(0, dtype=torch.bool),
        )
        ctx.has_token_mask = token_mask is not None
        ctx.eps = eps
        ctx.clamp_value = clamp_value
        ctx.wkv_dtype = wkv_weight.dtype
        return output

    @staticmethod
    def backward(ctx, grad_output):
        (
            hidden_states,
            memory,
            wkv_weight,
            key_gamma,
            query_gamma,
            scores,
            gates,
            keys,
            value,
            token_mask,
        ) = ctx.saved_tensors
        head_count, head_dim = key_gamma.shape
        embedding_dim = wkv_weight.shape[-1]
        key_weight, value_weight = wkv_weight.split([head_count * head_dim, head_dim], dim=0)
        # The backward kernel consumes [M,H,De] / [H,De]: both are contiguous
        # views of the packed wkv parameter, so no transpose copy is needed.
        key_weight_transposed = key_weight.view(head_count, head_dim, embedding_dim)
        if not ctx.has_token_mask:
            token_mask = None

        gate_grad_output = grad_output
        if token_mask is not None:
            gate_grad_output = grad_output * token_mask[:, :, None, None]

        _, backward = _load_kernels()
        (
            grad_hidden,
            grad_memory,
            grad_key_proj,
            grad_value_proj,
            grad_key_gamma,
            grad_query_gamma,
        ) = backward(
            gate_grad_output.contiguous(),
            hidden_states.contiguous(),
            memory.contiguous(),
            key_weight_transposed,
            value_weight,
            key_gamma.contiguous(),
            query_gamma.contiguous(),
            scores,
            gates,
            keys,
            value,
            clamp_value=ctx.clamp_value,
            eps=ctx.eps,
            pretransposed_weights=True,
        )

        # Residual pass-through: gradient flows to hidden_states at every row,
        # including masked rows whose gate path gradient was zeroed.
        grad_hidden = add_engram_residual(grad_hidden, grad_output)

        grad_wkv_weight = torch.empty(
            (head_count + 1, head_dim, embedding_dim),
            device=wkv_weight.device,
            dtype=ctx.wkv_dtype,
        )
        grad_wkv_weight[:head_count].copy_(grad_key_proj.transpose(1, 2))
        grad_wkv_weight[head_count].copy_(grad_value_proj.t())
        grad_wkv_weight = grad_wkv_weight.view(-1, embedding_dim)

        return (
            grad_hidden,
            grad_memory.to(memory.dtype),
            grad_wkv_weight,
            grad_key_gamma.to(key_gamma.dtype),
            grad_query_gamma.to(query_gamma.dtype),
            None,
            None,
            None,
        )


@register_op("engram_gate", "pypto", devices=("npu",))
def engram_gate_pypto(
    hidden: torch.Tensor,
    memory: torch.Tensor,
    wkv_weight: torch.Tensor,
    key_gamma: torch.Tensor,
    query_gamma: torch.Tensor,
    clamp_value: float = 1e-6,
    eps: float = 1e-6,
    token_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """Run paired PyPTO kernels over the packed WKV parameter."""
    _validate_inputs(hidden, memory, key_gamma, query_gamma, wkv_weight)
    _load_kernels()
    return _PyPTOEngramWkv.apply(hidden, memory, wkv_weight, key_gamma, query_gamma, eps, clamp_value, token_mask)
