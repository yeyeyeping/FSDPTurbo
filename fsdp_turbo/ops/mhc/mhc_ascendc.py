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
"""Training adapters for the CANN MHC pre/post operators."""

from __future__ import annotations

import cann_ops_transformer
import torch
from torch.utils.checkpoint import checkpoint

from fsdp_turbo.ops.registry import register_op


class _MhcPreSinkhornFunction(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, phi, alpha, bias, hc_mult, num_iters, hc_eps, norm_eps):
        h_in, h_post, h_res, h_pre, hc_before_norm, inv_rms, sum_out, norm_out = cann_ops_transformer.mhc_pre_sinkhorn(
            x, phi, alpha, bias, hc_mult, num_iters, hc_eps, norm_eps, True
        )
        ctx.save_for_backward(x, phi, alpha, bias, h_pre, hc_before_norm, inv_rms, sum_out, norm_out)
        ctx.hc_eps = hc_eps
        ctx.set_materialize_grads(False)
        return h_in, h_post, h_res

    @staticmethod
    def backward(ctx, grad_h_in, grad_h_post, grad_h_res):
        x, phi, alpha, bias, h_pre, hc_before_norm, inv_rms, sum_out, norm_out = ctx.saved_tensors
        if grad_h_in is None:
            grad_h_in = torch.zeros_like(x.select(-2, 0))
        if grad_h_post is None:
            grad_h_post = torch.zeros_like(h_pre)
        if grad_h_res is None:
            grad_h_res = h_pre.new_zeros((*h_pre.shape[:-1], h_pre.shape[-1] ** 2))
        # Current-pre collapse and its projection gradient are owned by CANN.
        gradients = cann_ops_transformer.mhc_pre_sinkhorn_backward(
            grad_h_in.contiguous(),
            grad_h_post.contiguous(),
            grad_h_res.unflatten(-1, (h_pre.shape[-1], h_pre.shape[-1])).contiguous(),
            x,
            phi,
            alpha,
            bias,
            h_pre,
            hc_before_norm,
            inv_rms,
            sum_out,
            norm_out,
            ctx.hc_eps,
        )
        return (*gradients, None, None, None, None)


class _MhcPreSinkhornPremixFunction(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        x,
        phi,
        alpha,
        bias,
        premix,
        hc_mult,
        num_iters,
        hc_eps,
        norm_eps,
    ):
        outputs = cann_ops_transformer.mhc_pre_sinkhorn(
            x,
            phi,
            alpha,
            bias,
            hc_mult,
            num_iters,
            hc_eps,
            norm_eps,
            True,
            premix,
        )
        (
            h_in,
            h_post,
            h_res,
            h_pre,
            hc_before_norm,
            inv_rms,
            sum_out,
            norm_out,
        ) = outputs
        ctx.save_for_backward(
            x,
            phi,
            alpha,
            bias,
            premix,
            h_pre,
            hc_before_norm,
            inv_rms,
            sum_out,
            norm_out,
        )
        ctx.hc_eps = hc_eps
        ctx.set_materialize_grads(False)
        return h_in, h_post, h_res, h_pre

    @staticmethod
    def backward(ctx, grad_h_in, grad_h_post, grad_h_res, grad_h_pre):
        import torch_npu

        (
            x,
            phi,
            alpha,
            bias,
            premix,
            h_pre,
            hc_before_norm,
            inv_rms,
            sum_out,
            norm_out,
        ) = ctx.saved_tensors
        if grad_h_in is None:
            grad_h_in = torch.zeros_like(x.select(-2, 0))
        if grad_h_post is None:
            grad_h_post = torch.zeros_like(h_pre)
        if grad_h_res is None:
            grad_h_res = torch.zeros(
                *h_pre.shape[:-1],
                h_pre.shape[-1] ** 2,
                dtype=h_pre.dtype,
                device=h_pre.device,
            )

        if grad_h_pre is None:
            grad_h_pre = torch.zeros_like(h_pre)

        # V2 separates the incoming h_pre gradient from the premix gradient
        # produced by the collapse operation.
        grad_x, grad_phi, grad_alpha, grad_bias, grad_premix = cann_ops_transformer.mhc_pre_sinkhorn_backward_v2(
            grad_h_in.contiguous(),
            grad_h_post.contiguous(),
            grad_h_res.unflatten(-1, (h_pre.shape[-1], h_pre.shape[-1])).contiguous(),
            x,
            phi,
            alpha,
            bias,
            h_pre,
            hc_before_norm,
            inv_rms,
            sum_out,
            norm_out,
            pre_mix=premix,
            grad_pre=grad_h_pre.contiguous(),
            hc_eps=ctx.hc_eps,
            enable_hf32=bool(torch_npu.npu.aclnn.allow_hf32),
        )
        return (
            grad_x,
            grad_phi,
            grad_alpha,
            grad_bias,
            grad_premix,
            None,
            None,
            None,
            None,
        )


class _MhcPostFunction(torch.autograd.Function):
    @staticmethod
    def forward(ctx, residual, h_res, h_out, h_post):
        output = cann_ops_transformer.mhc_post(residual, h_res, h_out, h_post)
        ctx.save_for_backward(residual, h_res, h_out, h_post)
        return output

    @staticmethod
    def backward(ctx, grad_output):
        residual, h_res, h_out, h_post = ctx.saved_tensors
        return cann_ops_transformer.mhc_post_backward(grad_output.contiguous(), residual, h_res, h_out, h_post)


def _validate_pre_inputs(
    x: torch.Tensor,
    phi: torch.Tensor,
    alpha: torch.Tensor,
    bias: torch.Tensor,
    premix: torch.Tensor | None,
    hc_mult: int,
    num_iters: int,
) -> None:
    if x.device.type != "npu":
        raise ValueError("Fused MHC operators require NPU tensors")
    if x.ndim != 4 or x.shape[-2] != hc_mult:
        raise ValueError(f"MHC input must have shape [B,S,{hc_mult},D], got {tuple(x.shape)}")
    expected_mix = hc_mult * hc_mult + 2 * hc_mult
    if phi.shape != (expected_mix, hc_mult * x.shape[-1]):
        raise ValueError(f"MHC phi must have shape {(expected_mix, hc_mult * x.shape[-1])}, got {tuple(phi.shape)}")
    if alpha.shape != (3,) or bias.shape != (expected_mix,):
        raise ValueError("MHC alpha/bias shapes do not match hc_mult")
    if premix is not None and premix.shape != x.shape[:-1]:
        raise ValueError(f"MHC premix must have shape {tuple(x.shape[:-1])}, got {tuple(premix.shape)}")
    if hc_mult != 4 or num_iters != 20:
        raise ValueError("Fused MHC operators currently require hc_mult=4 and num_iters=20")


@register_op("mhc_pre_sinkhorn", "ascendc", devices=("npu",))
def mhc_pre_sinkhorn(
    x: torch.Tensor,
    phi: torch.Tensor,
    alpha: torch.Tensor,
    bias: torch.Tensor,
    *,
    hc_mult: int = 4,
    num_iters: int = 20,
    hc_eps: float = 1e-6,
    norm_eps: float = 1e-6,
    sequence_tile_size: int = 2048,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Fuse current-pre collapse and its backward without a premix input.

    Long sequences use recomputed token tiles to bound FP32 activation memory.
    """
    _validate_pre_inputs(x, phi, alpha, bias, None, hc_mult, num_iters)
    phi, alpha, bias = (tensor.float().contiguous() for tensor in (phi, alpha, bias))

    def forward_tile(tile_x, tile_phi, tile_alpha, tile_bias):
        h_in, h_post, h_res = _MhcPreSinkhornFunction.apply(
            tile_x.contiguous(), tile_phi, tile_alpha, tile_bias, hc_mult, num_iters, hc_eps, norm_eps
        )
        return h_in, h_post, h_res.unflatten(-1, (hc_mult, hc_mult))

    if sequence_tile_size and x.shape[1] > sequence_tile_size:
        output_chunks = ([], [], [])
        for start in range(0, x.shape[1], sequence_tile_size):
            tile_inputs = (x[:, start : start + sequence_tile_size], phi, alpha, bias)
            if torch.is_grad_enabled():
                outputs = checkpoint(forward_tile, *tile_inputs, use_reentrant=False, preserve_rng_state=False)
            else:
                outputs = forward_tile(*tile_inputs)
            for chunks, output in zip(output_chunks, outputs, strict=True):
                chunks.append(output)
        return tuple(torch.cat(chunks, dim=1) for chunks in output_chunks)
    return forward_tile(x, phi, alpha, bias)


@register_op("mhc_pre_sinkhorn_premix", "ascendc", devices=("npu",))
def mhc_pre_sinkhorn_premix(
    x: torch.Tensor,
    phi: torch.Tensor,
    alpha: torch.Tensor,
    bias: torch.Tensor,
    premix: torch.Tensor,
    *,
    hc_mult: int = 4,
    num_iters: int = 20,
    hc_eps: float = 1e-6,
    norm_eps: float = 1e-6,
    sequence_tile_size: int = 2048,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Fuse MHC projection, Sinkhorn and collapse using the previous premix.

    Long sequences use recomputed token tiles to bound FP32 activation memory.
    """
    _validate_pre_inputs(x, phi, alpha, bias, premix, hc_mult, num_iters)
    if sequence_tile_size and x.shape[1] > sequence_tile_size:
        phi = phi.float().contiguous()
        alpha = alpha.float().contiguous()
        bias = bias.float().contiguous()
        premix = premix.float().contiguous()

        def forward_tile(tile_x, tile_premix, tile_phi, tile_alpha, tile_bias):
            h_in, h_post, h_res, h_pre = _MhcPreSinkhornPremixFunction.apply(
                tile_x.contiguous(),
                tile_phi,
                tile_alpha,
                tile_bias,
                tile_premix.contiguous(),
                hc_mult,
                num_iters,
                hc_eps,
                norm_eps,
            )
            return h_in, h_post, h_res.unflatten(-1, (hc_mult, hc_mult)), h_pre

        output_chunks = ([], [], [], [])
        for start in range(0, x.shape[1], sequence_tile_size):
            end = start + sequence_tile_size
            tile_inputs = (x[:, start:end], premix[:, start:end], phi, alpha, bias)
            if torch.is_grad_enabled():
                tile_outputs = checkpoint(forward_tile, *tile_inputs, use_reentrant=False, preserve_rng_state=False)
            else:
                tile_outputs = forward_tile(*tile_inputs)
            for chunks, output in zip(output_chunks, tile_outputs, strict=True):
                chunks.append(output)
        # The operator already backpropagates h_pre. Checkpointing its tile
        # avoids the full-sequence eager h_pre projection and saved FP32 stream.
        return tuple(torch.cat(chunks, dim=1) for chunks in output_chunks)

    contiguous_inputs = (
        x.contiguous(),
        phi.float().contiguous(),
        alpha.float().contiguous(),
        bias.float().contiguous(),
        premix.float().contiguous(),
    )

    h_in, h_post, h_res, h_pre = _MhcPreSinkhornPremixFunction.apply(
        *contiguous_inputs,
        hc_mult,
        num_iters,
        hc_eps,
        norm_eps,
    )

    return h_in, h_post, h_res.unflatten(-1, (hc_mult, hc_mult)), h_pre


@register_op("mhc_post", "ascendc", devices=("npu",))
def mhc_post(
    h_out: torch.Tensor,
    residual: torch.Tensor,
    h_post: torch.Tensor,
    h_res: torch.Tensor,
) -> torch.Tensor:
    """Fuse residual-stream mixing and broadcast of a sublayer output."""
    if residual.device.type != "npu":
        raise ValueError("Fused MHC operators require NPU tensors")
    if residual.ndim != 4 or h_out.shape != residual.shape[:2] + residual.shape[3:]:
        raise ValueError("MHC post inputs have incompatible shapes")
    if h_post.shape != residual.shape[:-1]:
        raise ValueError("MHC h_post shape does not match the residual stream")
    if h_res.shape != residual.shape[:-2] + residual.shape[-2:-1] * 2:
        raise ValueError("MHC h_res shape does not match the residual stream")
    return _MhcPostFunction.apply(
        residual.contiguous(),
        h_res.float().contiguous(),
        h_out.contiguous(),
        h_post.float().contiguous(),
    )


__all__ = ["mhc_post", "mhc_pre_sinkhorn", "mhc_pre_sinkhorn_premix"]
