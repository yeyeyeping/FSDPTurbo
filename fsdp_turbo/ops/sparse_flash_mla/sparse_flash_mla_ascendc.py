# Copyright (c) 2026, Huawei Technologies Co., Ltd. All rights reserved.
"""Ascend C sparse Flash MLA forward and backward kernels."""

from importlib import import_module

import torch

from fsdp_turbo.ops.registry import register_op


def _backend():
    try:
        backend = import_module("fsdp_turbo.ops.npu.sparse_attention")
        backend._get_cann_ops()
        return backend
    except ImportError as error:
        raise ModuleNotFoundError("CANN sparse attention is unavailable") from error
    except RuntimeError as error:
        if isinstance(error.__cause__, ImportError):
            raise ModuleNotFoundError("CANN sparse attention is unavailable") from error
        raise


def _arguments(query, key_value, compressed_key_value, indices, compress_ratio, window_size):
    backend = _backend()
    indices = backend._prepare_compressed_indices(indices, query)
    batch, length, heads, dim = query.shape
    residual = key_value.shape[1] % compress_ratio
    metadata = dict(
        batch_size=batch,
        num_query_heads=heads,
        num_kv_heads=1,
        head_dim=dim,
        topk=indices.shape[-1],
        has_compressed_kv=True,
        compress_ratio=compress_ratio,
        query_length=length,
        original_kv_length=key_value.shape[1],
        compressed_kv_length=compressed_key_value.shape[1],
        residual=residual,
        window_size=window_size,
        device_type=query.device.type,
        device_index=query.device.index,
        layout="BSND",
        cu_seqlens=None,
        cu_seqlens_cmp=None,
        cu_seqlens_kv=None,
    )
    attrs = dict(
        cmp_residual_kv=backend._residual_tensor(residual, batch, query.device, True),
        softmax_scale=None,
        cmp_ratio=compress_ratio,
        ori_mask_mode=4,
        cmp_mask_mode=3,
        ori_win_left=window_size - 1,
        ori_win_right=0,
        layout_q="BSND",
        layout_kv="BSND",
    )
    return backend, metadata, attrs, indices


@register_op("sparse_flash_mla", "ascendc", devices=("npu",))
def sparse_flash_mla_ascendc(
    query: torch.Tensor,
    key_value: torch.Tensor,
    attention_sink: torch.Tensor,
    topk_indices: torch.Tensor,
    softmax_scale: float,
    *,
    compressed_key_value: torch.Tensor,
    compressed_topk_indices: torch.Tensor,
    compress_ratio: int = 4,
    window_size: int = 128,
    layout: str = "BSND",
    operation: str = "forward",
    grad_output: torch.Tensor | None = None,
    output: torch.Tensor | None = None,
    softmax_lse: torch.Tensor | None = None,
) -> tuple[torch.Tensor, ...]:
    """Dispatch SMLA or SMLAG through one configured implementation backend."""
    if operation == "backward":
        return sparse_flash_mla_backward_ascendc(
            query,
            key_value,
            attention_sink,
            topk_indices,
            softmax_scale,
            compressed_key_value=compressed_key_value,
            compressed_topk_indices=compressed_topk_indices,
            grad_output=grad_output,
            output=output,
            softmax_lse=softmax_lse,
            compress_ratio=compress_ratio,
            window_size=window_size,
            layout=layout,
        )
    del topk_indices, layout
    backend, metadata, attrs, indices = _arguments(
        query,
        key_value,
        compressed_key_value,
        compressed_topk_indices,
        compress_ratio,
        window_size,
    )
    backend._validate_sparse_flash_mla_inputs(
        query,
        key_value,
        compressed_key_value,
        compressed_topk_indices,
        attention_sink,
        compress_ratio,
        window_size,
    )
    attrs["softmax_scale"] = softmax_scale
    return backend._get_cann_ops().sparse_flash_mla(
        query,
        ori_kv=key_value.unsqueeze(2),
        cmp_kv=compressed_key_value.unsqueeze(2),
        cmp_sparse_indices=indices,
        sinks=attention_sink.float(),
        metadata=backend._forward_metadata(**metadata),
        return_softmax_lse=True,
        **attrs,
    )


def sparse_flash_mla_backward_ascendc(
    query: torch.Tensor,
    key_value: torch.Tensor,
    attention_sink: torch.Tensor,
    topk_indices: torch.Tensor,
    softmax_scale: float,
    *,
    compressed_key_value: torch.Tensor,
    compressed_topk_indices: torch.Tensor,
    grad_output: torch.Tensor,
    output: torch.Tensor,
    softmax_lse: torch.Tensor,
    compress_ratio: int = 4,
    window_size: int = 128,
    layout: str = "BSND",
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Run SMLAG and expose its raw compressed-attention teacher."""
    del topk_indices, layout
    backend, metadata, attrs, indices = _arguments(
        query,
        key_value,
        compressed_key_value,
        compressed_topk_indices,
        compress_ratio,
        window_size,
    )
    attrs["softmax_scale"] = softmax_scale
    gradients = backend._get_cann_ops().sparse_flash_mla_grad(
        query,
        grad_output.contiguous(),
        output,
        softmax_lse,
        ori_kv=key_value.unsqueeze(2),
        cmp_kv=compressed_key_value.unsqueeze(2),
        cmp_sparse_indices=indices,
        sinks=attention_sink.float(),
        metadata=backend._backward_metadata(**metadata),
        **attrs,
    )
    teacher = gradients[5].squeeze(2) if gradients[5].ndim == 4 else gradients[5]
    teacher = teacher[..., : compressed_topk_indices.shape[-1]]
    return gradients[0], gradients[1].squeeze(2), gradients[2].squeeze(2), gradients[3], teacher
