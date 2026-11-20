# Copyright (c) 2026, Huawei Technologies Co., Ltd. All rights reserved.
"""Ascend C sparse Lightning Indexer KL gradient kernel."""

from importlib import import_module

import torch

from fsdp_turbo.ops.registry import register_op


@register_op("sparse_lightning_indexer_kl_loss_grad", "ascendc", devices=("npu",))
def sparse_lightning_indexer_kl_loss_grad_ascendc(
    query: torch.Tensor,
    key: torch.Tensor,
    weights: torch.Tensor,
    indices: torch.Tensor,
    teacher: torch.Tensor,
    *,
    compress_ratio: int = 4,
    residual: int = 0,
    layout: str = "BSND",
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return raw SLIKLLOSSG derivatives without model loss scaling."""
    try:
        backend = import_module("fsdp_turbo.ops.npu.sparse_attention")
        ops = backend._get_cann_ops()
    except ImportError as error:
        raise ModuleNotFoundError("CANN sparse attention is unavailable") from error
    except RuntimeError as error:
        if isinstance(error.__cause__, ImportError):
            raise ModuleNotFoundError("CANN sparse attention is unavailable") from error
        raise
    batch, length, heads, dim = query.shape
    residual_k = backend._residual_tensor(residual, batch, query.device, True)
    topk = indices.shape[-1]
    indices = backend._prepare_compressed_indices(indices, query)
    teacher = torch.nn.functional.pad(teacher, (0, indices.shape[-1] - topk)).unsqueeze(2)
    metadata = ops.sparse_lightning_indexer_kl_loss_grad_metadata(
        heads,
        1,
        dim,
        cu_seqlens_q=None,
        cu_seqlens_k=None,
        cmp_residual_k=residual_k,
        batch_size=batch,
        max_seqlen_q=length,
        max_seqlen_k=key.shape[1],
        topk=indices.shape[-1],
        layout_q=layout,
        layout_k=layout,
        mask_mode=backend._cmp_mask_mode(True),
        cmp_ratio=compress_ratio,
    )
    dq, dk, dw, probabilities = ops.sparse_lightning_indexer_kl_loss_grad(
        query,
        key.unsqueeze(2),
        weights,
        indices,
        teacher,
        cu_seqlens_q=None,
        cu_seqlens_k=None,
        cmp_residual_k=residual_k,
        metadata=metadata,
        layout_q=layout,
        layout_k=layout,
        mask_mode=backend._cmp_mask_mode(True),
        cmp_ratio=compress_ratio,
    )
    probabilities = probabilities.squeeze(2) if probabilities.ndim == 4 else probabilities
    return dq, dk.squeeze(2), dw, probabilities[..., :topk]
