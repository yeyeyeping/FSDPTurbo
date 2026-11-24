"""Portable FP32 fallback for HF32 projection."""

import torch
import torch.nn.functional as F

from fsdp_turbo.ops.registry import register_op


@register_op("hf32_linear", "eager")
def hf32_linear(x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    """Project in FP32 with autocast disabled and preserve operand gradients."""
    with torch.autocast(device_type=x.device.type, enabled=False):
        return F.linear(x.float(), weight.float())
