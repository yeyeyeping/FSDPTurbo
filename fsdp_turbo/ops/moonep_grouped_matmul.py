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
"""Device-dispatched grouped GEMMs over MoonEP's cumulative group offsets.

Differs from :func:`fsdp_turbo.ops.moe.grouped_matmul` in two ways: group
boundaries are cumulative ends rather than sizes, and the three GEMMs of a
grouped linear layer are exposed separately, because the MoonEP expert forward
composes them into one autograd node that routes the weight gradient into its
own FP32 reduction buffers.
"""

from __future__ import annotations

import torch

from fsdp_turbo.ops.registry import dispatch_op


def _device_type(tensor: torch.Tensor) -> str:
    """Resolve the registry key from the operand, not the global accelerator.

    ``dispatch_op`` defaults to the latter, which CPU-only tests do not have.
    """
    return tensor.device.type


def _validate(
    inputs: torch.Tensor,
    group_ends: torch.Tensor,
    num_groups: int,
    weights: torch.Tensor | None = None,
) -> None:
    if inputs.ndim != 2:
        raise RuntimeError(f"MoonEP grouped GEMM expects a 2-D activation, got {tuple(inputs.shape)}.")
    if group_ends.ndim != 1 or group_ends.numel() != num_groups:
        raise RuntimeError(
            f"MoonEP grouped GEMM needs one cumulative end offset per group; "
            f"got {tuple(group_ends.shape)} for {num_groups} groups."
        )
    if not inputs.is_contiguous():
        raise RuntimeError("MoonEP grouped GEMM requires contiguous activations.")
    if weights is not None and not weights.is_contiguous():
        # The device kernels consume a transposed view of the weights, which is
        # only a valid operand layout when the base tensor is contiguous.
        raise RuntimeError("MoonEP grouped GEMM requires contiguous expert weights.")


def moonep_grouped_matmul(
    inputs: torch.Tensor,
    group_ends: torch.Tensor,
    weights: torch.Tensor,
    weights_transposed: bool = False,
) -> torch.Tensor:
    """``out[m] = inputs[m] @ W[group(m)].T`` for a semantic ``W`` of ``[out, in]``.

    ``inputs`` is ``[M, in]`` and ``group_ends[-1]`` must equal ``M`` so the whole
    static buffer is covered. Both producers of ``group_ends`` extend their last
    offset to ``num_rows``, so this is a caller-guaranteed precondition; it is
    not re-checked here because reading a device offset back to the host would
    reintroduce the per-layer stall the static shapes exist to remove.
    ``weights_transposed`` says the stored last two
    dimensions are ``[in, out]`` rather than ``[out, in]``, which is how
    ``PatchKimiMoeExperts`` holds them; the arithmetic is the same either way.

    The flag is passed rather than inferred from the shapes, because ``out == in``
    happens (a square expert matrix) and then the two layouts are
    indistinguishable.
    """
    _validate(inputs, group_ends, weights.shape[0], weights)
    return dispatch_op(
        "moonep_grouped_matmul",
        inputs,
        group_ends,
        weights,
        weights_transposed,
        device_type=_device_type(inputs),
    )


def moonep_grouped_matmul_dgrad(
    grad_output: torch.Tensor,
    group_ends: torch.Tensor,
    weights: torch.Tensor,
    weights_transposed: bool = False,
) -> torch.Tensor:
    """``grad_inputs[m] = grad_output[m] @ W[group(m)]`` for a semantic ``[out, in]``."""
    _validate(grad_output, group_ends, weights.shape[0], weights)
    return dispatch_op(
        "moonep_grouped_matmul_dgrad",
        grad_output,
        group_ends,
        weights,
        weights_transposed,
        device_type=_device_type(grad_output),
    )


def moonep_grouped_matmul_wgrad(
    grad_output: torch.Tensor,
    inputs: torch.Tensor,
    group_ends: torch.Tensor,
    group_ends_host: list[int] | None = None,
    weights_transposed: bool = False,
) -> torch.Tensor:
    """``grad_W[g] = grad_output[rows(g)].T @ inputs[rows(g)]``.

    Emitted in the weights' own layout -- ``[G, out, in]``, or ``[G, in, out]``
    under ``weights_transposed`` -- so the caller can slice it straight into
    MoonEP's gradient buffers, which mirror that layout. ``group_ends_host`` lets
    a backend that iterates over groups skip the device-to-host read.
    """
    _validate(inputs, group_ends, group_ends.numel())
    if grad_output.shape[0] != inputs.shape[0]:
        raise RuntimeError(f"wgrad operands disagree on the token count: {grad_output.shape[0]} vs {inputs.shape[0]}.")
    return dispatch_op(
        "moonep_grouped_matmul_wgrad",
        grad_output,
        inputs,
        group_ends,
        group_ends_host,
        weights_transposed,
        device_type=_device_type(inputs),
    )
