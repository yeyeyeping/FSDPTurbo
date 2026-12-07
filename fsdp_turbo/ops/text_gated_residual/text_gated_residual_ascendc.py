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

"""text gated residual on the AscendC custom operator.

The kernel lives in ``cann_ops_transformer_custom``; importing this module on a
host without the matching ACLNN package raises ``ModuleNotFoundError`` at call
time, which the operator registry turns into a fallback to the eager reference.
"""

import torch

from fsdp_turbo.ops.registry import register_op


@register_op("text_gated_residual", "ascendc", devices=("npu",))
def text_gated_residual_ascendc(
    x: torch.Tensor,
    gamma: torch.Tensor,
    w_down: torch.Tensor,
    w_up: torch.Tensor,
    w_gate: torch.Tensor | None = None,
    *,
    hc_count: int,
    hidden_size: int,
    eps: float = 1e-6,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Run the fused hyper-connection kernel (first-order gradients only)."""
    if gamma is None:
        raise ValueError("text_gated_residual requires the hyper-connection norm weight `gamma`.")
    # Reserve the built-in operator namespace before importing the custom package,
    # so the custom ops register as fragments instead of taking over the namespace.
    try:
        import cann_ops_transformer.op_builder.builder  # noqa: F401
    except ModuleNotFoundError as error:
        if error.name not in (
            "cann_ops_transformer",
            "cann_ops_transformer.op_builder",
            "cann_ops_transformer.op_builder.builder",
        ):
            raise

    from cann_ops_transformer_custom.ops.mhc.text_gated_residual import text_gated_residual

    # The ACLNN kernel computes the RMS statistic in fp32 and rejects a bf16 gamma.
    if gamma.dtype != torch.float32:
        gamma = gamma.float()

    result = text_gated_residual(
        x,
        w_down,
        w_up,
        w_gate=w_gate,
        gamma=gamma,
        channels=hc_count,
        eps=eps,
    )
    if w_gate is None:
        return result
    mixed, injection = result
    # The decoder re-injects the layer output into every stream, so the
    # pre-attention hyper input ``x`` travels back with the injection weights.
    return mixed, x, injection


__all__ = ["text_gated_residual_ascendc"]
