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

"""Device-dispatched gated delta rule with explicit backend selection."""

import torch

from fsdp_turbo.ops.registry import dispatch_op


def chunk_gdn(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    scale: float | None = None,
    initial_state: torch.Tensor | None = None,
    output_final_state: bool = False,
    use_qk_l2norm_in_kernel: bool = False,
    cu_seqlens: torch.Tensor | None = None,
    chunk_size: int = 64,
    head_first: bool = False,
    implementation: str = 'auto',
    cp_context: object | None = None,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Compute GDN in BTHD layout, preserving state and packed sequence boundaries.

    ``eager`` selects the portable implementation on the input device.
    ``ascendc`` requires the NPU kernel and never silently falls back.
    ``cp_context`` selects FLA's context-parallel path for KV-AllGather. It
    requires the default ``auto`` implementation because the other backends do
    not provide the FLA context-parallel state exchange. No checkpoint replay
    or other training-context arguments are accepted. AscendC supports BF16
    initial-state gradients on Ascend 950; final-state gradients require eager.
    """
    if cp_context is not None:
        if implementation != 'auto':
            raise ValueError("GDN KV-AllGather CP requires implementation='auto'.")
        from fla.ops.gated_delta_rule import chunk_gated_delta_rule

        return chunk_gated_delta_rule(
            q,
            k,
            v,
            g=g,
            beta=beta,
            scale=scale,
            initial_state=initial_state,
            output_final_state=output_final_state,
            use_qk_l2norm_in_kernel=use_qk_l2norm_in_kernel,
            cu_seqlens=cu_seqlens,
            chunk_size=chunk_size,
            cp_context=cp_context,
        )

    device_type = 'cpu' if implementation == 'eager' else q.device.type
    if implementation == 'ascendc' and device_type != 'npu':
        raise ValueError('AscendC GDN requires NPU tensors.')
    backend_options = {'implementation': implementation} if device_type == 'npu' else {}
    return dispatch_op(
        'chunk_gated_delta_rule',
        q,
        k,
        v,
        g,
        beta,
        scale=scale,
        initial_state=initial_state,
        output_final_state=output_final_state,
        use_qk_l2norm_in_kernel=use_qk_l2norm_in_kernel,
        cu_seqlens=cu_seqlens,
        chunk_size=chunk_size,
        head_first=head_first,
        device_type=device_type,
        **backend_options,
    )


def fused_recurrent_gdn(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    scale: float | None = None,
    initial_state: torch.Tensor | None = None,
    output_final_state: bool = False,
    use_qk_l2norm_in_kernel: bool = False,
    implementation: str = 'auto',
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Compute recurrent GDN for cached continuation without mutating the input state."""
    device_type = 'cpu' if implementation == 'eager' else q.device.type
    return dispatch_op(
        'fused_recurrent_gated_delta_rule',
        q,
        k,
        v,
        g,
        beta,
        scale=scale,
        initial_state=initial_state,
        output_final_state=output_final_state,
        use_qk_l2norm_in_kernel=use_qk_l2norm_in_kernel,
        device_type=device_type,
    )


__all__ = [
    "chunk_gdn",
    "fused_recurrent_gdn",
]
