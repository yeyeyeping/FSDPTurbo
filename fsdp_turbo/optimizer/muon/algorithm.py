# Copyright (c) 2026, Huawei Technologies Co., Ltd. All rights reserved.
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

"""Muon math: Newton-Schulz, update rules and flat momentum. Nothing here communicates."""

from __future__ import annotations

import math
from functools import cache
from typing import Dict, FrozenSet, List, Sequence, Tuple

import torch

from ..common.state_residency import local_of

# --------------------------------------------------------------------------
# Newton-Schulz orthogonalization (2-D and batched).
# --------------------------------------------------------------------------


# Keller / Moonlight quintic: max slope at zero. Used every step unless
# hybrid_ns (DeepSeek-V4): first 8 steps primary, then secondary.
_NS_COEFF_PRIMARY: Tuple[float, float, float] = (3.4445, -4.7750, 2.0315)
_NS_COEFF_SECONDARY: Tuple[float, float, float] = (2.0, -1.5, 0.5)
_HYBRID_NS_SWITCH_STEP = 8

# Gram NS pays off once the long side is enough longer than the short side
# that the two rectangular multiplies per step dominate. Near-square inputs
# stay on the original loop.
_GRAM_MIN_ASPECT = 1.5


def _ns_coeffs(step_index: int, hybrid_ns: bool) -> Tuple[float, float, float]:
    if hybrid_ns and step_index >= _HYBRID_NS_SWITCH_STEP:
        return _NS_COEFF_SECONDARY
    return _NS_COEFF_PRIMARY


def _prefers_gram(rows: int, cols: int) -> bool:
    short, long = (rows, cols) if rows <= cols else (cols, rows)
    return long > short * _GRAM_MIN_ASPECT


def _gram_reset_indices(steps: int, reset_steps: int = 2) -> FrozenSet[int]:
    """Iterations that rebuild the Gram from the current X, every ``reset_steps``.

    Stabilized Gram Newton-Schulz (Tri Dao) runs a few half-precision steps,
    then sets ``R = X @ X.T`` and ``Q = I``. A spurious negative eigenvalue
    grows by about ``h(0) ** 2`` per step, and the Moonlight slope makes that
    factor about 12, so the default two-step block keeps bf16 from overflowing
    where a three-step gap does not. ``steps <= reset_steps`` restarts nothing.
    """
    return frozenset(range(reset_steps, steps, reset_steps))


def _gram_newtonschulz(X: torch.Tensor, steps: int, hybrid_ns: bool, reset_steps: int) -> torch.Tensor:
    """Newton-Schulz on the short-side Gram. ``X`` is already the wide layout."""
    # Imported on first use so importing the optimizer stays inert.
    from fsdp_turbo.ops.fused_matmul import fused_matmul

    squeeze = X.ndim == 2
    if squeeze:
        X = X.unsqueeze(0)
    X = X.float()
    X = X / (X.norm(dim=(-2, -1), keepdim=True) + 1e-7)
    X = X.bfloat16()

    resets = _gram_reset_indices(steps, reset_steps)
    R = X @ X.mT
    Q = None
    for step_index in range(steps):
        a, b, c = _ns_coeffs(step_index, hybrid_ns)
        if step_index in resets:
            X = Q @ X
            R = X @ X.mT
            Q = None
        Z = fused_matmul(R, R, R, alpha=c, beta=b)
        if Q is None:
            Q = Z.clone()
            Q.diagonal(dim1=-2, dim2=-1).add_(a)
        else:
            Q = fused_matmul(Q, Z, Q, alpha=1.0, beta=a)
        if step_index + 1 < steps and (step_index + 1) not in resets:
            RZ = fused_matmul(R, Z, R, alpha=1.0, beta=a)
            R = fused_matmul(Z, RZ, RZ, alpha=1.0, beta=a)
    X = Q @ X
    return X.squeeze(0) if squeeze else X


def zeropower_via_newtonschulz5(G, steps, hybrid_ns: bool = False, gram_ns: bool = True, gram_reset_steps: int = 2):
    """Quintic Newton-Schulz orthogonalization.

    ``gram_ns`` iterates on the short-side Gram for elongated matrices (same
    result, fewer FLOPs); off, every matrix runs the plain quintic.
    """
    from fsdp_turbo.ops.fused_matmul import fused_matmul

    if len(G.shape) != 2:
        raise ValueError(f"zeropower_via_newtonschulz5 expects a 2-D tensor, got shape {G.shape}")

    original_dtype = G.dtype
    X = G.bfloat16()
    transposed = G.size(0) > G.size(1)
    if transposed:
        X = X.T
    if gram_ns and _prefers_gram(X.size(0), X.size(1)):
        X = _gram_newtonschulz(X, steps, hybrid_ns, gram_reset_steps)
    else:
        X = X / (X.norm() + 1e-7)
        for step_index in range(steps):
            a, b, c = _ns_coeffs(step_index, hybrid_ns)
            A = X @ X.mT
            B = fused_matmul(A, A, A, alpha=c, beta=b)
            X = fused_matmul(B, X, X, alpha=1.0, beta=a)

    if transposed:
        X = X.T
    return X.to(original_dtype)


def zeropower_via_newtonschulz5_batched(
    G, steps, hybrid_ns: bool = False, gram_ns: bool = True, gram_reset_steps: int = 2
):
    """Batched Newton-Schulz; ``G`` is ``[batch, rows, cols]``."""
    from fsdp_turbo.ops.fused_matmul import fused_matmul

    if G.ndim != 3:
        raise ValueError(
            f"zeropower_via_newtonschulz5_batched expects a 3-D tensor [batch, rows, cols], got shape {tuple(G.shape)}"
        )

    original_dtype = G.dtype
    X = G.bfloat16()
    transposed = G.size(-2) > G.size(-1)
    if transposed:
        X = X.mT
    if gram_ns and _prefers_gram(X.size(-2), X.size(-1)):
        X = _gram_newtonschulz(X, steps, hybrid_ns, gram_reset_steps)
    else:
        X = X / (X.norm(dim=(-2, -1), keepdim=True) + 1e-7)
        for step_index in range(steps):
            a, b, c = _ns_coeffs(step_index, hybrid_ns)
            A = X @ X.mT
            B = fused_matmul(A, A, A, alpha=c, beta=b)
            X = fused_matmul(B, X, X, alpha=1.0, beta=a)

    if transposed:
        X = X.mT
    return X.to(original_dtype)


@cache
def _rms_scale(long_side: int, dtype: torch.dtype) -> float:
    # Match new_tensor's dtype rounding on CPU; uploading a device scalar
    # would synchronize all earlier compute merely to scale the NS result.
    return torch.tensor(long_side**0.5, dtype=dtype, device="cpu").item()


@torch.no_grad()
def match_update_rms(orthogonal_update: torch.Tensor) -> torch.Tensor:
    """Scale by dtype-rounded ``sqrt(max(rows, cols))`` without a device scalar."""
    if orthogonal_update.ndim not in (2, 3):
        raise ValueError(
            f"orthogonal_update must be 2D or batched 3D [batch, rows, cols], got shape {tuple(orthogonal_update.shape)}"
        )
    scale = _rms_scale(max(orthogonal_update.shape[-2:]), orthogonal_update.dtype)
    return orthogonal_update * scale


# --------------------------------------------------------------------------
# Muon update rules.
#
# Effective learning rate (AdamW-RMS match), decoupled weight decay, dtype
# cast and the write-back onto rank-local parameter storage. Nothing here
# communicates or knows about parameter types, owners, waves or state residency.
# --------------------------------------------------------------------------


def adjust_lr_wd_for_muon(lr, matched_adamw_rms, param_shape):
    """``lr * sqrt(max(rows, cols)) * matched_adamw_rms`` for a ``[rows, cols, ...]`` matrix shape."""
    A, B = param_shape[:2]
    adjusted_ratio = math.sqrt(max(A, B)) * matched_adamw_rms
    return lr * adjusted_ratio


def apply_param_updates_foreach(
    entries: Sequence[Tuple[torch.Tensor, torch.Tensor, float, float, float]],
) -> None:
    """Apply ``(parameter, update, lr, weight_decay, adjusted_lr)`` entries.

    Entries sharing ``(lr, weight_decay, adjusted_lr, dtype)`` are applied
    with one ``_foreach_mul_`` + one ``_foreach_add_`` per group.  Updates
    run on rank-local tensors (communication-free, same as DTensor
    dispatch).
    """
    groups: Dict[
        Tuple[float, float, float, torch.dtype],
        List[Tuple[torch.Tensor, torch.Tensor]],
    ] = {}
    for parameter, update, lr, weight_decay, adjusted_lr in entries:
        key = (lr, weight_decay, adjusted_lr, parameter.dtype)
        groups.setdefault(key, []).append((parameter, update))
    for (lr, weight_decay, adjusted_lr, _), items in groups.items():
        params: List[torch.Tensor] = []
        updates: List[torch.Tensor] = []
        for parameter, update in items:
            local_param = local_of(parameter)
            local_update = local_of(update)
            if local_update.dtype != local_param.dtype:
                local_update = local_update.to(dtype=local_param.dtype)
            params.append(local_param)
            updates.append(local_update)
        torch._foreach_mul_(params, 1 - lr * weight_decay)
        torch._foreach_add_(params, updates, alpha=-adjusted_lr)


# --------------------------------------------------------------------------
# Per-wave flattened Muon momentum.
#
# Each lifetime group packs local grads into one ``work_flat``, then updates
# momentum with ``_foreach_mul_`` / ``_foreach_add_``. ``ns_input`` is a view
# into ``work_flat`` and lives until the group's last-use wave.
# --------------------------------------------------------------------------


def update_flat_momentum(
    buffer: torch.Tensor,
    gradient: torch.Tensor,
    *,
    momentum: float,
    nesterov: bool,
    reuse_gradient: bool = False,
) -> torch.Tensor:
    """Update contiguous momentum and return an NS input independent of it.

    ``reuse_gradient`` is only for a caller-owned packed workspace; a live
    parameter gradient must keep its values and receives a fresh output.
    """
    buffer.mul_(momentum)
    buffer.add_(gradient)
    if reuse_gradient:
        if nesterov:
            gradient.add_(buffer, alpha=momentum)
        else:
            gradient.copy_(buffer)
        return gradient
    if nesterov:
        return torch.add(gradient, buffer, alpha=momentum)
    return buffer.clone()


def update_momentum_foreach(
    buffers: list[torch.Tensor],
    gradients: list[torch.Tensor],
    *,
    momentum: float,
    nesterov: bool,
) -> None:
    """:func:`update_flat_momentum` with ``reuse_gradient`` over separate buffers: NS inputs overwrite ``gradients``."""
    torch._foreach_mul_(buffers, momentum)
    torch._foreach_add_(buffers, gradients)
    if nesterov:
        torch._foreach_add_(gradients, buffers, alpha=momentum)
    else:
        torch._foreach_copy_(gradients, buffers)
