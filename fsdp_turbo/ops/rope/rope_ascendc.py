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
"""RotaryMul at the original rotary width with bounded coefficient caching."""

from collections import OrderedDict

import torch

from fsdp_turbo.ops.registry import register_op

try:
    from cann_ops_transformer import ops
except ImportError:
    ops = None

try:
    import torch_npu
except ImportError:
    torch_npu = None

# Source views are retained to prevent allocator-address reuse giving false
# hits. The byte limit includes retained source storages (conservatively).
_COEFFICIENT_CACHE = OrderedDict()
_CACHE_MAX_ENTRIES = 32
_CACHE_MAX_BYTES = 64 * 1024 * 1024


def clear_rope_cache() -> None:
    """Release cached coefficients, e.g. when unloading a model."""
    _COEFFICIENT_CACHE.clear()


def _cache_store(key, sources, coefficients):
    """Store coefficients and retain their sources, evicting LRU entries as needed."""
    if key is None:
        return
    size = sum(tensor.numel() * tensor.element_size() for tensor in coefficients)
    size += sum(tensor.untyped_storage().nbytes() for tensor in sources)
    if size > _CACHE_MAX_BYTES:
        return
    used_bytes = sum(entry_bytes for _, _, entry_bytes in _COEFFICIENT_CACHE.values())
    while _COEFFICIENT_CACHE and (
        len(_COEFFICIENT_CACHE) >= _CACHE_MAX_ENTRIES or used_bytes + size > _CACHE_MAX_BYTES
    ):
        _, (_, _, evicted_bytes) = _COEFFICIENT_CACHE.popitem(last=False)
        used_bytes -= evicted_bytes
    _COEFFICIENT_CACHE[key] = (sources, coefficients, size)


def _coefficient_key(tensor):
    return (
        tensor.device,
        tensor.dtype,
        tensor.data_ptr(),
        tuple(tensor.shape),
        tuple(tensor.stride()),
        tensor._version,
    )


@torch.inference_mode(False)
def _pack_coefficients(cos, sin, *, interleaved, inverse):
    key = None
    # No Python cache mutation in compiled graphs. Inference tensors lack a
    # version counter; bypass caching to avoid stale values after mutation.
    if not torch.compiler.is_compiling():
        try:
            key = (
                _coefficient_key(cos),
                _coefficient_key(sin),
                interleaved,
                inverse,
            )
        except RuntimeError:
            pass
    cached = _COEFFICIENT_CACHE.get(key)
    if cached is not None:
        _COEFFICIENT_CACHE.move_to_end(key)
        _, coefficients, _ = cached
        return coefficients
    sources = cos, sin
    cos, sin = cos.float(), sin.float()
    if inverse:
        sin = -sin
    if interleaved:
        cos, sin = cos.repeat_interleave(2, -1), sin.repeat_interleave(2, -1)
    else:
        cos, sin = torch.cat((cos, cos), -1), torch.cat((sin, sin), -1)
    packed = cos.contiguous(), sin.contiguous(), (-sin).contiguous()
    _cache_store(key, sources, packed)
    return packed


class _RotaryMulFunction(torch.autograd.Function):
    """Save only fixed coefficients, including cached transpose-rotation sin."""

    @staticmethod
    def forward(ctx, value, cos, sin, backward_sin, interleaved):
        ctx.save_for_backward(cos, sin, backward_sin)
        ctx.interleaved = interleaved
        return torch_npu.npu_rotary_mul(
            value,
            cos,
            sin,
            rotary_mode="interleave" if interleaved else "half",
        )

    @staticmethod
    def backward(ctx, grad_output):
        cos, sin, backward_sin = ctx.saved_tensors
        # The transpose of the rotation negates sin, even for non-unit
        # coefficients. Reuse this Function to support higher-order gradients.
        grad = _RotaryMulFunction.apply(
            grad_output.contiguous(),
            cos,
            backward_sin,
            sin,
            ctx.interleaved,
        )
        return grad, None, None, None, None


def _supports_fused_layout(shape, coeff_shape, interleaved):
    """Conservative RotaryMul limits for the normalized BSND layout."""
    batch, sequence, heads, dim = shape
    if min(shape) == 0 or dim % 2 or dim >= 896 or batch >= 1000 or heads >= 1000:
        return False
    if interleaved:
        return batch * heads < 1000 and coeff_shape == (1, sequence, 1, dim // 2)
    return coeff_shape in (
        (1, sequence, 1, dim // 2),
        (batch, sequence, 1, dim // 2),
        (batch, sequence, heads, dim // 2),
    )


def _apply_rotary_mul(x, cos, sin, *, interleaved, inverse):
    """Normalize BSND layout and rotate at the original width, restoring dtype."""
    value = x
    if x.ndim == 3:
        value = value.unsqueeze(2)
        cos = cos.reshape((1,) * (3 - cos.ndim) + cos.shape).unsqueeze(-2)
        sin = sin.reshape((1,) * (3 - sin.ndim) + sin.shape).unsqueeze(-2)
    else:
        cos = cos.reshape((1,) * (4 - cos.ndim) + cos.shape)
        sin = sin.reshape((1,) * (4 - sin.ndim) + sin.shape)
    if not _supports_fused_layout(tuple(value.shape), tuple(cos.shape), interleaved):
        raise ValueError(f"RotaryMul does not support input {tuple(value.shape)} with coefficients {tuple(cos.shape)}")
    cos, sin, backward_sin = _pack_coefficients(cos, sin, interleaved=interleaved, inverse=inverse)
    result = _RotaryMulFunction.apply(value.float().contiguous(), cos, sin, backward_sin, interleaved)
    if x.ndim == 3:
        result = result.squeeze(2)
    return result.to(x.dtype)


@register_op("rope", "ascendc", devices=("npu",))
def rope(
    x: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    *,
    interleaved: bool = False,
    inverse: bool = False,
    inplace: bool = False,
) -> torch.Tensor:
    """Run RotaryMul in FP32 at the original width, retaining coefficient caching."""
    if x.device.type != "npu":
        raise ValueError("Fused RoPE requires NPU tensors")
    if torch_npu is None or not hasattr(torch_npu, "npu_rotary_mul"):
        raise RuntimeError("AscendC RoPE requires torch_npu.npu_rotary_mul")
    result = _apply_rotary_mul(x, cos, sin, interleaved=interleaved, inverse=inverse)
    return x.copy_(result) if inplace else result


@torch.inference_mode(False)
@torch.no_grad()
def _pack_partial_coefficients(cos, sin, *, inverse, dtype):
    """Pack [S, rd/2] rows without padding, using the shared coefficient cache."""
    key = None
    if not torch.compiler.is_compiling():
        try:
            key = (_coefficient_key(cos), _coefficient_key(sin), 'partial', inverse, dtype)
        except RuntimeError:
            pass
    cached = _COEFFICIENT_CACHE.get(key)
    if cached is not None:
        _COEFFICIENT_CACHE.move_to_end(key)
        _, coefficients, _ = cached
        return coefficients

    # Retain the keyed storage, not the FP32/negated temporaries below.
    sources = cos, sin
    sequence, half = cos.shape
    cos, sin = cos.float(), sin.float()
    if inverse:
        sin = -sin
    width = 2 * half
    r1 = cos.repeat_interleave(2, -1).reshape(1, sequence, 1, width).to(dtype).contiguous()
    r2 = sin.repeat_interleave(2, -1).reshape(1, sequence, 1, width).to(dtype).contiguous()
    _cache_store(key, sources, (r1, r2))
    return r1, r2


def _partial_coefficient_pairs(cos, sin, sequence):
    """Return [S, rd/2] rows, rejecting layouts the partial kernels cannot index."""
    if cos.ndim == 2:
        pairs = cos, sin
    elif cos.ndim == 4 and cos.shape[0] == 1 and cos.shape[2] == 1:
        pairs = cos.reshape(cos.shape[1], cos.shape[-1]), sin.reshape(sin.shape[1], sin.shape[-1])
    else:
        raise ValueError("Fused partial RoPE requires [S,R/2] or [1,S,1,R/2] coefficients")
    positions = pairs[0].shape[0]
    if positions == sequence:
        return pairs
    raise ValueError(f"cos/sin cover {positions} positions but x has {sequence}.")


class _CannPartialRotary(torch.autograd.Function):
    """Partial RoPE saving only coefficients for its fused backward."""

    @staticmethod
    def forward(ctx, x, r1, r2, rd, inplace):
        if ops is None:
            raise RuntimeError("CANN partial RoPE requires cann_ops_transformer")
        ctx.rd = rd
        ctx.save_for_backward(r1, r2)
        out = x if inplace else x.clone(memory_format=torch.contiguous_format)
        # Clone inside the Function so input views do not acquire CopySlices.
        xin = out if out.dim() == 4 else out.unsqueeze(2)
        ops.inplace_partial_rotary_mul(
            xin,
            r1,
            r2,
            rotary_mode="interleave",
            partial_slice=[x.shape[-1] - rd, x.shape[-1]],
        )
        if inplace:
            ctx.mark_dirty(x)
        return out

    @staticmethod
    def backward(ctx, grad_output):
        r1, r2 = ctx.saved_tensors
        dim = grad_output.shape[-1]
        # Other branches or repeated backward may share even contiguous gradients.
        grad_x = grad_output.clone(memory_format=torch.contiguous_format)
        gin = grad_x if grad_x.dim() == 4 else grad_x.unsqueeze(2)
        ops.inplace_partial_rotary_mul_backward(
            gin,
            r1,
            r2,
            rotary_mode="interleave",
            partial_slice=[dim - ctx.rd, dim],
        )
        return grad_x, None, None, None, None


@register_op("partial_rope", "ascendc", devices=("npu",))
def partial_rope(
    x: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    *,
    inverse: bool = False,
    inplace: bool = True,
) -> torch.Tensor:
    """Use CANN partial rotation, rejecting unsupported inputs or dependencies."""
    rotary_dim = 2 * cos.shape[-1]
    pairs = _partial_coefficient_pairs(cos, sin, x.shape[1])
    if not x.is_contiguous() or x.numel() == 0:
        raise ValueError("CANN partial RoPE requires a non-empty contiguous input")
    if rotary_dim > x.shape[-1]:
        raise ValueError(f"invalid rope dim rd={rotary_dim} for a tensor with last dim {x.shape[-1]}.")
    r1, r2 = _pack_partial_coefficients(*pairs, inverse=inverse, dtype=x.dtype)
    return _CannPartialRotary.apply(x, r1, r2, rotary_dim, inplace)


@register_op("inplace_rope", "ascendc", devices=("npu",))
def inplace_rope(
    x: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    *,
    interleaved: bool = False,
    inverse: bool = False,
    inplace: bool = False,
) -> torch.Tensor:
    """Apply RotaryMul to the trailing block, preserving the leading channels."""
    rotary_dim = 2 * cos.shape[-1]
    rope_x = x[..., -rotary_dim:]
    if cos.ndim == 2:
        coeff_shape = (1, cos.shape[0], *([1] if rope_x.ndim == 4 else []), cos.shape[-1])
        cos, sin = cos.reshape(coeff_shape), sin.reshape(coeff_shape)
    rotated = rope(rope_x, cos, sin, interleaved=interleaved, inverse=inverse)
    out = x if inplace else x.clone()
    out[..., -rotary_dim:] = rotated
    return out


@register_op("rotary_mul", "ascendc", devices=("npu",))
def rotary_mul(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """Apply native half rotation with full-width coefficients."""
    if torch_npu is None or not hasattr(torch_npu, "npu_rotary_mul"):
        raise RuntimeError("AscendC RotaryMul requires torch_npu.npu_rotary_mul")
    return torch_npu.npu_rotary_mul(x, cos, sin)
