# Copyright (c) 2026, Huawei Technologies Co., Ltd. All rights reserved.
"""Tests for accelerator tensor-layout normalization."""

import torch

from fsdp_turbo.utils.model import canonical_contiguous


def test_canonical_contiguous_keeps_dense_tensor():
    tensor = torch.arange(24, dtype=torch.float32).reshape(2, 3, 4)
    out = canonical_contiguous(tensor)
    assert out.data_ptr() == tensor.data_ptr()
    assert out.stride() == (12, 4, 1)


def test_canonical_contiguous_densifies_batch_one_prefix_slice():
    # A dim-1 slice of a batch-1 tensor is "contiguous" for PyTorch even though
    # its batch stride still spans the parent; CANN kernels reject that layout.
    full = torch.arange(2 * 16 * 1 * 4, dtype=torch.float32).reshape(2, 16, 1, 4)
    sliced = full[:1, :8]
    assert sliced.is_contiguous()
    assert sliced.stride(0) != sliced.numel() // sliced.shape[0]

    out = canonical_contiguous(sliced)
    assert out.shape == sliced.shape
    assert out.stride() == (32, 4, 4, 1)
    assert torch.equal(out, sliced)
    assert out.data_ptr() != sliced.data_ptr()


def test_canonical_contiguous_copies_other_views():
    full = torch.arange(2 * 16 * 4, dtype=torch.float32).reshape(2, 16, 4)
    sliced = full[:, 4:12]
    out = canonical_contiguous(sliced)
    assert out.is_contiguous()
    assert torch.equal(out, sliced)

    # Inner strides are non-standard while stride(0) still matches the dense
    # value; the full-stride comparison must still force a copy.
    tensor = torch.arange(24, dtype=torch.float32).reshape(2, 3, 4).transpose(1, 2)
    assert tensor.stride(0) == 12
    out = canonical_contiguous(tensor)
    assert out.stride() == (12, 3, 1)
    assert torch.equal(out, tensor)


def test_canonical_contiguous_keeps_scalar_and_empty_tensors():
    scalar = torch.tensor(1.0)
    assert canonical_contiguous(scalar) is scalar

    empty = torch.empty(0, 3)
    assert canonical_contiguous(empty) is empty
