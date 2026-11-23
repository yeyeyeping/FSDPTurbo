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
"""Independent sparse indexer gradient and its detached attention teacher."""

from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar

import torch

from fsdp_turbo.ops.registry import dispatch_op
from fsdp_turbo.ops.sparse_flash_mla.sparse_flash_mla_eager import _teacher

_terms: ContextVar[list[torch.Tensor] | None] = ContextVar("slig_terms", default=None)


@contextmanager
def collect_indexer_gradients() -> Iterator[list[torch.Tensor]]:
    """Collect unnormalized gradient carriers during the original model forward."""
    terms = []
    token = _terms.set(terms)
    try:
        yield terms
    finally:
        _terms.reset(token)


def record_indexer_gradient(
    query: torch.Tensor,
    kv: torch.Tensor,
    compressed: torch.Tensor,
    window: torch.Tensor,
    indices: torch.Tensor,
    inputs: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
    sinks: torch.Tensor,
    scale: float,
    ratio: int,
    fused: bool,
    query_mask: torch.Tensor | None,
) -> None:
    """Build the local gradient sum using cache-relative indices; replay never appends to the original loss."""
    if query_mask is not None:
        indices = indices.masked_fill(~query_mask.bool().unsqueeze(-1), -1)
    target = _teacher(query, kv, compressed, window, indices, sinks, scale)
    term = dispatch_op(
        "sparse_indexer_gradient",
        *inputs,
        indices,
        target,
        ratio,
        device_type=query.device.type if fused else "cpu",
    )
    terms = _terms.get()
    if terms is not None:
        terms.append(term)
