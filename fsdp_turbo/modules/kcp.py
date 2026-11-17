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
"""Compatibility imports for KCP operators; implementations live in ops."""

from fsdp_turbo.ops import kcp as _kcp_ops
from fsdp_turbo.ops.kcp import (
    build_kcp_context,
    kcp_causal_conv1d,
    kcp_chunk_kda,
)

_ensure_triton_driver = _kcp_ops._ensure_triton_driver

__all__ = ["build_kcp_context", "kcp_causal_conv1d", "kcp_chunk_kda"]
