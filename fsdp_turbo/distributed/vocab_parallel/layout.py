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

"""Logical dimensions of embeddings managed by vocabulary parallelism."""

import torch


def vocab_table_rows(model: torch.nn.Module) -> dict[str, int]:
    """Return logical row counts keyed by canonical parameter name, excluding VP padding."""
    return {
        f"{name}.weight" if name else "weight": module.num_embeddings
        for name, module in model.named_modules()
        if hasattr(module, "_vp_vocab_start_index")
    }
