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

import pytest
import torch

from fsdp_turbo.ops.fused_matmul import fused_matmul
from fsdp_turbo.ops.fused_matmul import fused_matmul_ascendc


@pytest.mark.parametrize("batch", [(), (3,)])
@pytest.mark.parametrize("beta", [0.0, 0.5])
def test_eager_matches_reference(batch, beta):
    """
    Author: liutongtong27
    Date: 2026-11-26
    Description: fused_matmul eager backend matches beta * x3 + alpha * (mat1 @ mat2) for 2-D and 3-D inputs
    Remarks: CPU only, no checkpoint or dataset
    """
    torch.manual_seed(0)
    mat1, mat2, x3 = torch.randn(*batch, 4, 5), torch.randn(*batch, 5, 6), torch.randn(*batch, 4, 6)
    torch.testing.assert_close(fused_matmul(mat1, mat2, x3, alpha=2.0, beta=beta), beta * x3 + 2.0 * (mat1 @ mat2))


def test_ascendc_without_cann_ops_nn_defers_to_registry_fallback(monkeypatch):
    """
    Author: liutongtong27
    Date: 2026-11-26
    Description: fused_matmul ascendc backend raises ModuleNotFoundError without cann_ops_nn so the registry falls back
    Remarks: CPU only, cann_ops_nn availability is mocked
    """
    monkeypatch.setattr(fused_matmul_ascendc, "_cann_ops_nn", lambda: None)
    tensor = torch.ones(2, 2)
    with pytest.raises(ModuleNotFoundError, match="cann_ops_nn"):
        fused_matmul_ascendc.fused_matmul_ascendc(tensor, tensor, tensor, alpha=1.0, beta=1.0)
