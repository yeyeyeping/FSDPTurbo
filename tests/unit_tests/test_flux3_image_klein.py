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
"""CPU tests for the FLUX.3 Image Klein configuration guards."""

import pytest
import torch

from fsdp_turbo.models.flux.flux3_image_klein import Flux3ForTraining, Flux3Transformer2DModel

# Smallest structure that still builds: inner_dim 16, one mode block, one single-stream
# block, RoPE axes summing to the attention head dim.
_TINY_MODEL = {
    "in_channels": 8,
    "cond_in_channels": 8,
    "num_layers": 1,
    "num_single_layers": 1,
    "attention_head_dim": 8,
    "num_attention_heads": 2,
    "joint_attention_dim": 16,
    "timestep_channels": 8,
    "mlp_ratio": 2.0,
    "axes_dims_rope": (2, 2, 2, 2),
}


def _forward_inputs():
    return dict(
        hidden_states=torch.randn(4, _TINY_MODEL["in_channels"]),
        encoder_hidden_states=torch.randn(6, _TINY_MODEL["joint_attention_dim"]),
        timestep=torch.tensor(0.5),
        img_ids=torch.arange(16, dtype=torch.float32).reshape(4, 4) * 0.5,
        txt_ids=torch.stack([torch.arange(6)] * 4, dim=-1),
    )


def test_deterministic_timestep_without_replay_seed_raises():
    with pytest.raises(ValueError, match="loss_replay_seed"):
        Flux3ForTraining(enable_deterministic_timestep=True)


def test_deterministic_timestep_with_replay_seed_is_allowed():
    model = Flux3ForTraining(
        flow_map=True,
        enable_deterministic_timestep=True,
        loss_replay_seed=12345,
        **_TINY_MODEL,
    )

    assert model.enable_deterministic_timestep is True
    assert model.loss_replay_seed == 12345


def test_non_flow_map_transformer_rejects_target_timestep():
    model = Flux3Transformer2DModel(flow_map=False, **_TINY_MODEL)

    with pytest.raises(ValueError, match="flow-map"):
        model(**_forward_inputs(), target_timestep=torch.tensor(0.5))


def test_flow_map_transformer_requires_target_timestep():
    model = Flux3Transformer2DModel(flow_map=True, **_TINY_MODEL)

    with pytest.raises(ValueError, match="flow-map"):
        model(**_forward_inputs())
