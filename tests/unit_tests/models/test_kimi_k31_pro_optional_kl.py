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
"""Exercise the actual training adapter with optional KL and mocked model dependencies."""

import importlib.util
import sys
import unittest
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest.mock import MagicMock, Mock, patch


class _Loss(float):
    def float(self):
        return self

    def detach(self):
        return float(self)

    def __add__(self, other):
        return _Loss(float(self) + float(other))


class _Output(dict):
    def __getattr__(self, key):
        return self[key]


class _BaseModel:
    def __init__(self):
        self.parent_error = None
        self.parent_output = None

    def forward(self, **kwargs):
        if self.parent_error is not None:
            raise self.parent_error
        return self.parent_output


class _Attention:
    def __init__(self, loss):
        self.indexer_loss = loss


class OptionalIndexerLossTests(unittest.TestCase):
    def setUp(self):
        package_name = "_k31_pro_optional_kl"
        package = ModuleType(package_name)
        package.__path__ = []
        self.stack = Mock(side_effect=lambda losses: SimpleNamespace(mean=lambda: _Loss(sum(losses) / len(losses))))
        dependencies = {
            package_name: package,
            "torch": SimpleNamespace(
                Tensor=_Loss,
                nn=SimpleNamespace(Module=object, Embedding=object),
                no_grad=lambda: lambda function: function,
                stack=self.stack,
            ),
            "torch.distributed.tensor": SimpleNamespace(DTensor=object),
            "torch.distributed.tensor._utils": SimpleNamespace(compute_local_shape_and_global_offset=Mock()),
            "transformers.models.llava.modeling_llava": SimpleNamespace(LlavaCausalLMOutputWithPast=_Output),
            "fsdp_turbo.utils.model": SimpleNamespace(init_submodule_weights=Mock()),
            f"{package_name}.dsa": SimpleNamespace(
                KimiDSAAttention=_Attention,
                KimiDSAForCausalLM=_BaseModel,
                KimiK31ProForConditionalGeneration=_BaseModel,
            ),
            f"{package_name}.modeling_kimi_k31_pro": SimpleNamespace(
                Learnable2DInterpPosEmbDivided_fixed=object,
                get_1d_sincos_pos_embed=Mock(),
            ),
            f"{package_name}.modeling_kimi_linear": SimpleNamespace(
                KimiDeltaAttention=object,
                KimiK_3_MoeRMSNormGated=object,
                KimiMoEGate=object,
                KimiRMSNorm=object,
            ),
        }
        source = Path(__file__).resolve().parents[3] / "fsdp_turbo/models/kimi/kimi_k31_pro/adapter.py"
        spec = importlib.util.spec_from_file_location(f"{package_name}.adapter", source)
        adapter = importlib.util.module_from_spec(spec)
        with patch.dict(sys.modules, dependencies):
            spec.loader.exec_module(adapter)
        self.model = adapter.KimiK31ProTrainingModel()
        self.model.training = True
        self.model.config = SimpleNamespace(ignore_index=-100)
        self.model.parent_output = _Output(loss=_Loss(3))
        self.model.parent_error = None
        self.labels = MagicMock()
        self.labels.clone.return_value = self.labels
        self.labels.__getitem__.return_value.ne.return_value.any.return_value.item.return_value = True

    def _set_layers(self, losses):
        self.attentions = [_Attention(loss) for loss in losses]
        self.model.language_model = SimpleNamespace(
            model=SimpleNamespace(layers=[SimpleNamespace(self_attn=attention) for attention in self.attentions])
        )

    def test_absent_kl_returns_ce_without_stacking(self):
        for losses in ([None, None], []):
            with self.subTest(losses=losses):
                self._set_layers(losses)
                output = self.model.forward(labels=self.labels)
                self.assertEqual(output.loss, 3)
                self.assertEqual(output.loss_metrics, {"lm_loss": 3})
                self.stack.assert_not_called()
                self.assertTrue(all(attention.indexer_loss is None for attention in self.attentions))

    def test_mixed_kl_averages_only_available_losses(self):
        self._set_layers([_Loss(2), None, _Loss(4)])
        output = self.model.forward(labels=self.labels)
        self.assertEqual(output.loss, 6)
        self.assertEqual(output.loss_metrics, {"lm_loss": 3, "dsa_loss": 3})
        self.stack.assert_called_once_with([2, 4])
        self.assertTrue(all(attention.indexer_loss is None for attention in self.attentions))

    def test_evaluation_ignores_kl(self):
        self._set_layers([_Loss(2)])
        self.model.training = False
        output = self.model.forward(labels=self.labels)
        self.assertEqual(output.loss_metrics, {"lm_loss": 3})
        self.stack.assert_not_called()
        self.assertIsNone(self.attentions[0].indexer_loss)

    def test_failure_releases_kl(self):
        self._set_layers([_Loss(2), None])
        self.model.parent_error = RuntimeError("model forward failed")
        with self.assertRaisesRegex(RuntimeError, "model forward failed"):
            self.model.forward(labels=self.labels)
        self.assertTrue(all(attention.indexer_loss is None for attention in self.attentions))


if __name__ == "__main__":
    unittest.main()
