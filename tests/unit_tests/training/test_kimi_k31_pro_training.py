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


"""Check device-specific Kimi-K31-Pro Indexer KL training without PyTorch."""

from contextlib import contextmanager
import importlib.util
from pathlib import Path
import sys
from types import ModuleType, SimpleNamespace
import unittest
from unittest.mock import MagicMock, Mock, patch, sentinel


def _load_module(name, relative_path, modules):
    source = Path(__file__).resolve().parents[3] / relative_path
    spec = importlib.util.spec_from_file_location(name, source)
    module = importlib.util.module_from_spec(spec)
    with patch.dict(sys.modules, modules):
        spec.loader.exec_module(module)
    return module


class KimiK31ProTrainingTests(unittest.TestCase):
    def setUp(self):
        self.grad_enabled = True

        @contextmanager
        def no_grad():
            previous = self.grad_enabled
            self.grad_enabled = False
            try:
                yield
            finally:
                self.grad_enabled = previous

        @contextmanager
        def set_grad_enabled(enabled):
            previous = self.grad_enabled
            self.grad_enabled = enabled
            try:
                yield
            finally:
                self.grad_enabled = previous

        functional = SimpleNamespace(pad=Mock(return_value=sentinel.padded))
        self.torch = SimpleNamespace(
            Tensor=object,
            nn=SimpleNamespace(Module=object, Embedding=object, functional=functional),
            no_grad=no_grad,
            is_grad_enabled=lambda: self.grad_enabled,
            set_grad_enabled=set_grad_enabled,
            accelerator=SimpleNamespace(get_device_name=Mock(return_value="Ascend910B")),
            stack=Mock(return_value=MagicMock()),
            arange=Mock(return_value=MagicMock()),
            einsum=Mock(side_effect=self._attention_projection),
            cat=Mock(return_value=MagicMock()),
            relu=Mock(return_value=MagicMock()),
            isfinite=Mock(return_value=True),
        )
        self.modules = {"torch": self.torch, "torch.nn": self.torch.nn}

    def _attention_projection(self, *args):
        self.assertTrue(self.grad_enabled)
        return MagicMock()

    def _load_attention(self, topk=None, sparse_attention=None, kl_loss=None):
        package_name = "_test_kimi_k31_pro_selection"
        package = ModuleType(package_name)
        package.__path__ = []

        modules = {
            **self.modules,
            package_name: package,
            f"{package_name}.configuration_kimi_k31_pro": SimpleNamespace(KimiLinearConfig=object),
            f"{package_name}.modeling_kimi_k31_pro": SimpleNamespace(KimiK31ProForConditionalGeneration=object),
            f"{package_name}.modeling_kimi_linear": SimpleNamespace(
                KimiMLAAttention=object,
                KimiRMSNorm=object,
                KimiDecoderLayer=object,
                KimiLinearModel=object,
                KimiLinearForCausalLM=object,
            ),
            f"{package_name}.moe": SimpleNamespace(FSDPTurboKimiSparseMoeBlock=object),
            "fsdp_turbo.ops.flash_attn": SimpleNamespace(flash_attention_forward=Mock()),
            "fsdp_turbo.ops.lightning_indexer": SimpleNamespace(
                lightning_indexer_topk=topk, lightning_indexer_kl_loss=kl_loss
            ),
            "fsdp_turbo.ops.sparse_flash_attention": SimpleNamespace(sparse_flash_attention=sparse_attention),
        }
        return _load_module(f"{package_name}.dsa", "fsdp_turbo/models/kimi/kimi_k31_pro/dsa.py", modules)

    def _check_fused_selection(self, enable_indexer_loss):
        projection_grad_states = []

        def project(*args):
            projection_grad_states.append(self.grad_enabled)
            return MagicMock(), MagicMock(), MagicMock()

        def attend(*args, **kwargs):
            self.assertTrue(self.grad_enabled)
            self.assertIs(args[3], sentinel.indices)
            self.assertTrue(kwargs["return_softmax_stats"])
            return sentinel.context, sentinel.maximum, sentinel.denominator

        indices = MagicMock()
        indices.squeeze.return_value = sentinel.indices
        topk = Mock(return_value=indices)
        sparse_attention = Mock(side_effect=attend)
        self.torch.arange.return_value.__getitem__.return_value.__ge__.return_value = MagicMock()
        kl_loss = Mock(return_value=2.0)
        backend = self._load_attention(topk, sparse_attention, kl_loss)
        attention = SimpleNamespace(
            training=True,
            attention_dropout=0,
            num_heads=96,
            qk_nope_head_dim=128,
            qk_rope_head_dim=64,
            v_head_dim=128,
            kv_lora_rank=512,
            kv_b_proj=MagicMock(),
            indexer=SimpleNamespace(num_heads=32, head_dim=128, topk=2048, project=Mock(side_effect=project)),
            scaling=192**-0.5,
            use_output_gate=False,
            o_proj=Mock(return_value=sentinel.output),
            indexer_loss=None,
        )
        attention.kv_b_proj.weight.view.return_value.split.return_value = (sentinel.key_weight, sentinel.value_weight)
        hidden = MagicMock(shape=(2, 2165, 32))
        hidden.device.type = "npu"
        query = MagicMock()
        query.split.return_value = (sentinel.query_plain, MagicMock())
        latent = MagicMock()
        actual = backend.KimiDSAAttention._forward_sparse_mla(
            attention, hidden, MagicMock(), query, latent, MagicMock(), None, None, enable_indexer_loss
        )
        self.assertIs(actual, sentinel.output)
        self.assertEqual(projection_grad_states, [enable_indexer_loss])
        self.assertEqual(topk.call_count, 2)
        self.assertEqual(sparse_attention.call_count, 2)
        self.assertEqual(self.torch.einsum.call_count, 3)
        if enable_indexer_loss:
            self.assertEqual(kl_loss.call_count, 2)
            self.assertEqual(attention.indexer_loss, 2.0)
            self.assertIs(kl_loss.call_args.args[8], sentinel.maximum)
            self.assertIs(kl_loss.call_args.args[9], sentinel.denominator)
        else:
            kl_loss.assert_not_called()
            self.assertIsNone(attention.indexer_loss)
        self.assertTrue(self.grad_enabled)

    def test_fused_selection_disables_gradients_and_keeps_attention_enabled(self):
        self._check_fused_selection(False)

    def test_a5_fused_kl_keeps_indexer_gradients_and_reuses_attention_statistics(self):
        self._check_fused_selection(True)

    def test_only_a5_training_enables_fused_indexer_kl(self):
        backend = self._load_attention()
        for device_type, device_name, training, grad_enabled, enabled in (
            ("npu", "Ascend950DT", True, True, True),
            ("npu", "Ascend910B", True, True, False),
            ("npu", "Ascend950DT", False, True, False),
            ("npu", "Ascend950DT", True, False, False),
            ("cpu", "", True, True, False),
        ):
            with self.subTest(
                device=device_type, device_name=device_name, training=training, grad_enabled=grad_enabled
            ):
                self.torch.accelerator.get_device_name.return_value = device_name
                attention = MagicMock(training=training, num_heads=96, q_head_dim=192)
                attention.indexer.implementation = "ascendc"
                attention.indexer.topk = 2048
                attention.kv_a_proj_with_mqa.return_value.split.return_value = (MagicMock(), MagicMock())
                hidden = MagicMock(shape=(1, 2165, 32))
                hidden.device.type = device_type
                with self.torch.set_grad_enabled(grad_enabled):
                    backend.KimiDSAAttention.forward(attention, hidden)
                self.assertIs(attention._forward_sparse_mla.call_args.args[-1], enabled)
                self.assertIsNone(attention.indexer_loss)

    def test_a5_eager_attention_computes_reference_kl(self):
        backend = self._load_attention()
        self.torch.accelerator.get_device_name.return_value = "Ascend950DT"
        self.torch.bool = bool
        self.torch.float32 = sentinel.float32
        self.torch.inf = float("inf")
        self.torch.eye = Mock(return_value=MagicMock())
        self.torch.argsort = Mock(return_value=MagicMock())
        self.torch.zeros_like = Mock(return_value=MagicMock())
        self.torch.matmul = Mock(return_value=MagicMock())
        self.torch.arange.return_value.__getitem__.return_value.__ge__.return_value = MagicMock()
        attention = MagicMock(
            training=True,
            num_heads=96,
            q_head_dim=192,
            kv_lora_rank=512,
            qk_rope_head_dim=64,
            qk_nope_head_dim=128,
            v_head_dim=128,
            scaling=192**-0.5,
            use_output_gate=False,
        )
        attention.indexer.implementation = "eager"
        attention.indexer.topk = 2048
        attention.config._attn_implementation = "eager"
        attention.kv_a_proj_with_mqa.return_value.split.return_value = (MagicMock(), MagicMock())
        attention.kv_b_proj.return_value.view.return_value.split.return_value = (MagicMock(), MagicMock())
        hidden = MagicMock(shape=(1, 652, 32))
        hidden.device.type = "npu"
        backend.KimiDSAAttention.forward(attention, hidden)
        attention._forward_sparse_mla.assert_not_called()
        attention.indexer.assert_called_once()
        self.assertIsNotNone(attention.indexer_loss)

    def _load_trainer(self):
        modules = {
            **self.modules,
            "fsdp_turbo.training.trainer": SimpleNamespace(BaseTrainer=object),
            "fsdp_turbo.fsdp_turbo": SimpleNamespace(FSDPTurbo=object),
            "fsdp_turbo.fsdp_turbo_config": SimpleNamespace(FSDPTurboConfig=object, load_config_from_yaml=Mock()),
            "fsdp_turbo.ops": SimpleNamespace(set_ops_backend_config=Mock()),
            "fsdp_turbo.utils.log": SimpleNamespace(print_rank=Mock()),
            "fsdp_turbo.utils.model": SimpleNamespace(
                convert_model_dtype=Mock(), set_attn_implementation=Mock(), set_num_hidden_layers=Mock()
            ),
        }
        return _load_module("_test_kimi_k31_pro_trainer", "examples/kimi_k31_pro/train.py", modules)

    def test_train_step_backpropagates_only_scaled_task_loss(self):
        trainer_module = self._load_trainer()
        task_loss = MagicMock()
        output = MagicMock(loss=task_loss)
        output.get.return_value = {}
        trainer = SimpleNamespace(
            model=Mock(return_value=output),
            config=SimpleNamespace(run=SimpleNamespace(gradient_accumulation_steps=4)),
        )
        loss, auxiliary = trainer_module.KimiK31ProTrainer.train_step(trainer, {"labels": sentinel.labels})
        trainer.model.assert_called_once_with(labels=sentinel.labels, use_cache=False)
        task_loss.__truediv__.assert_called_once_with(4)
        self.assertIs(loss, task_loss.__truediv__.return_value)
        loss.backward.assert_called_once_with()
        self.assertIsNone(auxiliary)
        self.torch.stack.assert_not_called()

    def test_train_step_preserves_adapter_kl_without_adding_it_twice(self):
        trainer_module = self._load_trainer()
        combined_loss = MagicMock()
        output = MagicMock(loss=combined_loss)
        output.get.return_value = {"dsa_loss": sentinel.kl_metric}
        trainer = SimpleNamespace(
            model=Mock(return_value=output),
            config=SimpleNamespace(run=SimpleNamespace(gradient_accumulation_steps=4)),
        )
        loss, auxiliary = trainer_module.KimiK31ProTrainer.train_step(trainer, {})
        combined_loss.__truediv__.assert_called_once_with(4)
        self.assertIs(loss, combined_loss.__truediv__.return_value)
        loss.backward.assert_called_once_with()
        self.assertIs(auxiliary, sentinel.kl_metric)
        self.torch.stack.assert_not_called()
        combined_loss.__add__.assert_not_called()

    def test_non_finite_task_loss_is_rejected_before_backward(self):
        trainer_module = self._load_trainer()
        task_loss = MagicMock()
        output = MagicMock(loss=task_loss)
        output.get.return_value = {}
        trainer = SimpleNamespace(
            model=Mock(return_value=output),
            config=SimpleNamespace(run=SimpleNamespace(gradient_accumulation_steps=1)),
        )
        self.torch.isfinite.return_value = False
        with self.assertRaises(FloatingPointError):
            trainer_module.KimiK31ProTrainer.train_step(trainer, {})
        task_loss.__truediv__.return_value.backward.assert_not_called()


if __name__ == "__main__":
    unittest.main()
