# Copyright (c) 2026, Huawei Technologies Co., Ltd. All rights reserved.
import unittest
from types import SimpleNamespace
from unittest import mock

import torch

from fsdp_turbo.distributed.context_parallel.kv_allgather.kv_allgather_context_parallel import (
    kv_allgather_context_parallelize_modules,
)
from fsdp_turbo.fsdp_turbo_config import CPPlanConfig, FSDPTurboConfig
from fsdp_turbo.training.trainer import BaseTrainer
from tests.unit_tests.fake_parallel_state import FakeParallelState


class TrainerContextParallelTests(unittest.TestCase):
    def _trainer(self, cp_size=2, vision_config=None, wrap_model=False, kvallgather_size=1, native=False):
        trainer = BaseTrainer()
        trainer.config = SimpleNamespace(distributed=SimpleNamespace(cp_plan=CPPlanConfig(kv_allgather_native=native)))
        model = SimpleNamespace(config=SimpleNamespace(vision_config=vision_config))
        if wrap_model:
            model = SimpleNamespace(config=SimpleNamespace(), model=model)
        trainer.model = SimpleNamespace(
            **vars(model),
            parallel_state=FakeParallelState(
                cp_size=cp_size,
                kvallgather_size=kvallgather_size,
                kvallgather_rank=1,
            ),
        )
        return trainer

    def test_kvallgather_batch_uses_the_balanced_split(self):
        trainer = self._trainer(cp_size=2, kvallgather_size=2, native=True)
        batch = {
            "input_ids": torch.arange(8).view(1, 8),
            "attention_mask": torch.ones(1, 8, dtype=torch.long),
            "labels": torch.arange(8).view(1, 8),
        }

        with mock.patch(
            "fsdp_turbo.distributed.parallel_state.get_parallel_state",
            return_value=trainer.model.parallel_state,
        ):
            output = trainer._split_batch_for_context_parallel(batch)

        # K=2 macro chunks of length 2, U=1: rank 1 owns macros [1, 2] (paired
        # with 2K-1-1=2), i.e. tokens [2, 3] then [4, 5].
        torch.testing.assert_close(output["input_ids"], torch.tensor([[2, 3, 4, 5]]))
        torch.testing.assert_close(output["position_ids"], torch.tensor([[2, 3, 4, 5]]))
        torch.testing.assert_close(output["labels"], batch["labels"])

    def test_model_hook_selects_native_but_keeps_contiguous_split(self):
        trainer = self._trainer(cp_size=2, kvallgather_size=2)
        group = object()
        set_group = mock.Mock()
        trainer.model.model = SimpleNamespace(set_context_parallel_group=set_group)
        self.assertIs(
            kv_allgather_context_parallelize_modules(trainer.model.model, group, trainer.config.distributed.cp_plan),
            trainer.model.model,
        )
        set_group.assert_called_once_with(group)
        batch = {"input_ids": torch.arange(8).view(1, 8)}

        with (
            mock.patch("fsdp_turbo.distributed.context_parallel.batch.dist.get_world_size", return_value=2),
            mock.patch("fsdp_turbo.distributed.context_parallel.batch.dist.get_rank", return_value=1),
        ):
            output = trainer._split_batch_for_context_parallel(batch)

        torch.testing.assert_close(output["input_ids"], torch.tensor([[4, 5, 6, 7]]))
        torch.testing.assert_close(output["position_ids"], torch.tensor([[4, 5, 6, 7]]))

    def test_vlm_batch_is_deferred_to_post_fusion(self):
        with_video = {"input_ids": torch.arange(4).view(1, 4), "pixel_values": torch.ones(1, 3, 2, 2)}
        text_only = {"input_ids": torch.arange(4).view(1, 4)}
        for wrap_model, batch in ((False, with_video), (False, text_only), (True, with_video)):
            with self.subTest(wrap_model=wrap_model, keys=sorted(batch)):
                trainer = self._trainer(vision_config=SimpleNamespace(), wrap_model=wrap_model)
                self.assertIs(trainer._split_batch_for_context_parallel(batch), batch)

    def test_disabled_cp_keeps_batch_unchanged(self):
        trainer = self._trainer(cp_size=1)
        batch = {"input_ids": torch.arange(4).view(1, 4)}

        self.assertIs(trainer._split_batch_for_context_parallel(batch), batch)

    @mock.patch("transformers.AutoProcessor.from_pretrained")
    def test_multimodal_trainer_builds_processor_and_passes_tokenizer(self, from_pretrained):
        processor = SimpleNamespace(tokenizer=object())
        from_pretrained.return_value = processor
        config = FSDPTurboConfig()
        config.data.is_multimodal = True
        config.model.tokenizer_name_or_path = "processor-source"

        trainer = BaseTrainer(config)
        tokenizer = trainer.build_tokenizer()

        self.assertIs(trainer.processor, processor)
        self.assertIs(tokenizer, processor.tokenizer)
        from_pretrained.assert_called_once_with("processor-source")


class TrainerResourceReleaseTests(unittest.TestCase):
    """The training loop has to give the model a chance to free device memory.

    A backend holding memory outside the caching allocator must release it while
    the process group is still up. MoonEP is the case that exists today: without
    this call ``npu_patch`` reports its symmetric buffer as leaked.
    """

    def test_model_resources_are_released_only_when_closable(self):
        cases = (
            ("closable", lambda released: SimpleNamespace(close=lambda: released.append("close")), ["close"]),
            ("without resources", lambda released: SimpleNamespace(), []),
            # ``close`` could be a submodule or a buffer on somebody's model.
            ("non-callable close", lambda released: SimpleNamespace(close=torch.zeros(1)), []),
        )
        for name, build_model, expected in cases:
            with self.subTest(case=name):
                trainer = BaseTrainer()
                released = []
                trainer.model = build_model(released)
                trainer._release_model_resources()
                self.assertEqual(released, expected)


if __name__ == "__main__":
    unittest.main()
