# Copyright (c) 2026, Huawei Technologies Co., Ltd. All rights reserved.
import sys
import types
import unittest
from unittest import mock

import torch
from torch.utils.data import Dataset

from fsdp_turbo.fsdp_turbo_config import DataConfig, FSDPTurboConfig
from fsdp_turbo.training.dataloader import (
    _MultimodalCollator,
    _process_multimodal_dataset,
    _process_text_dataset,
    build_dataloader,
)
from tests.unit_tests.fake_parallel_state import FakeParallelState


class _Dataset(Dataset):
    def __len__(self):
        return 8

    def __getitem__(self, index):
        return index


class _MappedDataset:
    def __init__(self, rows):
        self.rows = rows
        self.column_names = list(rows[0]) if rows else []

    def map(self, function, remove_columns=None, **_kwargs):
        return _MappedDataset([function(row) for row in self.rows])


class _Processor:
    image_token_id = 99

    def __init__(self):
        self.tokenizer = types.SimpleNamespace(pad_token_id=0, image_token_id=99)
        self.calls = []
        self.messages = []

    def apply_chat_template(self, messages, **_kwargs):
        self.messages = messages
        return "<image>answer"

    def __call__(self, **kwargs):
        self.calls.append(kwargs)
        return {"input_ids": torch.tensor([[99, 4, 0]])}


class _Image:
    def __enter__(self):
        return self

    def __exit__(self, *_args):
        return False

    def convert(self, _mode):
        return self


def _fake_pil_modules():
    image_module = types.ModuleType("PIL.Image")
    image_module.open = lambda _path: _Image()
    pil_module = types.ModuleType("PIL")
    pil_module.Image = image_module
    return mock.patch.dict(sys.modules, {"PIL": pil_module, "PIL.Image": image_module})


class DataloaderTests(unittest.TestCase):
    def test_text_dataset_masks_padding_without_masking_eos_or_input_ids(self):
        try:
            from datasets import Dataset as HFDataset
        except ModuleNotFoundError as error:
            if error.name != "datasets":
                raise
            self.skipTest("datasets is not installed")

        dataset = HFDataset.from_dict({"text": ["short", "full"]})

        def tokenize(texts, **_kwargs):
            self.assertEqual(texts, ["short", "full"])
            # Token 1 is both EOS and padding; attention_mask distinguishes them.
            return {
                "input_ids": [[4, 1, 1, 1], [4, 5, 6, 1]],
                "attention_mask": [[1, 1, 0, 0], [1, 1, 1, 1]],
            }

        result = _process_text_dataset(dataset, DataConfig(text_column="text", max_seq_length=4), tokenize)

        self.assertEqual(len(result), 2)
        torch.testing.assert_close(result[0]["input_ids"], torch.tensor([4, 1, 1, 1]))
        torch.testing.assert_close(result[0]["labels"], torch.tensor([4, 1, -100, -100]))
        torch.testing.assert_close(result[1]["labels"], torch.tensor([4, 5, 6, 1]))

    def test_packed_record_layout_comes_from_shared_data_config(self):
        processor = _Processor()
        dataset = _MappedDataset([{"documents": [{"dialogue": [], "pictures": []}]}])
        result = _process_multimodal_dataset(
            dataset,
            DataConfig(
                is_multimodal=True,
                image_column="pictures",
                conversation_column="dialogue",
                sfa_layout="BSND",
            ),
            processor,
        )
        self.assertEqual(result.rows[0]["sfa_layout"], "BSND")
        self.assertEqual(len(result.rows[0]["documents"]), 1)

    def test_multimodal_config_rejects_unknown_media_key(self):
        with self.assertRaisesRegex(ValueError, "data.media_key"):
            FSDPTurboConfig(data=DataConfig(is_multimodal=True, media_key="media"))

    def test_multimodal_dataset_uses_configured_columns_and_chat_template(self):
        processor = _Processor()
        dataset = _MappedDataset(
            [
                {
                    "pictures": ["image.jpg"],
                    "dialogue": '[{"role": "user", "content": "hello"}, {"role": "assistant", "content": "world"}]',
                    "unused": 1,
                }
            ]
        )

        output = _process_multimodal_dataset(
            dataset,
            DataConfig(is_multimodal=True, image_column="pictures", conversation_column="dialogue"),
            processor,
        )

        self.assertEqual(output.rows[0]["text"], "<image>answer")
        self.assertEqual(output.rows[0]["pictures"], ["image.jpg"])
        self.assertEqual(processor.messages[0]["content"][0], {"type": "image"})

    def test_multimodal_collator_wraps_images_for_the_configured_media_key(self):
        for media_key in (None, "medias"):
            with self.subTest(media_key=media_key):
                processor = _Processor()
                collator = (
                    _MultimodalCollator(processor, "pictures")
                    if media_key is None
                    else _MultimodalCollator(processor, "pictures", media_key=media_key)
                )
                with _fake_pil_modules():
                    batch = collator([{"text": "prompt", "pictures": ["image.jpg"]}])
                if media_key is None:
                    self.assertEqual(len(processor.calls[0]["images"]), 1)
                    torch.testing.assert_close(batch["labels"], torch.tensor([[-100, 4, -100]]))
                else:
                    self.assertEqual(processor.calls[0][media_key][0]["type"], "image")
                    self.assertIsInstance(processor.calls[0][media_key][0]["image"], _Image)

    def test_multimodal_dataloader_requires_processor(self):
        datasets_module = types.ModuleType("datasets")
        datasets_module.load_dataset = lambda *_args, **_kwargs: _MappedDataset([])
        with mock.patch.dict(sys.modules, {"datasets": datasets_module}):
            with self.assertRaisesRegex(ValueError, "processor"):
                build_dataloader(DataConfig(dataset_path="data.json", is_multimodal=True))

    @mock.patch("fsdp_turbo.training.dataloader.print_rank")
    @mock.patch(
        "fsdp_turbo.distributed.parallel_state.get_parallel_state",
        return_value=FakeParallelState(data_size=4, data_rank=2),
    )
    @mock.patch("torch.distributed.is_initialized", return_value=True)
    def test_sampler_uses_semantic_data_parallel_api(self, _initialized, _parallel_state, _print_rank):
        datasets_module = types.ModuleType("datasets")
        datasets_module.load_dataset = lambda *_args, **_kwargs: _Dataset()
        with mock.patch.dict(sys.modules, {"datasets": datasets_module}):
            dataloader = build_dataloader(DataConfig(dataset_path="synthetic", batch_size=1, shuffle=False))

        self.assertEqual(dataloader.sampler.num_replicas, 4)
        self.assertEqual(dataloader.sampler.rank, 2)


if __name__ == "__main__":
    unittest.main()
