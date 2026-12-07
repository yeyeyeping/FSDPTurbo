# Copyright 2025 Huawei Technologies Co., Ltd.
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

"""Dataloader creation utilities.

Builds a ``DataLoader`` from a ``DataConfig``, optionally tokenizing
the dataset with a HuggingFace tokenizer/processor and wrapping it with a
``DistributedSampler`` for multi-process training.

Supports both pure-text and multimodal (text+image) datasets. Multimodal
records use configurable image and conversation columns and are converted
through the processor's chat template before collation.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
from dataclasses import replace
from typing import TYPE_CHECKING, cast

import torch

from fsdp_turbo.distributed.context_parallel.kv_allgather.tnd import active_lcm
from fsdp_turbo.utils.log import print_rank

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping, MutableMapping, Sequence
    from typing import Literal, Protocol

    from datasets import Dataset
    from torch.utils.data import DataLoader
    from transformers import PreTrainedTokenizerBase

    from fsdp_turbo.fsdp_turbo_config import DataConfig

    class _MultimodalProcessor(Protocol):
        """Methods and tokenizer shared by the supported multimodal processors."""

        @property
        def tokenizer(self) -> PreTrainedTokenizerBase: ...

        def apply_chat_template(
            self, messages: list[dict[str, object]], /, *, tokenize: Literal[False], add_generation_prompt: bool
        ) -> str: ...

        def __call__(self, **kwargs: object) -> MutableMapping[str, torch.Tensor]: ...

    class _PackModelArgs(Protocol):
        @property
        def compress_ratios(self) -> Sequence[int]: ...

    class _OnlinePackProcessor(_MultimodalProcessor, Protocol):
        @property
        def model_args(self) -> _PackModelArgs: ...

        def measure_document(self, text: str, images: Sequence[object] | None, /) -> int: ...


logger = logging.getLogger(__name__)

# Model arguments that change a document's measured length; missing fields are skipped.
_PACK_MODEL_FIELDS = (
    "image_token_id",
    "vision_n_layers",
    "vision_patch_size",
    "vision_downsample_ratio",
    "vision_min_pixels",
    "vision_max_wh_ratio",
    "vision_max_n_token",
    "compress_ratios",
    "max_seq_len",
)


def build_dataloader(
    data_cfg: DataConfig | None,
    tokenizer: PreTrainedTokenizerBase | Callable[..., Mapping[str, list[list[int]]]] | None = None,
    processor: _MultimodalProcessor | None = None,
    *,
    cp_size: int = 1,
) -> DataLoader | None:
    """Build a DataLoader from a HuggingFace dataset.

    Args:
        data_cfg: A ``DataConfig`` dataclass instance, including optional
            length balancing across data replicas.
        tokenizer: An optional HuggingFace tokenizer. When provided,
            the dataset is tokenized and formatted for language modeling.
        processor: An optional multimodal processor. It formats conversations,
            loads image inputs, and creates batched model inputs. Online
            packing also requires document lengths and compression ratios.
        cp_size: Context-parallel degree the online pack plan is built for;
            ``data.pack_online`` requires ``cp_size >= 1``.

    Returns:
        A ``torch.utils.data.DataLoader``, or ``None`` if
        ``data_cfg.dataset_path`` is empty.
    """
    if data_cfg is None or not data_cfg.dataset_path:
        print_rank(logger.warning, "dataset_path is empty, skipping dataloader build.")
        return None

    try:
        from datasets import load_dataset
    except ImportError:
        raise ImportError("`datasets` library is required for build_dataloader. Install it with: pip install datasets")

    sampler_options = None
    if torch.distributed.is_initialized():
        from fsdp_turbo.distributed.parallel_state import get_parallel_state

        parallel_state = get_parallel_state()
        sampler_options = dict(
            num_replicas=parallel_state.get_data_group_size(),
            rank=parallel_state.get_data_rank(),
            shuffle=data_cfg.shuffle,
        )
    balance_samples = (
        data_cfg.balance_sample_lengths
        and data_cfg.batch_size > 1
        and sampler_options is not None
        and sampler_options["num_replicas"] > 1
    )
    length_column = data_cfg.sample_length_column

    print_rank(
        logger.info,
        f"> Building DataLoader for {data_cfg.dataset_path} {data_cfg.dataset_config} {data_cfg.split}",
    )
    if data_cfg.is_multimodal:
        if processor is None:
            raise ValueError("A processor is required when data.is_multimodal is enabled.")
        if _is_local_jsonl(data_cfg.dataset_path):
            raw_dataset = dataset = _LocalJsonlMultimodalDataset(
                data_cfg.dataset_path, data_cfg, processor, balance_samples=balance_samples
            )
        else:
            raw_dataset = load_dataset("json", data_files=data_cfg.dataset_path, split=data_cfg.split)
            dataset = _process_multimodal_dataset(raw_dataset, data_cfg, processor)
        collate_fn = _MultimodalCollator(
            processor,
            data_cfg.image_column,
            data_cfg.media_key,
            data_cfg=data_cfg,
        )
    else:
        raw_dataset = _load_text_dataset(data_cfg)
        dataset = _process_text_dataset(raw_dataset, data_cfg, tokenizer) if tokenizer is not None else raw_dataset
        collate_fn = None

    if data_cfg.pack_online:
        if cp_size < 1:
            raise ValueError(f"cp_size must be positive for data.pack_online; got {cp_size!r}.")
        from fsdp_turbo.training.dataset.online_pack import OnlinePackDataset
        from fsdp_turbo.training.dataset.packing import PackConfig

        source_dataset = dataset
        pack_processor = cast("_OnlinePackProcessor", processor)
        lcm = active_lcm(pack_processor.model_args.compress_ratios)
        pack_config = PackConfig(
            budget=data_cfg.max_seq_length,
            max_docs=data_cfg.max_documents_per_pack,
            min_units=cp_size,
            lcm=lcm,
            oversized_policy=data_cfg.pack_oversized_policy,
        )

        # Measuring the full length lets the plan account for how much it cuts.
        def measure(index: int) -> int:
            row = source_dataset[index]
            return pack_processor.measure_document(row["text"], row.get(data_cfg.image_column))

        dataset = OnlinePackDataset(
            source_dataset,
            measure,
            pack_config,
            fingerprint_context=_pack_fingerprint_context(data_cfg, source_dataset, pack_processor, tokenizer, cp_size),
        )

    length_dataset = dataset
    if data_cfg.balance_sample_lengths and not data_cfg.is_multimodal:
        if length_column is not None:
            length_dataset = dataset.select_columns([length_column])
            dataset = dataset.remove_columns(length_column)
        elif "attention_mask" in dataset.column_names:
            length_dataset = dataset.select_columns(["attention_mask"])

    sampler = None
    if sampler_options is not None:
        from torch.utils.data.distributed import DistributedSampler

        if balance_samples:
            from fsdp_turbo.training.dataset.length_balanced_sampler import LengthBalancedDistributedSampler

            if isinstance(length_dataset, _LocalJsonlMultimodalDataset) and length_dataset.sample_lengths is not None:
                measure_length = length_dataset.sample_lengths.__getitem__
            else:

                def measure_length(index: int) -> int:
                    return _measure_sample_length(length_dataset[index], data_cfg, processor)

            if isinstance(raw_dataset, _LocalJsonlMultimodalDataset):
                dataset_digest = raw_dataset.sample_digest
            elif _is_local_file(data_cfg.dataset_path):
                digest = hashlib.sha256()
                with open(data_cfg.dataset_path, "rb") as stream:
                    for block in iter(lambda: stream.read(1024 * 1024), b""):
                        digest.update(block)
                dataset_digest = digest.hexdigest()
            else:
                dataset_digest = _ordered_dataset_digest(raw_dataset)
            sampler = LengthBalancedDistributedSampler(
                dataset,
                measure_length,
                batch_size=data_cfg.batch_size,
                dataset_digest=dataset_digest,
                **sampler_options,
            )
        else:
            sampler = DistributedSampler(dataset, **sampler_options)
        shuffle = False
    else:
        shuffle = data_cfg.shuffle

    from torch.utils.data import DataLoader

    return DataLoader(
        dataset,
        batch_size=data_cfg.batch_size,
        shuffle=shuffle,
        sampler=sampler,
        num_workers=data_cfg.num_workers,
        pin_memory=data_cfg.pin_memory,
        collate_fn=collate_fn,
    )


def _pack_fingerprint_context(data_cfg, dataset, processor, tokenizer, cp_size: int) -> dict:
    """Build the five-field identity hashed into an online packing plan fingerprint.

    ``data_hash`` covers a local file's path, size, modification time and record
    count, or a hub dataset's path, config, split and record count: replacing or
    truncating the source invalidates the plan, while a content rewrite that
    keeps both size and modification time is not detected.

    Args:
        data_cfg: The ``DataConfig`` that selected the source.
        dataset: The rendered dataset the plan is built over.
        processor: The multimodal processor whose ``model_args`` affect length.
        tokenizer: The tokenizer used for rendering and measurement.
        cp_size: Context-parallel degree the plan is built for.

    Returns:
        Exactly ``data_hash``, ``tokenizer_id``, ``transformers_version``,
        ``model_fields`` and ``cp_size``.
    """
    import transformers

    path = data_cfg.dataset_path
    if _is_local_file(path):
        stat = os.stat(path)
        data_signature = f"{path}|{stat.st_size}|{stat.st_mtime_ns}|{len(dataset)}"
    else:
        data_signature = f"{path}|{data_cfg.dataset_config}|{data_cfg.split}|{len(dataset)}"
    model_args = processor.model_args
    return {
        "data_hash": hashlib.sha256(data_signature.encode("utf-8")).hexdigest(),
        "tokenizer_id": f"{type(tokenizer).__name__}:{getattr(tokenizer, 'name_or_path', '')}",
        "transformers_version": transformers.__version__,
        "model_fields": {name: getattr(model_args, name) for name in _PACK_MODEL_FIELDS if hasattr(model_args, name)},
        "cp_size": cp_size,
    }


def _is_local_file(dataset_path):
    """True when ``dataset_path`` points at a file on local disk."""
    return isinstance(dataset_path, (str, os.PathLike)) and os.path.isfile(dataset_path)


def _is_local_jsonl(dataset_path):
    return (
        isinstance(dataset_path, (str, os.PathLike))
        and os.path.isfile(dataset_path)
        and str(dataset_path).lower().endswith((".jsonl", ".jsonlines"))
    )


def _ordered_dataset_digest(dataset: Dataset) -> str:
    """Digest bounded Arrow batches in the dataset's logical row order."""
    import pyarrow as pa

    digest = hashlib.sha256(dataset.features.arrow_schema.remove_metadata().serialize())
    arrow_dataset = dataset.with_format("arrow")
    rows_per_batch = 1024
    for start in range(0, len(dataset), rows_per_batch):
        rows = arrow_dataset[start : start + rows_per_batch].combine_chunks().replace_schema_metadata(None)
        with pa.BufferOutputStream() as sink:
            with pa.ipc.new_stream(sink, rows.schema) as writer:
                writer.write_table(rows)
            digest.update(sink.getvalue())
    return digest.hexdigest()


_LOCAL_FILE_BUILDERS = {
    ".json": "json",
    ".jsonl": "json",
    ".jsonlines": "json",
    ".parquet": "parquet",
    ".csv": "csv",
    ".txt": "text",
}


def _measure_sample_length(sample, data_cfg, processor) -> int:
    column = data_cfg.sample_length_column
    if column is not None:
        length = sample.get(column)
        if length is None:
            raise ValueError(f"Missing token length in data.sample_length_column={column!r}.")
        return length.item() if isinstance(length, torch.Tensor) and length.ndim == 0 else length
    if data_cfg.is_multimodal:
        measure_document = getattr(processor, "measure_document", None)
        if callable(measure_document):
            return min(data_cfg.max_seq_length, measure_document(sample["text"], sample.get(data_cfg.image_column)))
        # Use the rendered prompt when the processor cannot cheaply count image tokens.
        return len(processor.tokenizer(sample["text"], padding=False, truncation=True)["input_ids"])
    if "attention_mask" in sample:
        return int(torch.as_tensor(sample["attention_mask"]).sum().item())
    if "input_ids" in sample:
        return len(sample["input_ids"])
    raise ValueError("Length balancing requires tokenized text or data.sample_length_column.")


def _load_text_dataset(data_cfg):
    """Load a text dataset from a local file, directory, or hub dataset name.

    ``load_dataset`` cannot infer a packaged builder from a bare local file
    path, so local files are routed through the builder matching their
    extension with explicit ``data_files``, the same style the multimodal
    branch uses. Directories and hub dataset names keep the plain call.
    """
    from datasets import load_dataset

    path = data_cfg.dataset_path
    if isinstance(path, (str, os.PathLike)) and os.path.isfile(path):
        suffix = os.path.splitext(str(path))[1].lower()
        if suffix not in _LOCAL_FILE_BUILDERS:
            raise ValueError(
                f"Unsupported local data file {str(path)!r}; expected one of: "
                + ", ".join(sorted(_LOCAL_FILE_BUILDERS))
            )
        if suffix == ".parquet":
            # The text path only reads ``text_column``. Selecting it up front
            # avoids materializing unrelated nested columns, which are large
            # and are not readable with every pyarrow build
            # ("Index not in dictionary bounds").
            columns = [data_cfg.text_column]
            if data_cfg.balance_sample_lengths and data_cfg.sample_length_column is not None:
                columns.append(data_cfg.sample_length_column)
            try:
                return load_dataset(
                    "parquet",
                    data_files=path,
                    split=data_cfg.split,
                    columns=columns,
                )
            except TypeError:
                # Older datasets releases do not expose ParquetConfig.columns.
                pass
        return load_dataset(_LOCAL_FILE_BUILDERS[suffix], data_files=path, split=data_cfg.split)
    return load_dataset(path, data_cfg.dataset_config, split=data_cfg.split)


class _LocalJsonlMultimodalDataset(torch.utils.data.Dataset):
    """Lazily read local JSONL without building a Hugging Face Arrow cache."""

    def __init__(self, path, data_cfg, processor, *, balance_samples: bool = False):
        self.path = os.fspath(path)
        self.data_cfg = data_cfg
        self.processor = processor
        self.offsets = [0]
        self.sample_lengths = [] if balance_samples and data_cfg.sample_length_column is not None else None
        digest = hashlib.sha256() if balance_samples else None
        with open(self.path, "rb") as stream:
            while line := stream.readline():
                if digest is not None:
                    digest.update(line)
                if self.sample_lengths is not None:
                    self.sample_lengths.append(_measure_sample_length(json.loads(line), data_cfg, processor))
                self.offsets.append(stream.tell())
        self.offsets.pop()
        self.sample_digest = digest.hexdigest() if digest is not None else None

    def __len__(self):
        return len(self.offsets)

    def __getitem__(self, index):
        with open(self.path, "rb") as stream:
            stream.seek(self.offsets[index])
            example = json.loads(stream.readline())
        return _process_multimodal_example(example, self.data_cfg, self.processor)


def _process_text_dataset(dataset, data_cfg, tokenizer):
    def tokenize_function(examples):
        return tokenizer(
            examples[data_cfg.text_column],
            truncation=True,
            max_length=data_cfg.max_seq_length,
            padding="max_length",
        )

    dataset = dataset.map(tokenize_function, batched=True)
    columns = ["input_ids", "attention_mask"]
    if data_cfg.balance_sample_lengths and data_cfg.sample_length_column is not None:
        columns.append(data_cfg.sample_length_column)
    dataset.set_format(type="torch", columns=columns)

    def add_labels(examples):
        examples["labels"] = examples["input_ids"].masked_fill(examples["attention_mask"] == 0, -100)
        return examples

    return dataset.map(add_labels)


def _process_multimodal_dataset(dataset, data_cfg, processor):
    def process_example(example):
        return _process_multimodal_example(example, data_cfg, processor)

    return dataset.map(process_example, remove_columns=dataset.column_names)


def _process_multimodal_example(example, data_cfg, processor):
    conversation_column = data_cfg.conversation_column
    image_column = data_cfg.image_column
    if example.get("documents"):
        if data_cfg.balance_sample_lengths:
            raise ValueError("data.balance_sample_lengths requires unpacked records.")
        if data_cfg.pack_online:
            raise ValueError("data.pack_online requires un-packed records; remove the existing documents column.")
        documents = []
        for document in example["documents"]:
            rendered = _render_multimodal_record(
                document.get(conversation_column, []),
                document.get(image_column, []),
                processor,
                image_column,
            )
            documents.append(rendered)
        return {
            "documents": documents,
            "sfa_layout": data_cfg.sfa_layout or "TND",
        }

    if data_cfg.sfa_layout == "TND" and not data_cfg.pack_online:
        raise ValueError("data.sfa_layout=TND requires packed records with documents.")

    result = _render_multimodal_record(
        example[conversation_column],
        example.get(image_column, None),
        processor,
        image_column,
    )
    if data_cfg.balance_sample_lengths and data_cfg.sample_length_column is not None:
        result[data_cfg.sample_length_column] = example.get(data_cfg.sample_length_column)
    return result


def _build_messages_with_image_markers(messages_raw, image_paths):
    """Preserve image-marker positions and validate their correspondence to images."""
    marker_count = sum(
        message.get("content", "").count("<image>") for message in messages_raw if message.get("role") == "user"
    )
    if marker_count and marker_count != len(image_paths):
        raise ValueError(f"Found {marker_count} <image> markers but received {len(image_paths)} images.")

    messages = []
    inserted_images = 0
    for message in messages_raw:
        role = message.get("role", "")
        content = message.get("content", "")
        if role == "user":
            if marker_count and "<image>" in content:
                parts = content.split("<image>")
                user_content = []
                for index, part in enumerate(parts):
                    if part:
                        user_content.append({"type": "text", "text": part})
                    if index < len(parts) - 1:
                        user_content.append({"type": "image"})
                        inserted_images += 1
                messages.append({"role": "user", "content": user_content})
            elif not marker_count and image_paths and not inserted_images:
                user_content = [{"type": "image"} for _ in image_paths]
                if content:
                    user_content.append({"type": "text", "text": content})
                messages.append({"role": "user", "content": user_content})
                inserted_images = len(image_paths)
            else:
                messages.append({"role": "user", "content": content})
        elif role == "assistant":
            messages.append({"role": "assistant", "content": content})

    if inserted_images != len(image_paths):
        raise ValueError(f"Rendered {inserted_images} image markers for {len(image_paths)} images.")
    return messages


def _render_multimodal_record(messages_raw, images_raw, processor, image_column):
    if isinstance(messages_raw, str):
        messages_raw = json.loads(messages_raw)

    if isinstance(images_raw, str):
        images_raw = json.loads(images_raw)

    image_paths = images_raw or []
    if getattr(processor, "preserves_image_marker_positions", False):
        messages = _build_messages_with_image_markers(messages_raw, image_paths)
    else:
        messages = []
        image_inserted = False
        for message in messages_raw:
            role = message.get("role", "")
            content = message.get("content", "")
            if role == "user":
                if image_paths and not image_inserted:
                    user_content = [{"type": "image"} for _ in image_paths]
                    text = content.replace("<image>", "").strip()
                    if text:
                        user_content.append({"type": "text", "text": text})
                    messages.append({"role": "user", "content": user_content})
                    image_inserted = True
                else:
                    messages.append({"role": "user", "content": content})
            elif role == "assistant":
                messages.append({"role": "assistant", "content": content})

    return {
        "text": processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=False),
        image_column: image_paths,
    }


class _MultimodalCollator:
    def __init__(self, processor, image_column, media_key="images", data_cfg=None, max_seq_length=None):
        self.processor = processor
        self.image_column = image_column
        self.media_key = media_key
        self.data_cfg = data_cfg
        self.max_seq_length = (
            max_seq_length if max_seq_length is not None else getattr(data_cfg, "max_seq_length", None)
        )

    def __call__(self, features):
        from PIL import Image

        if any(feature.get("documents") for feature in features):
            if len(features) != 1:
                raise ValueError("Packed multimodal records require data.batch_size=1.")
            layout = features[0].get("sfa_layout", "TND")
            if layout == "TND":
                return self._collate_tnd(features[0]["documents"], Image)
            if layout == "BSND":
                return self._collate_bsnd_documents(features[0]["documents"], Image)
            raise ValueError(f"Unsupported packed sfa_layout: {layout!r}")

        texts = [feature["text"] for feature in features]
        images = []
        for feature in features:
            for path in feature.get(self.image_column, []):
                with Image.open(path) as image:
                    images.append(image.convert("RGB"))

        # When a batch has no images, create a dummy image and append fake image
        # tokens so that every rank calls the vision encoder forward. Without this,
        # ranks with text-only samples skip self.visual(...) entirely, causing the
        # FSDP all-gather for the vision encoder to hang (HCCL timeout). The fake
        # span is delimited by vision_start_token_id; processors that do not expose
        # it cannot mask the span afterwards, so they keep the pre-existing
        # behavior of not appending anything.
        vision_start_token_id = getattr(self.processor.tokenizer, "vision_start_token_id", None)
        fake_image_appended = False
        if (
            not images
            and vision_start_token_id is not None
            and not getattr(self.processor, "supports_empty_image_batch", False)
        ):
            dummy_image = Image.new("RGB", (64, 64), (255, 255, 255))
            images = [dummy_image]
            fake_messages = [{"role": "user", "content": [{"type": "image"}]}]
            fake_text = self.processor.apply_chat_template(fake_messages, tokenize=False, add_generation_prompt=False)
            texts[0] = texts[0] + fake_text
            fake_image_appended = True

        processor_kwargs = {
            "text": texts,
            "padding": "longest",
            "truncation": True,
            "return_tensors": "pt",
        }
        if self.max_seq_length is not None and getattr(self.processor, "supports_image_safe_truncation", False):
            processor_kwargs["max_length"] = self.max_seq_length
        if images:
            if self.media_key == "medias":
                medias = [
                    image
                    if isinstance(image, dict) and image.get("type") == "image"
                    else {"type": "image", "image": image}
                    for image in images
                ]
                processor_kwargs["medias"] = medias
            else:
                processor_kwargs["images"] = images

        batch = self.processor(**processor_kwargs)
        labels = batch["input_ids"].clone()
        image_token_id = getattr(self.processor, "image_token_id", None)
        if image_token_id is None:
            image_token_id = getattr(self.processor.tokenizer, "image_token_id", None)
        if image_token_id is not None:
            labels[labels == image_token_id] = -100
        pad_token_id = getattr(self.processor.tokenizer, "pad_token_id", None)
        if pad_token_id is not None:
            labels[labels == pad_token_id] = -100
        media_token_id = getattr(self.processor.tokenizer, "media_placehodler_token_id", None)
        if media_token_id is not None:
            labels[labels == media_token_id] = -100

        # Mask the fake image tokens appended to the first sample so they do not
        # affect attention or loss. The original text had no vision tokens, so the
        # first vision_start_token_id marks the beginning of the fake text.
        if fake_image_appended:
            vs_positions = (batch["input_ids"][0] == vision_start_token_id).nonzero(as_tuple=True)[0]
            if len(vs_positions) > 0:
                fake_start = vs_positions[0].item()
                batch["attention_mask"][0, fake_start:] = 0
                labels[0, fake_start:] = -100

        batch["labels"] = labels
        return batch

    def _process_packed_documents(self, documents, image_module):
        if not documents:
            raise ValueError("Packed training requires at least one document.")
        max_seq_length = getattr(
            self.data_cfg,
            "max_seq_length",
            getattr(getattr(self.processor, "model_args", None), "max_seq_len", 4096),
        )
        parts = []
        compression_alignment = active_lcm(
            getattr(
                getattr(self.processor, "model_args", None),
                "compress_ratios",
                (1,),
            )
        )
        pack_online = getattr(self.data_cfg, "pack_online", False)
        truncate_policy = getattr(self.data_cfg, "pack_oversized_policy", "error") == "truncate"
        # Offline packed records keep the historical truncation behaviour; the
        # online truncate policy cuts to the lcm-floored budget the pack plan
        # clamps to, so the plan length and the packed length agree.
        truncation = not pack_online or truncate_policy
        truncation_budget = (
            max_seq_length if not pack_online else max_seq_length - max_seq_length % compression_alignment
        )
        for document in documents:
            images = []
            for path in document.get(self.image_column, []):
                with image_module.open(path) as image:
                    images.append(image.convert("RGB"))
            part = self.processor(
                text=[document["text"]],
                images=images,
                padding="longest",
                truncation=truncation,
                max_length=truncation_budget if truncation else max_seq_length,
                return_tensors="pt",
            )
            pad_length = (-part["input_ids"].shape[1]) % compression_alignment
            if pad_length:
                pad_token_id = getattr(self.processor.tokenizer, "pad_token_id", 0)
                part["input_ids"] = torch.nn.functional.pad(part["input_ids"], (0, pad_length), value=pad_token_id or 0)
                part["attention_mask"] = torch.nn.functional.pad(part["attention_mask"], (0, pad_length), value=0)
                part["token_types"] = torch.nn.functional.pad(part["token_types"], (0, pad_length), value=-1)
            parts.append(part)

        lengths = [part["input_ids"].shape[1] for part in parts]
        packed_total_tokens = sum(lengths)
        if packed_total_tokens > max_seq_length:
            raise ValueError(
                "Packed record exceeds data.max_seq_length after multimodal "
                f"expansion/alignment: document_lengths={lengths}, "
                f"packed_total_tokens={packed_total_tokens}, "
                f"max_seq_length={max_seq_length}. Repack the source data."
            )
        return parts, lengths, packed_total_tokens

    def _collate_bsnd_documents(self, documents, image_module):
        parts, lengths, _ = self._process_packed_documents(documents, image_module)
        padded_length = max(lengths)
        pad_token_id = getattr(self.processor.tokenizer, "pad_token_id", None)
        if pad_token_id is None:
            pad_token_id = getattr(self.processor.tokenizer, "eos_token_id", None)
        if pad_token_id is None:
            raise ValueError("BSND packing requires a pad or EOS token ID.")

        def stack_padded(name, value):
            return torch.cat(
                [
                    torch.nn.functional.pad(part[name], (0, padded_length - length), value=value)
                    for part, length in zip(parts, lengths)
                ],
                dim=0,
            )

        input_ids = stack_padded("input_ids", pad_token_id)
        attention_mask = stack_padded("attention_mask", 0)
        token_types = stack_padded("token_types", -1)
        labels = input_ids.clone()
        labels[token_types >= 0] = -100
        labels[~attention_mask.bool()] = -100
        labels[labels == pad_token_id] = -100
        return {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "token_types": token_types,
            "images": [part.get("images", [None])[0] for part in parts],
            "labels": labels,
            "sfa_layout": "BSND",
        }

    def _collate_tnd(self, documents, image_module):
        parts, lengths, _ = self._process_packed_documents(documents, image_module)
        actual_seq_len = torch.tensor(lengths, dtype=torch.int32).cumsum(0)
        input_ids = torch.cat([part["input_ids"] for part in parts], dim=1)
        attention_mask = torch.cat([part["attention_mask"] for part in parts], dim=1)
        token_types = torch.cat([part["token_types"] for part in parts], dim=1)

        packed_images = []
        offset = 0
        for part, length in zip(parts, lengths):
            for image in (part.get("images") or [None])[0] or ():
                packed_images.append(replace(image, start=image.start + offset))
            offset += length

        labels = input_ids.clone()
        labels[token_types >= 0] = -100
        pad_token_id = getattr(self.processor.tokenizer, "pad_token_id", None)
        if pad_token_id is not None:
            labels[labels == pad_token_id] = -100

        position_ids = torch.cat([torch.arange(length, dtype=torch.long) for length in lengths]).unsqueeze(0)

        return {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "token_types": token_types,
            "images": [packed_images or None],
            "labels": labels,
            "position_ids": position_ids,
            "sfa_layout": "TND",
            "actual_seq_len": actual_seq_len,
        }
