"""CPU end-to-end tests for ``data.pack_online``: plan, serve, guards, truncate.

Per-policy parity, header-only image counting and checkpoint-resume corner cases
live on the ``tnd-cp-merged`` branch under
``agent-workspace/dsv4-tnd-cp/50-verify/unit_tests/``.
"""

# pylint: disable=redefined-outer-name

from __future__ import annotations

import json
import sys
import types
from types import SimpleNamespace

import pytest

from fsdp_turbo.fsdp_turbo_config import DataConfig
from fsdp_turbo.training.dataloader import _pack_fingerprint_context, build_dataloader
from fsdp_turbo.training.dataset.online_pack import OnlinePackDataset
from fsdp_turbo.training.dataset.packing import PackConfig, PackingError


@pytest.fixture
def datasets_module(monkeypatch):
    """Satisfy build_dataloader's import; local JSONL never calls load_dataset."""
    module = types.ModuleType("datasets")
    module.load_dataset = lambda *_args, **_kwargs: None
    monkeypatch.setitem(sys.modules, "datasets", module)
    return module


class _ToyProcessor:
    """Renders one user turn and measures by a per-prompt length table."""

    preserves_image_marker_positions = True

    def __init__(self, lengths):
        self.lengths = lengths
        self.measure_calls = []
        self.model_args = SimpleNamespace(image_token_id=99, compress_ratios=(2,))

    def apply_chat_template(self, messages, **_kwargs):
        return f"prompt:{messages[0]['content']}"

    def measure_document(self, text, images=None):
        del images
        self.measure_calls.append(text)
        return self.lengths[text]


def write_jsonl(path, prompts):
    rows = [{"messages": [{"role": "user", "content": prompt}]} for prompt in prompts]
    path.write_text("\n".join(json.dumps(row) for row in rows) + "\n", encoding="utf-8")
    return path


def make_config(path, max_seq_length=10, oversized_policy="error"):
    return DataConfig(
        dataset_path=str(path),
        is_multimodal=True,
        sfa_layout="TND",
        pack_online=True,
        max_seq_length=max_seq_length,
        pack_oversized_policy=oversized_policy,
        shuffle=False,
    )


FINGERPRINT_CONTEXT = {
    "data_hash": "x",
    "tokenizer_id": "t",
    "transformers_version": "v",
    "model_fields": {},
    "cp_size": 1,
}


def test_build_dataloader_serves_the_plan_as_tnd_rows(tmp_path, datasets_module):
    path = write_jsonl(tmp_path / "data.jsonl", ["a", "b", "c"])
    processor = _ToyProcessor({"prompt:a": 4, "prompt:b": 4, "prompt:c": 6})

    dataset = build_dataloader(make_config(path), processor=processor).dataset

    assert isinstance(dataset, OnlinePackDataset)
    assert len(dataset) == 2  # packs (a, b) and (c), not documents
    assert dataset.plan == ((0, 1), (2,))
    first = dataset[0]
    assert set(first) == {"documents", "sfa_layout"}
    assert first["sfa_layout"] == "TND"
    assert [document["text"] for document in first["documents"]] == ["prompt:a", "prompt:b"]
    # build_pack_plan measures every source row exactly once, in source order.
    assert processor.measure_calls == ["prompt:a", "prompt:b", "prompt:c"]
    assert dataset.fingerprint.startswith("v6-plan:")

    # The plan fingerprints exactly the five identity fields the resume check compares.
    context = _pack_fingerprint_context(
        make_config(path), [{"text": "a"}, {"text": "b"}], processor, SimpleNamespace(name_or_path="toy"), 2
    )
    assert set(context) == {"data_hash", "tokenizer_id", "transformers_version", "model_fields", "cp_size"}
    assert context["cp_size"] == 2


def test_transform_renders_served_documents_without_changing_the_plan():
    records = [{"messages": [{"role": "user", "content": text}]} for text in ("a", "b", "c")]
    lengths = {"a": 4, "b": 4, "c": 6}

    def measure(index):
        return lengths[records[index]["messages"][0]["content"]]

    def render(record):
        return {"text": record["messages"][0]["content"], "images": []}

    plain = OnlinePackDataset(records, measure, PackConfig(budget=10), fingerprint_context=FINGERPRINT_CONTEXT)
    rendered = OnlinePackDataset(
        records, measure, PackConfig(budget=10), fingerprint_context=FINGERPRINT_CONTEXT, transform=render
    )

    # The transform only shapes what is served: plan and fingerprint ignore it.
    assert rendered.plan == plain.plan == ((0, 1), (2,))
    assert rendered.fingerprint == plain.fingerprint
    assert plain[0]["documents"] == records[:2]
    assert rendered[0]["documents"] == [{"text": "a", "images": []}, {"text": "b", "images": []}]


def test_pack_online_startup_guards(tmp_path, datasets_module):
    # A pack below the CP degree is rejected at construction with its location.
    path = write_jsonl(tmp_path / "short.jsonl", ["a", "b"])
    with pytest.raises(PackingError, match="min_units 2"):
        build_dataloader(make_config(path), processor=_ToyProcessor({"prompt:a": 10, "prompt:b": 2}), cp_size=2)

    # Records that are already packed cannot go through the online planner.
    path = tmp_path / "packed.jsonl"
    path.write_text(json.dumps({"documents": [{"messages": []}]}) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="un-packed records"):
        build_dataloader(make_config(path), processor=_ToyProcessor({}))

    # A source that changes size while planning is rejected (filter/select after the plan).
    class _ShrinkingSource:
        def __init__(self, rows):
            self.rows = rows
            self.length_calls = 0

        def __len__(self):
            self.length_calls += 1
            return len(self.rows) - (self.length_calls > 1)

        def __getitem__(self, index):
            return self.rows[index]

    with pytest.raises(PackingError, match="source changed size"):
        OnlinePackDataset(
            _ShrinkingSource([{"id": 0}, {"id": 1}]),
            lambda index: 4,
            PackConfig(budget=100),
            fingerprint_context=FINGERPRINT_CONTEXT,
        )


def test_truncate_policy_keeps_oversized_documents_and_cuts_to_the_plan_budget(tmp_path, datasets_module):
    path = write_jsonl(tmp_path / "data.jsonl", ["a", "b"])
    processor = _ToyProcessor({"prompt:a": 40, "prompt:b": 4})

    dataset = build_dataloader(make_config(path, oversized_policy="truncate"), processor=processor).dataset

    assert dataset.stats["truncated_oversized_count"] == 1
    assert dataset.stats["truncated_oversized_documents"] == ((0, 40),)
    assert len(dataset) == 2
    assert [document["text"] for document in dataset[0]["documents"]] == ["prompt:a"]
