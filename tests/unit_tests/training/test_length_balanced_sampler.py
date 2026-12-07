# Copyright (c) 2026, Huawei Technologies Co., Ltd. All rights reserved.

import hashlib
import json
import os
from contextlib import nullcontext
from unittest.mock import Mock

import pytest
import torch
from torch.utils.data import DataLoader, DistributedSampler

from fsdp_turbo.fsdp_turbo_config import DataConfig, FSDPTurboConfig, TrainRunConfig
from fsdp_turbo.training import checkpoint
from fsdp_turbo.training.dataloader import _ordered_dataset_digest, build_dataloader
from fsdp_turbo.training.dataset.length_balanced_sampler import LengthBalancedDistributedSampler
from fsdp_turbo.training.trainer import BaseTrainer
from tests.unit_tests.fake_parallel_state import FakeParallelState


def test_balances_skewed_rank_loads_without_changing_step_samples():
    lengths = [12, 1, 11, 2, 10, 3, 9, 4]
    batches = [
        list(
            LengthBalancedDistributedSampler(
                lengths, lengths.__getitem__, batch_size=4, num_replicas=2, rank=rank, shuffle=False
            )
        )
        for rank in range(2)
    ]
    assert sorted(batches[0] + batches[1]) == list(range(len(lengths)))
    assert [sum(lengths[index] for index in batch) for batch in batches] == [26, 26]


@pytest.mark.parametrize("size", [0, 1, 5, 17, 21])
def test_shuffle_and_tail_preserve_distributed_sampler_microbatches(size):
    sizes = [(index * 7) % 16 for index in range(size)]
    batch_size, replicas = 3, 4
    measurements = [Mock(side_effect=sizes.__getitem__) for _ in range(replicas)]
    normal = [DistributedSampler(sizes, num_replicas=replicas, rank=rank, seed=7) for rank in range(replicas)]
    balanced = [
        LengthBalancedDistributedSampler(
            sizes, measurements[rank], batch_size=batch_size, num_replicas=replicas, rank=rank, seed=7
        )
        for rank in range(replicas)
    ]
    for epoch in range(2):
        for sampler in normal + balanced:
            sampler.set_epoch(epoch)
        actual = [list(sampler) for sampler in balanced]
        baseline = [list(sampler) for sampler in normal]
        assert list(balanced[0]) == actual[0]
        for rank, sampler in enumerate(balanced):
            assert len(actual[rank]) == len(sampler) == len(baseline[rank])
            measured = [call.args[0] for call in measurements[rank].call_args_list]
            assert len(measured) == len(set(measured))
        for start in range(0, len(actual[0]), batch_size):
            actual_step = [indices[start : start + batch_size] for indices in actual]
            baseline_step = [indices[start : start + batch_size] for indices in baseline]
            assert sorted(sum(actual_step, [])) == sorted(sum(baseline_step, []))
            assert max(sum(sizes[index] for index in rank) for rank in actual_step) <= max(
                sum(sizes[index] for index in rank) for rank in baseline_step
            )


def test_keeps_baseline_when_greedy_is_worse():
    # Baseline sums are 8 and 9. Greedy would divide these into 10 and 7.
    lengths = [1, 3, 1, 3, 6, 3]
    sampler = LengthBalancedDistributedSampler(
        lengths, lengths.__getitem__, batch_size=3, num_replicas=2, rank=0, shuffle=False
    )
    assert list(sampler) == [0, 2, 4]


@pytest.mark.parametrize("length_column", [None, "token_count"])
def test_text_dataloader_balances_lengths_and_keeps_metadata_out_of_batches(monkeypatch, length_column):
    datasets = pytest.importorskip("datasets")
    lengths = [12, 1, 11, 2, 10, 3, 9, 4]
    source = datasets.Dataset.from_dict({"text": list(map(str, range(8))), "token_count": lengths})

    def tokenize(texts, **_kwargs):
        ids = [int(text) for text in texts]
        return {
            "input_ids": [[index + 1] * lengths[index] + [0] * (12 - lengths[index]) for index in ids],
            "attention_mask": [[1] * lengths[index] + [0] * (12 - lengths[index]) for index in ids],
        }

    monkeypatch.setattr("fsdp_turbo.training.dataloader._load_text_dataset", lambda config: source)
    monkeypatch.setattr("fsdp_turbo.training.dataloader.print_rank", Mock())
    data = DataConfig(
        dataset_path="test",
        batch_size=4,
        shuffle=False,
        balance_sample_lengths=True,
        max_seq_length=12,
        sample_length_column=length_column,
    )
    for rank in range(2):
        with monkeypatch.context() as patches:
            patches.setattr(torch.distributed, "is_initialized", lambda: True)
            patches.setattr(
                "fsdp_turbo.distributed.parallel_state.get_parallel_state",
                Mock(return_value=FakeParallelState(data_size=2, data_rank=rank)),
            )
            loader = build_dataloader(data, tokenizer=tokenize)
        (batch,) = loader
        assert batch["input_ids"].shape == (4, 12)
        assert batch["attention_mask"].sum().item() == 26
        assert "token_count" not in batch
        assert torch.equal(batch["labels"].eq(-100), batch["attention_mask"].eq(0))


def test_multimodal_jsonl_uses_precomputed_token_counts(monkeypatch, tmp_path):
    pytest.importorskip("datasets")
    lengths = [12, 1, 11, 2]
    path = tmp_path / "train.jsonl"
    rows = [
        {"messages": [{"role": "user", "content": str(index)}], "token_count": count}
        for index, count in enumerate(lengths)
    ]
    path.write_text("\n".join(json.dumps(row) for row in rows), encoding="utf-8")
    processor = Mock()
    processor.preserves_image_marker_positions = False
    processor.apply_chat_template.side_effect = lambda messages, **_kwargs: messages[0]["content"]
    monkeypatch.setattr(torch.distributed, "is_initialized", lambda: True)
    monkeypatch.setattr("fsdp_turbo.training.dataloader.print_rank", Mock())
    monkeypatch.setattr(
        "fsdp_turbo.distributed.parallel_state.get_parallel_state",
        lambda: FakeParallelState(data_size=2, data_rank=0),
    )
    data = DataConfig(
        dataset_path=str(path),
        batch_size=2,
        is_multimodal=True,
        shuffle=False,
        balance_sample_lengths=True,
        sample_length_column="token_count",
    )
    loader = build_dataloader(data, processor=processor)
    assert list(loader.sampler) == [0, 1]
    processor.apply_chat_template.assert_not_called()
    processor.measure_document.assert_not_called()
    assert loader.dataset[0]["text"] == "0"
    processor.apply_chat_template.assert_called_once()


def test_arrow_digest_follows_logical_row_order():
    datasets = pytest.importorskip("datasets")
    source = datasets.Dataset.from_dict({"sample_id": ["a", "b", "c"], "token_count": [5, 5, 7]})
    reordered = source.select([1, 0, 2])
    changed_lengths = datasets.Dataset.from_dict({"sample_id": ["a", "b", "c"], "token_count": [6, 5, 7]})
    assert _ordered_dataset_digest(source) != _ordered_dataset_digest(reordered)
    assert _ordered_dataset_digest(source) != _ordered_dataset_digest(changed_lengths)
    assert _ordered_dataset_digest(reordered) == _ordered_dataset_digest(reordered.flatten_indices())


@pytest.mark.parametrize(
    "data, message",
    [
        (DataConfig(balance_sample_lengths=True), "batch_size"),
        (DataConfig(balance_sample_lengths=True, batch_size=2.5), "batch_size"),
        (DataConfig(balance_sample_lengths=True, batch_size=2, sfa_layout="TND"), "unpacked"),
        (DataConfig(balance_sample_lengths=True, batch_size=2, sample_length_column="labels"), "separate"),
    ],
)
def test_invalid_balance_config(data, message):
    with pytest.raises(ValueError, match=message):
        FSDPTurboConfig(data=data)


def _resume_loader(data, *, replicas=2, seed=7):
    dataset = list(range(16))
    sampler = None
    if data.balance_sample_lengths:
        sampler = LengthBalancedDistributedSampler(
            dataset,
            dataset.__getitem__,
            batch_size=data.batch_size,
            num_replicas=replicas,
            rank=0,
            seed=seed,
            shuffle=data.shuffle,
            dataset_digest=hashlib.sha256(bytes(dataset)).hexdigest(),
        )
    return DataLoader(dataset, sampler=sampler, batch_size=data.batch_size)


@pytest.mark.parametrize("use_dcp", [True, False])
def test_checkpoint_round_trips_length_balanced_sampler_settings(tmp_path, monkeypatch, use_dcp):
    if use_dcp and not checkpoint._HAS_DCP:
        pytest.skip("DCP is not available")
    monkeypatch.setattr(checkpoint, "_HAS_DCP", use_dcp)
    data = DataConfig(dataset_path="train.jsonl", batch_size=4, balance_sample_lengths=True)
    trainer = BaseTrainer(FSDPTurboConfig(data=data))
    trainer.dataloader = _resume_loader(data)
    trainer._ckpt_manager = checkpoint.Checkpointer(str(tmp_path))
    trainer._ckpt_manager.save(None, None, None, 5, data_cfg=data, dataloader=trainer.dataloader, consumed_samples=20)
    checkpoint_dir = next(tmp_path.glob("*-checkpoint-5"))
    path = checkpoint_dir if use_dcp else checkpoint_dir / "training_state.pt"
    trainer._load_checkpoint(str(path))
    assert (trainer._global_step, trainer._consumed_samples) == (5, 20)


@pytest.mark.parametrize(
    "overrides,replicas,seed",
    [
        ({"balance_sample_lengths": False}, 2, 7),
        ({"batch_size": 8}, 2, 7),
        ({"sample_length_column": "cached_tokens"}, 2, 7),
        ({"shuffle": False}, 2, 7),
        ({}, 4, 7),
        ({}, 2, 9),
    ],
)
def test_resume_rejects_changed_length_balancer(overrides, replicas, seed):
    settings = dict(dataset_path="train.jsonl", batch_size=4, balance_sample_lengths=True)
    saved = DataConfig(**settings)
    trainer = BaseTrainer(FSDPTurboConfig(data=DataConfig(**(settings | overrides))))
    trainer.dataloader = _resume_loader(trainer.config.data, replicas=replicas, seed=seed)
    trainer._ckpt_manager = Mock()
    trainer._ckpt_manager.load.return_value = {
        "dataset_fingerprint": checkpoint.dataset_fingerprint(saved),
        "length_balanced_sampler_fingerprint": checkpoint.length_balanced_sampler_fingerprint(
            saved, _resume_loader(saved)
        ),
        "global_step": 5,
        "consumed_samples": 20,
    }
    with pytest.raises(ValueError, match="length-balanced sampler mismatch"):
        trainer._load_checkpoint("checkpoint")
    assert (trainer._global_step, trainer._consumed_samples) == (0, 0)


def test_legacy_dcp_checkpoint_loads_without_length_balancing(tmp_path):
    if not checkpoint._HAS_DCP:
        pytest.skip("DCP is not available")
    data = DataConfig(dataset_path="train.jsonl", batch_size=4)
    checkpoint.dcp.save(
        {
            "app": {
                "dataset_fingerprint": checkpoint.dataset_fingerprint(data),
                "online_pack_fingerprint": None,
                "global_step": 5,
                "consumed_samples": 20,
            },
        },
        checkpoint_id=tmp_path,
    )
    trainer = BaseTrainer(FSDPTurboConfig(data=data))
    trainer.dataloader = _resume_loader(data)
    trainer._ckpt_manager = checkpoint.Checkpointer(str(tmp_path))
    trainer._load_checkpoint(str(tmp_path))
    assert (trainer._global_step, trainer._consumed_samples) == (5, 20)

    balanced_data = DataConfig(dataset_path=data.dataset_path, batch_size=4, balance_sample_lengths=True)
    recovering = BaseTrainer(FSDPTurboConfig(data=balanced_data))
    recovering.dataloader = _resume_loader(balanced_data)
    recovering._ckpt_manager = trainer._ckpt_manager
    with pytest.raises(ValueError, match="length-balanced sampler mismatch"):
        recovering._load_checkpoint(str(tmp_path))


def _jsonl_resume_loader(data, rank, monkeypatch):
    processor = Mock(preserves_image_marker_positions=False)
    processor.apply_chat_template.side_effect = lambda messages, **_kwargs: messages[0]["content"]
    with monkeypatch.context() as patches:
        patches.setattr(torch.distributed, "is_initialized", lambda: True)
        patches.setattr("fsdp_turbo.training.dataloader.print_rank", Mock())
        patches.setattr(
            "fsdp_turbo.distributed.parallel_state.get_parallel_state",
            Mock(return_value=FakeParallelState(data_size=2, data_rank=rank)),
        )
        loader = build_dataloader(data, processor=processor)
    return DataLoader(
        loader.dataset,
        sampler=loader.sampler,
        batch_size=data.batch_size,
        collate_fn=lambda rows: [r["text"] for r in rows],
    )


@pytest.mark.parametrize("change", [None, "token_count", "row_order"])
def test_jsonl_checkpoint_validates_remaining_samples_on_each_rank(tmp_path, monkeypatch, change):
    pytest.importorskip("datasets")
    path = tmp_path / "training.jsonl"
    rows = [
        {"messages": [{"role": "user", "content": sample_id}], "token_count": length}
        for sample_id, length in zip("abcdefghi", [2, 2, 2, 2, 5, 5, 8, 7, 4])
    ]

    def write_rows():
        path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")

    write_rows()
    original_stat = path.stat()
    data = DataConfig(
        dataset_path=str(path),
        is_multimodal=True,
        batch_size=2,
        shuffle=True,
        balance_sample_lengths=True,
        sample_length_column="token_count",
    )
    loaders = [_jsonl_resume_loader(data, rank, monkeypatch) for rank in range(2)]
    uninterrupted = [list(loader) for loader in loaders]
    manager = checkpoint.Checkpointer(str(tmp_path))
    manager.save(None, None, None, 1, data_cfg=data, dataloader=loaders[0], consumed_samples=data.batch_size)
    directory = next(tmp_path.glob("*-checkpoint-1"))
    saved_path = str(directory if checkpoint._HAS_DCP else directory / "training_state.pt")

    if change == "token_count":
        rows[4]["token_count"] = 9
    elif change == "row_order":
        rows[4], rows[5] = rows[5], rows[4]
    if change:
        write_rows()
        assert path.stat().st_size == original_stat.st_size
        os.utime(path, ns=(original_stat.st_atime_ns, original_stat.st_mtime_ns))

    for rank, expected_batches in enumerate(uninterrupted):
        trainer = BaseTrainer(FSDPTurboConfig(data=data, run=TrainRunConfig(max_steps=len(expected_batches))))
        trainer.dataloader = _jsonl_resume_loader(data, rank, monkeypatch)
        trainer._ckpt_manager = manager
        if change:
            with pytest.raises(ValueError, match="length-balanced sampler mismatch"):
                trainer._load_checkpoint(saved_path)
            assert (trainer._global_step, trainer._consumed_samples) == (0, 0)
            continue

        trainer._prepare_training = trainer._load_checkpoint
        trainer._create_profiler = nullcontext
        trainer._create_memory_tracker = Mock()
        trainer._monitor = Mock()
        trainer.prepare_batch = lambda batch: batch
        trainer.train_step = Mock(return_value=(torch.tensor(0.0), None))
        trainer._on_optimizer_step = Mock()
        trainer._on_log_step = Mock()
        trainer._on_checkpoint_step = Mock()
        trainer.train(saved_path)
        assert [call.args[0] for call in trainer.train_step.call_args_list] == expected_batches[1:]


def test_balanced_sampler_resumes_using_local_sample_count(monkeypatch):
    dataset = list(range(5))
    sampler = LengthBalancedDistributedSampler(
        dataset, lambda index: index, batch_size=2, num_replicas=2, rank=0, seed=7
    )
    config = FSDPTurboConfig(
        data=DataConfig(batch_size=2, balance_sample_lengths=True),
        run=TrainRunConfig(num_train_epochs=2, max_steps=1),
    )
    trainer = BaseTrainer(config)
    trainer.dataloader = DataLoader(dataset, sampler=sampler, batch_size=2)
    trainer._consumed_samples = 5  # Three replica samples in epoch zero, two in epoch one.
    trainer._prepare_training = Mock()
    trainer._create_profiler = nullcontext
    trainer._create_memory_tracker = Mock()
    trainer._monitor = Mock()
    trainer.prepare_batch = lambda batch: batch
    trainer.train_step = Mock(return_value=(torch.tensor(0.0), None))
    trainer._on_optimizer_step = Mock()
    trainer._on_log_step = Mock()
    trainer._on_checkpoint_step = Mock()
    monkeypatch.setattr("fsdp_turbo.training.trainer.print_rank", Mock())

    sampler.set_epoch(1)
    expected_tail = list(sampler)[-1]
    trainer.train()

    trainer.train_step.assert_called_once()
    assert trainer.train_step.call_args.args[0].tolist() == [expected_tail]
    assert trainer._consumed_samples == 6
