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

from __future__ import annotations

import json
import logging
import os
from contextlib import nullcontext
from datetime import datetime
from typing import TYPE_CHECKING

# DCP is an optional dependency, so its imports and Stateful implementation are
# defined conditionally below.
# pylint: disable=possibly-used-before-assignment,ungrouped-imports

import torch

from fsdp_turbo.training.dataset.length_balanced_sampler import LengthBalancedDistributedSampler
from fsdp_turbo.utils.log import print_rank

if TYPE_CHECKING:
    from torch.utils.data import DataLoader

    from fsdp_turbo.fsdp_turbo_config import DataConfig

logger = logging.getLogger(__name__)

# torch.distributed.checkpoint (DCP) — available in PyTorch >= 2.2.
try:
    import torch.distributed.checkpoint as dcp
    from torch.distributed.checkpoint.default_planner import DefaultLoadPlanner
    from torch.distributed.checkpoint.state_dict import (
        get_model_state_dict,
        get_state_dict,
        set_model_state_dict,
        set_state_dict,
        StateDictOptions,
    )
    from torch.distributed.checkpoint.stateful import Stateful

    _HAS_DCP = True
except ImportError:
    _HAS_DCP = False

# Prefix of optimizer-state keys in DCP's flattened state-dict namespace:
# {"app": {"optim": {"state": {<param fqn>: {...}}}}}. Keep in sync with the
# literals used in ``_save_dcp``/``_load_dcp`` and ``_AppState.state_dict``.
_OPTIM_STATE_KEY_PREFIX = "app.optim.state."
_LENGTH_BALANCED_SAMPLER_KEY = "app.length_balanced_sampler_fingerprint"


def _validate_optimizer_routing(saved_manifest, optimizer):
    if saved_manifest != getattr(optimizer, "routing_manifest", None):
        raise ValueError(
            "Checkpoint optimizer routing manifest differs from the current optimizer "
            "(or is missing on one side). Use load_optim=False to reset optimizer state."
        )


def dataset_fingerprint(data_cfg: DataConfig | None) -> str:
    """Identify the configured dataset source and batch size."""
    if data_cfg is None:
        return ""
    return f"{data_cfg.dataset_path}|{data_cfg.dataset_config}|{data_cfg.split}|{data_cfg.batch_size}"


def length_balanced_sampler_fingerprint(data_cfg: DataConfig | None, dataloader: DataLoader | None) -> str:
    """Identify the ordered data and settings for rank-local sample order.

    Return an empty string when the loader does not use length balancing.
    Raise ValueError if the active sampler lacks an ordered dataset digest.
    """
    sampler = getattr(dataloader, "sampler", None)
    if data_cfg is None or not isinstance(sampler, LengthBalancedDistributedSampler):
        return ""
    if not sampler.dataset_digest:
        raise ValueError("Length-balanced checkpointing requires an ordered dataset digest on the sampler.")
    return json.dumps(
        {
            "batch_size": sampler.batch_size,
            "dataset_digest": sampler.dataset_digest,
            "dataset_size": len(sampler.dataset),
            "num_replicas": sampler.num_replicas,
            "seed": sampler.seed,
            "shuffle": sampler.shuffle,
            "sample_length_column": data_cfg.sample_length_column,
            "max_seq_length": data_cfg.max_seq_length,
        },
        sort_keys=True,
    )


# ------------------------------------------------------------------
# Stateful wrappers for DCP
# ------------------------------------------------------------------

if _HAS_DCP:

    class _AppState(Stateful):
        """Stateful wrapper for model + optimizer + scheduler + metadata.

        DCP automatically calls ``state_dict`` on save and
        ``load_state_dict`` on load, so all application state is
        handled through this single object.
        """

        def __init__(
            self,
            model,
            optimizer,
            scheduler,
            global_step=0,
            data_cfg=None,
            dataloader=None,
            strict=True,
            consumed_samples=0,
            include_optim=True,
        ):
            self.model = model
            self.optimizer = optimizer
            self.scheduler = scheduler
            self.global_step = global_step
            self.data_cfg = data_cfg
            self.dataloader = dataloader
            self.strict = strict
            self.consumed_samples = consumed_samples
            self.include_optim = include_optim
            self.online_pack_fingerprint = None
            self.dataset_fingerprint = ""
            self.dataloader_state_dict = None

        def state_dict(self):
            result = {}

            # Model + optimizer via get_state_dict (handles FSDP FQNs
            # and sharded state dicts automatically).
            if self.model is not None:
                hook_name = "dcp_state_dict" if self.include_optim else "dcp_model_state_dict"
                custom_state_dict = getattr(self.optimizer, hook_name, None)
                if callable(custom_state_dict):
                    result.update(custom_state_dict(self.model))
                elif self.optimizer is None or not self.include_optim:
                    result["model"] = get_model_state_dict(self.model)
                elif getattr(self.optimizer, "_is_multi_optimizer", False):
                    # MultiOptimizer already emits a merged flattened optimizer
                    # state. Passing it back through get_state_dict would make DCP
                    # interpret that flattened mapping as a regular optimizer dict.
                    result["model"] = get_model_state_dict(self.model)
                    result["optim"] = self.optimizer.state_dict()
                else:
                    model_sd, optim_sd = get_state_dict(self.model, self.optimizer)
                    result["model"] = model_sd
                    result["optim"] = optim_sd

            if self.include_optim:
                routing_manifest = getattr(self.optimizer, "routing_manifest", None)
                if routing_manifest is not None:
                    result["optimizer_routing"] = routing_manifest

            # Scheduler (plain state dict).
            if self.scheduler is not None:
                result["scheduler"] = self.scheduler.state_dict()

            # Metadata.
            result["global_step"] = self.global_step
            result["consumed_samples"] = self.consumed_samples
            result["dataset_fingerprint"] = dataset_fingerprint(self.data_cfg)
            result["length_balanced_sampler_fingerprint"] = length_balanced_sampler_fingerprint(
                self.data_cfg, self.dataloader
            )
            result["online_pack_fingerprint"] = getattr(getattr(self.dataloader, "dataset", None), "fingerprint", None)

            if (
                self.dataloader is not None
                and hasattr(self.dataloader, "sampler")
                and hasattr(self.dataloader.sampler, "state_dict")
            ):
                sampler_state = self.dataloader.sampler.state_dict()
                result["dataloader_state_dict"] = {
                    k: v
                    for k, v in sampler_state.items()
                    if isinstance(v, (int, float, str, bool, list, dict, torch.Tensor))
                }

            return result

        def load_state_dict(self, state_dict):
            if self.include_optim and self.optimizer is not None:
                _validate_optimizer_routing(state_dict.get("optimizer_routing"), self.optimizer)
            # Model + optimizer via set_state_dict (applies in-place,
            # correctly handling FSDP sharded parameters).
            if self.model is not None:
                hook_name = "load_dcp_state_dict" if self.include_optim else "load_dcp_model_state_dict"
                custom_load_state_dict = getattr(self.optimizer, hook_name, None)
                if callable(custom_load_state_dict):
                    custom_load_state_dict(
                        state_dict,
                        self.model,
                        strict=self.strict,
                    )
                elif self.optimizer is None or not self.include_optim:
                    set_model_state_dict(
                        self.model,
                        model_state_dict=state_dict.get("model", {}),
                        options=StateDictOptions(strict=self.strict),
                    )
                elif getattr(self.optimizer, "_is_multi_optimizer", False):
                    set_model_state_dict(
                        self.model,
                        model_state_dict=state_dict.get("model", {}),
                        options=StateDictOptions(strict=self.strict),
                    )
                    self.optimizer.load_state_dict(state_dict.get("optim", {}))
                else:
                    set_state_dict(
                        self.model,
                        self.optimizer,
                        model_state_dict=state_dict.get("model", {}),
                        optim_state_dict=state_dict.get("optim", {}),
                        options=StateDictOptions(strict=self.strict),
                    )

            # Scheduler.
            if self.scheduler is not None and state_dict.get("scheduler"):
                self.scheduler.load_state_dict(state_dict["scheduler"])

            # Metadata.
            if "global_step" in state_dict:
                self.global_step = int(state_dict["global_step"])
            self.consumed_samples = int(state_dict.get("consumed_samples", 0))
            self.dataset_fingerprint = state_dict.get("dataset_fingerprint", "")
            self.length_balanced_sampler_fingerprint = state_dict.get("length_balanced_sampler_fingerprint", "")
            self.online_pack_fingerprint = state_dict.get("online_pack_fingerprint", None)
            self.dataloader_state_dict = state_dict.get("dataloader_state_dict", None)

    class _OptimStateTolerantLoadPlanner(DefaultLoadPlanner):
        """DCP load planner that tolerates missing lazy optimizer state and legacy sampler metadata.

        Optimizer state is created lazily, when a parameter receives its first
        gradient.  Parameters whose output never joins the differentiable path
        (e.g. the qwen4_exp QSA indexer, whose forward returns a discrete
        token-selection mask) finish a run with no optimizer state, so their
        ``step``/``exp_avg``/``exp_avg_sq`` keys are absent from the saved
        checkpoint.  The DCP load template, in contrast, pre-initializes state
        for *every* trainable parameter, so a strict resume would otherwise
        abort with ``Missing key in checkpoint state_dict:
        app.optim.state.<param>.step``.

        This planner drops such keys from the load plan: the affected
        parameters keep the fresh zero state produced by template generation
        (they are never updated anyway, since they receive no gradients).
        Older checkpoints may also omit the length-balanced sampler fingerprint.
        All other checkpoint keys are loaded strictly.
        """

        def __init__(self, optim_state_prefix: str = _OPTIM_STATE_KEY_PREFIX, **kwargs):
            super().__init__(**kwargs)
            self._optim_state_prefix = optim_state_prefix

        def create_local_plan(self):
            # Only meaningful for flattened keys ("a.b.c" strings); with
            # flatten_state_dict=False the keys are tuples and the default
            # strict behavior applies.
            if self.metadata is not None and self.flatten_state_dict:
                saved_keys = set(self.metadata.state_dict_metadata.keys())
                if _LENGTH_BALANCED_SAMPLER_KEY not in saved_keys:
                    self.state_dict.pop(_LENGTH_BALANCED_SAMPLER_KEY, None)
                tolerable = [
                    key for key in self.state_dict if key.startswith(self._optim_state_prefix) and key not in saved_keys
                ]
                for key in tolerable:
                    del self.state_dict[key]
                if tolerable:
                    print_rank(
                        logger.info,
                        f"DCP load: {len(tolerable)} optimizer-state keys absent from "
                        f"checkpoint (parameters that never received gradients, "
                        f"e.g. '{tolerable[0]}'); keeping fresh optimizer state for them",
                    )
            return super().create_local_plan()


class Checkpointer:
    """Checkpoint manager using ``torch.distributed.checkpoint`` for
    distributed saves/loads.

    All application state (model, optimizer, scheduler, global_step,
    dataset fingerprint, dataloader state) is wrapped in a single
    ``Stateful`` object so DCP handles it as one unit.

    Falls back to ``torch.save``/``torch.load`` on rank 0 only when
    DCP is not available (e.g. PyTorch < 2.2).
    """

    def __init__(self, output_dir: str, save_optim: bool = True, load_optim: bool = True):
        self.output_dir = output_dir
        self.save_optim = save_optim
        self.load_optim = load_optim

    # ------------------------------------------------------------------
    # Save
    # ------------------------------------------------------------------

    def save(
        self,
        model,
        optimizer,
        scheduler,
        global_step,
        data_cfg=None,
        dataloader=None,
        consumed_samples=0,
    ):
        """Save training checkpoint.

        When DCP is available, every rank participates in the save
        (each writes its own shard).  All state is wrapped in a
        ``Stateful`` object and saved in a single ``dcp.save`` call.

        When DCP is not available, falls back to rank-0-only
        ``torch.save``.
        """
        current_time = datetime.now().strftime("%Y%m%d-%H%M%S")
        ckpt_dir = os.path.join(self.output_dir, f"{current_time}-checkpoint-{global_step}")
        os.makedirs(ckpt_dir, exist_ok=True)

        if _HAS_DCP:
            self._save_dcp(
                ckpt_dir,
                model,
                optimizer,
                scheduler,
                global_step,
                data_cfg,
                dataloader,
                consumed_samples,
            )
        else:
            self._save_torch(
                ckpt_dir,
                model,
                optimizer,
                scheduler,
                global_step,
                data_cfg,
                dataloader,
                consumed_samples,
            )

    def _save_dcp(
        self,
        ckpt_dir,
        model,
        optimizer,
        scheduler,
        global_step,
        data_cfg,
        dataloader,
        consumed_samples=0,
    ):
        """Save using ``torch.distributed.checkpoint`` (all ranks)."""
        state_dict = {
            "app": _AppState(
                model,
                optimizer,
                scheduler,
                global_step,
                data_cfg,
                dataloader,
                consumed_samples=consumed_samples,
                include_optim=self.save_optim,
            )
        }
        materialize = None
        if self.save_optim:
            materialize = getattr(optimizer, "materialized_optimizer_state", None)
        with materialize() if callable(materialize) else nullcontext():
            dcp.save(state_dict, checkpoint_id=ckpt_dir)
        print_rank(logger.info, f"DCP checkpoint saved to {ckpt_dir}")

    def _save_torch(
        self,
        ckpt_dir,
        model,
        optimizer,
        scheduler,
        global_step,
        data_cfg,
        dataloader,
        consumed_samples=0,
    ):
        """Fallback save using ``torch.save`` (rank 0 only)."""
        if callable(getattr(optimizer, "dcp_state_dict", None)):
            raise RuntimeError(f"{type(optimizer).__name__} checkpoint save requires torch.distributed.checkpoint.")
        if torch.distributed.is_initialized() and torch.distributed.get_rank() != 0:
            return

        state = {"global_step": global_step}
        state["consumed_samples"] = consumed_samples
        state["dataset_fingerprint"] = dataset_fingerprint(data_cfg)
        state["length_balanced_sampler_fingerprint"] = length_balanced_sampler_fingerprint(data_cfg, dataloader)
        state["online_pack_fingerprint"] = getattr(getattr(dataloader, "dataset", None), "fingerprint", None)

        if dataloader is not None and hasattr(dataloader, "sampler") and hasattr(dataloader.sampler, "state_dict"):
            state["dataloader_state_dict"] = dataloader.sampler.state_dict()

        if model is not None:
            state["model_state_dict"] = model.state_dict()
        if optimizer is not None and self.save_optim:
            state["optimizer_state_dict"] = optimizer.state_dict()
            routing_manifest = getattr(optimizer, "routing_manifest", None)
            if routing_manifest is not None:
                state["optimizer_routing"] = routing_manifest
        if scheduler is not None:
            state["scheduler_state_dict"] = scheduler.state_dict()

        ckpt_path = os.path.join(ckpt_dir, "training_state.pt")
        torch.save(state, ckpt_path)
        print_rank(logger.info, f"Checkpoint saved to {ckpt_path}")

    # ------------------------------------------------------------------
    # Load
    # ------------------------------------------------------------------

    def load(self, checkpoint_path, model, optimizer, scheduler, strict: bool = True):
        """Load training checkpoint.

        When DCP is available, every rank participates in the load
        (each reads its own shard).  The ``_AppState`` wrapper's
        ``load_state_dict`` is called automatically by DCP, which
        applies model/optimizer/scheduler state via
        ``set_state_dict``.

        When DCP is not available, falls back to rank-0-only
        ``torch.load``.

        Args:
            checkpoint_path: Path to the checkpoint directory/file.
            model: Model to load state into.
            optimizer: Optimizer to load state into.
            scheduler: LR scheduler to load state into.
            strict: If True, ``model.load_state_dict`` requires exact
                key match.  If False, missing keys are ignored (useful
                when loading a checkpoint trained with a different
                model architecture or partial checkpoint).  Under
                strict mode, optimizer-state keys of parameters that
                never received gradients (and thus were never saved)
                are still tolerated: those parameters resume with
                fresh optimizer state.

        Returns:
            A dict with saved metadata (``global_step``,
            ``dataset_fingerprint``, ``dataloader_state_dict``, etc.)
            so the caller can decide whether to restore ``global_step``.
        """
        if not os.path.exists(checkpoint_path):
            raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")

        if _HAS_DCP:
            return self._load_dcp(checkpoint_path, model, optimizer, scheduler, strict=strict)
        else:
            return self._load_torch(checkpoint_path, model, optimizer, scheduler, strict=strict)

    def _load_dcp(self, checkpoint_path, model, optimizer, scheduler, strict: bool = True):
        """Load using ``torch.distributed.checkpoint`` (all ranks)."""
        if self.load_optim and optimizer is not None:
            # DCP writes into live tensors before Stateful.load_state_dict, so
            # reject incompatible routes before even materializing state.
            reader = dcp.FileSystemReader(checkpoint_path)
            saved_manifest = None
            if "app.optimizer_routing" in reader.read_metadata().state_dict_metadata:
                routing_state = {"app": {"optimizer_routing": ""}}
                dcp.load(routing_state, storage_reader=reader)
                saved_manifest = routing_state["app"]["optimizer_routing"]
            _validate_optimizer_routing(saved_manifest, optimizer)
        # DCP builds its load template from ``state_dict()``, so the template has
        # to mirror what will be restored: skipping optimizer state means the
        # template must omit it as well.
        app = _AppState(model, optimizer, scheduler, strict=strict, include_optim=self.load_optim)
        state_dict = {"app": app}
        if strict:
            # Tolerate optimizer-state keys of parameters that never received
            # gradients (they have no state in the checkpoint); everything
            # else (model/scheduler/metadata) stays strict.
            planner = _OptimStateTolerantLoadPlanner()
        else:
            # Non-strict load: skip any key missing from the checkpoint so
            # partial/different-architecture checkpoints can be loaded, as
            # documented for ``strict=False``.
            planner = DefaultLoadPlanner(allow_partial_load=True)
        materialize = None
        if self.load_optim:
            materialize = getattr(optimizer, "materialized_optimizer_state", None)
        with materialize() if callable(materialize) else nullcontext():
            dcp.load(state_dict, checkpoint_id=checkpoint_path, planner=planner)

        print_rank(logger.info, f"DCP checkpoint loaded from {checkpoint_path}")
        return {
            "global_step": app.global_step,
            "consumed_samples": app.consumed_samples,
            "dataset_fingerprint": app.dataset_fingerprint,
            "length_balanced_sampler_fingerprint": app.length_balanced_sampler_fingerprint,
            "online_pack_fingerprint": app.online_pack_fingerprint,
            "dataloader_state_dict": app.dataloader_state_dict,
        }

    def _load_torch(self, checkpoint_path, model, optimizer, scheduler, strict: bool = True):
        """Load a trusted, framework-produced checkpoint (rank 0 only)."""
        if callable(getattr(optimizer, "load_dcp_state_dict", None)):
            raise RuntimeError(f"{type(optimizer).__name__} checkpoint restore requires torch.distributed.checkpoint.")
        state = torch.load(checkpoint_path, map_location="cpu", weights_only=False)

        if self.load_optim and optimizer is not None:
            _validate_optimizer_routing(state.get("optimizer_routing"), optimizer)

        if model is not None and "model_state_dict" in state:
            model.load_state_dict(state["model_state_dict"], strict=strict)
        if optimizer is not None and "optimizer_state_dict" in state and self.load_optim:
            optimizer.load_state_dict(state["optimizer_state_dict"])
        if scheduler is not None and "scheduler_state_dict" in state:
            scheduler.load_state_dict(state["scheduler_state_dict"])

        print_rank(logger.info, f"Checkpoint loaded from {checkpoint_path}")

        return {
            "global_step": state.get("global_step", 0),
            "consumed_samples": state.get("consumed_samples", 0),
            "dataset_fingerprint": state.get("dataset_fingerprint", ""),
            "length_balanced_sampler_fingerprint": state.get("length_balanced_sampler_fingerprint", ""),
            "online_pack_fingerprint": state.get("online_pack_fingerprint", None),
            "dataloader_state_dict": state.get("dataloader_state_dict", None),
        }
