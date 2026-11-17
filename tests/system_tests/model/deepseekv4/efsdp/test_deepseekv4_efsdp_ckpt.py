"""FSDPTurbo-only DCP save/load ST: EP>1, eFSDP>=1, edp>=1 (moonep or all2all).

Phases (env ``CKPT_PHASE``):
  baseline — train ``max_steps`` from scratch; record loss at final step.
  save     — train until ``save_max_steps`` (default 1); write DCP + ``last_ckpt.txt``.
  resume   — ``resume_from_checkpoint`` then train until ``max_steps``; record final loss.

Rank 0 writes ``metrics_{phase}.json`` under ``checkpoint.output_dir`` for ``compare_efsdp_ckpt.py``.
"""

from __future__ import annotations

import json
import logging
import os
import sys
from dataclasses import replace
from pathlib import Path
from typing import Any, Dict, List, Optional

import torch
import yaml

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = Path(os.environ.get("FSDP_TURBO_ROOT", SCRIPT_DIR.parents[4])).resolve()
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(SCRIPT_DIR.parent) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR.parent))

import modeling_deepseek_v4  # noqa: F401,E402

from fsdp_turbo.fsdp_turbo import FSDPTurbo  # noqa: E402
from fsdp_turbo.fsdp_turbo_config import FSDPTurboConfig, load_config_from_yaml  # noqa: E402
from fsdp_turbo.training.trainer import BaseTrainer  # noqa: E402
from fsdp_turbo.utils.log import print_rank, set_log_level  # noqa: E402

logger = logging.getLogger(__name__)
CONFIG_PATH = SCRIPT_DIR / "config_efsdp_ckpt.yaml"
CKPT_PHASE = os.environ.get("CKPT_PHASE", "baseline").strip().lower()
MAX_STEPS = int(os.environ.get("MAX_STEPS", "6"))
SAVE_MAX_STEPS = int(os.environ.get("SAVE_MAX_STEPS", os.environ.get("CKPT_SAVE_STEP", "3")))
EFSDP_SIZE = int(os.environ.get("EXPERT_FFULLY_SHARD_PARALLEL_SIZE", os.environ.get("EFSDP_SIZE", "4")))
EP_SIZE = int(os.environ.get("EXPERT_PARALLEL_SIZE", os.environ.get("EP_SIZE", "2")))
EDP_SIZE = int(os.environ.get("EXPERT_DATA_PARALLEL_SIZE", os.environ.get("EDP_SIZE", "0")))
EP_DISPATCHER = os.environ.get("EP_DISPATCHER", "moonep").strip().lower()
EXPERT_GRAD_CHECK = os.environ.get("EXPERT_GRAD_CHECK", "").strip().lower() in ("1", "true", "yes")
_USE_FUSED_ENV = os.environ.get("EFSDP_USE_FUSED_OPS", "").strip().lower()
USE_FUSED_OPS = _USE_FUSED_ENV in ("1", "true", "yes")


def _env_int(keys: tuple[str, ...], default: int = 0) -> int:
    for key in keys:
        raw = os.environ.get(key, "").strip()
        if raw:
            return int(raw)
    return default


MAX_SEQ_OVERRIDE = _env_int(("MAX_SEQ_LENGTH", "EFSDP_MAX_SEQ"))


def _use_fused_ops_for_dispatcher() -> bool:
    if EP_DISPATCHER == "all2all":
        return USE_FUSED_OPS or EFSDP_SIZE == 1
    return False


def _resolve_config_path(raw: str) -> str:
    path = Path(raw)
    if path.is_file():
        return str(path)
    alt = REPO_ROOT / raw
    if alt.is_file():
        return str(alt)
    return raw


def _load_config() -> FSDPTurboConfig:
    with open(CONFIG_PATH, encoding="utf-8") as f:
        raw = yaml.safe_load(f) or {}
    if "data" in raw and "dataset_path" in raw["data"]:
        raw["data"]["dataset_path"] = _resolve_config_path(str(raw["data"]["dataset_path"]))
    tok_env = os.environ.get("TOKENIZER_PATH")
    if tok_env:
        raw.setdefault("model", {})["tokenizer_name_or_path"] = tok_env
    elif "model" in raw and "tokenizer_name_or_path" in raw["model"]:
        raw["model"]["tokenizer_name_or_path"] = _resolve_config_path(str(raw["model"]["tokenizer_name_or_path"]))

    if "checkpoint" in raw and "output_dir" in raw["checkpoint"]:
        out = raw["checkpoint"]["output_dir"]
        if not Path(out).is_absolute():
            raw["checkpoint"]["output_dir"] = str((REPO_ROOT / out).resolve())
    ckpt_out = os.environ.get("CKPT_OUTPUT_DIR", "").strip()
    if ckpt_out:
        raw.setdefault("checkpoint", {})["output_dir"] = str(Path(ckpt_out).resolve())

    dist = raw.setdefault("distributed", {})
    dist["expert_parallel_size"] = EP_SIZE
    dist["expert_fully_shard_parallel_size"] = EFSDP_SIZE
    if EDP_SIZE > 0:
        dist["expert_data_parallel_size"] = EDP_SIZE
    ep = dist.setdefault("ep_plan", {})
    ep["dispatcher"] = EP_DISPATCHER
    ep["use_fused_ops"] = _use_fused_ops_for_dispatcher()
    if EFSDP_SIZE == 1:
        ep["apply_efsdp_modules"] = []
    if MAX_SEQ_OVERRIDE > 0:
        raw.setdefault("data", {})["max_seq_length"] = MAX_SEQ_OVERRIDE

    cfg_path = SCRIPT_DIR / "_config_efsdp_ckpt_resolved.yaml"
    with open(cfg_path, "w", encoding="utf-8") as f:
        yaml.safe_dump(raw, f)

    config = load_config_from_yaml(str(cfg_path))
    config.distributed.expert_parallel_size = EP_SIZE
    config.distributed.expert_fully_shard_parallel_size = EFSDP_SIZE
    if EDP_SIZE > 0:
        config.distributed.expert_data_parallel_size = EDP_SIZE
    config.distributed.ep_plan.dispatcher = EP_DISPATCHER
    config.distributed.ep_plan.use_fused_ops = _use_fused_ops_for_dispatcher()
    config = replace(config, checkpoint=replace(config.checkpoint, save_steps=SAVE_MAX_STEPS))

    if CKPT_PHASE == "save":
        run = replace(config.run, max_steps=SAVE_MAX_STEPS)
        config = replace(config, run=run)
    elif CKPT_PHASE in ("baseline", "resume"):
        run = replace(config.run, max_steps=MAX_STEPS)
        config = replace(config, run=run)

    resume = os.environ.get("CKPT_RESUME", "").strip()
    if CKPT_PHASE == "resume":
        if not resume:
            out_dir = Path(config.checkpoint.output_dir)
            marker = out_dir / "last_ckpt.txt"
            if marker.is_file():
                resume = marker.read_text(encoding="utf-8").strip()
        if not resume:
            raise RuntimeError("CKPT_PHASE=resume requires CKPT_RESUME or output/last_ckpt.txt from save phase")
        ckpt_cfg = replace(config.checkpoint, resume_from_checkpoint=resume)
        config = replace(config, checkpoint=ckpt_cfg)

    return config


def _find_latest_ckpt_dir(output_dir: Path, step: int) -> Optional[str]:
    if not output_dir.is_dir():
        return None
    all_ckpts: List[Path] = []
    for name in os.listdir(output_dir):
        if "-checkpoint-" not in name:
            continue
        full = output_dir / name
        if full.is_dir():
            all_ckpts.append(full)
    if not all_ckpts:
        return None
    tagged = [p for p in all_ckpts if p.name.endswith(f"-checkpoint-{step}")]
    pool = tagged if tagged else all_ckpts
    latest = max(pool, key=lambda p: p.stat().st_mtime)
    return str(latest)


def _write_metrics(output_dir: Path, payload: Dict[str, Any]) -> None:
    if not torch.distributed.is_initialized() or torch.distributed.get_rank() != 0:
        return
    output_dir.mkdir(parents=True, exist_ok=True)
    path = output_dir / f"metrics_{CKPT_PHASE}.json"
    with open(path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    print(f"CKPT_METRIC wrote {path}")


def _write_last_ckpt(output_dir: Path, ckpt_dir: str) -> None:
    if not torch.distributed.is_initialized() or torch.distributed.get_rank() != 0:
        return
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "last_ckpt.txt").write_text(ckpt_dir + "\n", encoding="utf-8")
    print(f"CKPT_METRIC last_ckpt={ckpt_dir}")


class DeepseekTinyCkptTrainer(BaseTrainer):
    """Tiny DeepSeek-V4 + FSDPTurbo Trainer for DCP smoke."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._last_step_loss: Optional[float] = None
        self._last_grad_norm: Optional[float] = None
        self.step_metrics: Dict[str, Dict[str, float]] = {}

    def build_model(self):
        from transformers.models.deepseek_v4 import DeepseekV4Config, DeepseekV4ForCausalLM

        tiny_cfg = SCRIPT_DIR / "models" / "deepseek4_tiny" / "config.json"
        with open(tiny_cfg, encoding="utf-8") as f:
            model_config = DeepseekV4Config(**json.load(f))

        with torch.device("meta"):
            hf_model = DeepseekV4ForCausalLM(model_config)

        for param in hf_model.parameters():
            param.data = param.data.to(self.config.model.torch_dtype)
        for buffer in hf_model.buffers():
            buffer.data = buffer.data.to(self.config.model.torch_dtype)

        init_weights = hf_model._init_weights
        wrapped = FSDPTurbo(self.config, hf_model)
        device = torch.accelerator.current_accelerator()
        wrapped.to_empty(device=device)
        with torch.no_grad():
            wrapped.apply(init_weights)
        return wrapped

    def build_dataloader(self):
        from torch.utils.data import DataLoader, Dataset
        from transformers import AutoTokenizer

        data_path = Path(_resolve_config_path(self.config.data.dataset_path))
        tokenizer_path = _resolve_config_path(self.config.model.tokenizer_name_or_path)
        tokenizer = AutoTokenizer.from_pretrained(tokenizer_path, use_fast=True, trust_remote_code=True)
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token
        pad_id = tokenizer.pad_token_id or 0
        max_len = self.config.data.max_seq_length

        lines = [json.loads(line) for line in data_path.read_text(encoding="utf-8").splitlines() if line.strip()]

        class _TinySet(Dataset):
            def __len__(self):
                return max(16, len(lines) * 8)

            def __getitem__(self, idx):
                text = lines[idx % len(lines)].get("text", "")
                enc = tokenizer(
                    text,
                    truncation=True,
                    max_length=max_len,
                    padding="max_length",
                    return_tensors="pt",
                )
                input_ids = enc["input_ids"].squeeze(0)
                labels = input_ids.clone()
                labels[labels == pad_id] = -100
                return {"input_ids": input_ids, "attention_mask": enc["attention_mask"].squeeze(0), "labels": labels}

        return DataLoader(
            _TinySet(),
            batch_size=self.config.data.batch_size,
            shuffle=False,
            num_workers=self.config.data.num_workers,
            pin_memory=self.config.data.pin_memory,
        )

    def build_scheduler(self):
        """ConstantLR (factor=1.0): LR unchanged; total_iters aligned with MAX_STEPS."""
        if self.optimizer is None:
            return None
        from fsdp_turbo.training.factories import SchedulerFactory

        sched_type = self.config.optimizer.lr_scheduler_type
        if sched_type == "ConstantLR":
            return SchedulerFactory.create(
                "ConstantLR",
                self.optimizer,
                factor=1.0,
                total_iters=MAX_STEPS,
            )
        return SchedulerFactory.create(
            sched_type,
            self.optimizer,
            T_max=MAX_STEPS,
            eta_min=self.config.optimizer.min_lr,
        )

    def train_step(self, batch):
        if isinstance(batch, dict):
            batch = dict(batch)
            batch["use_cache"] = False
        return super().train_step(batch)

    def _on_optimizer_step(self) -> float:
        # Same step-1 probe as the precision ST: MoonEP efsdp=1 grads must be
        # non-zero after to_empty, before the optimizer clears them.
        if EXPERT_GRAD_CHECK and EP_DISPATCHER == "moonep" and EFSDP_SIZE == 1 and self._global_step == 0:
            _check_expert_grad(self.model)
        return super()._on_optimizer_step()

    def _on_log_step(self, loss, grad_norm, aux_loss=None, indexer_kl=None):
        super()._on_log_step(loss, grad_norm, aux_loss=aux_loss, indexer_kl=indexer_kl)
        self._last_step_loss = float(loss.item())
        self._last_grad_norm = float(grad_norm)
        self.step_metrics[str(self._global_step)] = {
            "loss": self._last_step_loss,
            "grad_norm": self._last_grad_norm,
        }
        if torch.distributed.is_initialized() and torch.distributed.get_rank() == 0:
            print(
                f"CKPT_METRIC phase={CKPT_PHASE} global_step={self._global_step} "
                f"loss={self._last_step_loss:.17E} "
                f"grad_norm={self._last_grad_norm:.17E} "
                f"ep={EP_SIZE} efsdp={EFSDP_SIZE} edp={EDP_SIZE or 'auto'} "
                f"dispatcher={EP_DISPATCHER}",
                flush=True,
            )


def _check_expert_grad(model: torch.nn.Module) -> None:
    sq = 0.0
    for name, module in model.named_modules():
        if not name.endswith("mlp.experts") or not hasattr(module, "gate_up_proj"):
            continue
        grad = module.gate_up_proj.grad
        if grad is None:
            break
        if hasattr(grad, "to_local"):
            grad = grad.to_local()
        sq = float((grad.detach().float() ** 2).sum().item())
        break
    if torch.distributed.is_initialized():
        device = next(model.parameters()).device
        reduced = torch.tensor([sq], device=device)
        torch.distributed.all_reduce(reduced, op=torch.distributed.ReduceOp.MAX)
        sq = float(reduced.item())
    if not torch.distributed.is_initialized() or torch.distributed.get_rank() == 0:
        print(
            f"EXPERT_GRAD_PROBE case=moonep step=1 efsdp={EFSDP_SIZE} gate_up_grad_sqsum_max={sq:.6E} ok={sq > 0.0}",
            flush=True,
        )
    if sq <= 0.0:
        raise RuntimeError(
            "EXPERT_GRAD_CHECK failed: MoonEP efsdp=1 gate_up_proj gradient is all-zero (to_empty / VMM regression?)"
        )


def _expected_world_size() -> int:
    if EDP_SIZE > 0:
        return EP_SIZE * EFSDP_SIZE * EDP_SIZE
    ws = int(os.environ.get("WORLD_SIZE", "0"))
    if ws > 0 and ws % (EP_SIZE * EFSDP_SIZE) == 0:
        return ws
    return EP_SIZE * EFSDP_SIZE


def _world_size_ok() -> bool:
    if not torch.distributed.is_initialized():
        return True
    ws = torch.distributed.get_world_size()
    return ws == _expected_world_size()


def main() -> None:
    set_log_level("INFO")
    if EP_DISPATCHER == "moonep":
        try:
            import npu_patch  # noqa: F401
        except ImportError as exc:
            raise RuntimeError("EP_DISPATCHER=moonep requires npu_patch") from exc

    config = _load_config()
    trainer = DeepseekTinyCkptTrainer(config=config)
    trainer.setup()

    if not _world_size_ok():
        ws = torch.distributed.get_world_size()
        exp = _expected_world_size()
        if torch.distributed.get_rank() == 0:
            print(f"SKIP: world_size={ws} != expected={exp} (ep*efsdp*edp)")
        return

    from fsdp_turbo.distributed.parallel_state import get_parallel_state

    resolved_edp = get_parallel_state().expert_data_parallel_size

    out_dir = Path(config.checkpoint.output_dir)
    print_rank(logger.info, f"CKPT_PHASE={CKPT_PHASE} output_dir={out_dir}")

    trainer.train(resume_from_checkpoint=config.checkpoint.resume_from_checkpoint)

    payload = {
        "phase": CKPT_PHASE,
        "global_step": trainer._global_step,
        "final_loss": trainer._last_step_loss,
        "final_grad_norm": trainer._last_grad_norm,
        "ep_size": EP_SIZE,
        "efsdp_size": EFSDP_SIZE,
        "edp_size": resolved_edp,
        "dispatcher": EP_DISPATCHER,
        "resume_from": config.checkpoint.resume_from_checkpoint,
        "steps": trainer.step_metrics,
        "save_max_steps": SAVE_MAX_STEPS,
        "max_steps": MAX_STEPS,
    }
    _write_metrics(out_dir, payload)

    if CKPT_PHASE in ("save", "baseline"):
        ckpt = _find_latest_ckpt_dir(out_dir, SAVE_MAX_STEPS)
        if ckpt is None:
            if CKPT_PHASE == "save":
                raise RuntimeError(f"No DCP directory *-checkpoint-{SAVE_MAX_STEPS} under {out_dir}")
        else:
            _write_last_ckpt(out_dir, ckpt)


if __name__ == "__main__":
    main()
