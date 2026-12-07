# Copyright (c) 2026, Huawei Technologies Co., Ltd. All rights reserved.
"""GLM-5.2 (transformers ``glm_moe_dsa``) training example.

GLM-5.2 is a text MoE model combining:
  - MLA attention (compressed KV) with a DSA sparse-attention indexer and
    cross-layer top-k sharing (every layer is ``deepseek_sparse_attention``)
  - DeepSeek-style sigmoid-routing MoE (256 routed experts + 1 shared expert)

This example supports FSDP2 + expert parallelism (+ E-FSDP) + optional
Ulysses context parallelism + optional chunked LM loss (chunkloss) + fused
NPU kernels (sparse flash attention, lightning indexer and its KL loss,
grouped-matmul MoE, RMSNorm, interleaved RoPE).  All fused kernels fall back
to eager PyTorch on other devices.
"""

import argparse
import logging
import os

from dataclasses import asdict

import torch
from transformers import AutoConfig

from fsdp_turbo.fsdp_turbo import FSDPTurbo
from fsdp_turbo.fsdp_turbo_config import load_config_from_yaml
from fsdp_turbo.models.glm.glm52 import (
    Glm52ForCausalLM,
    pop_indexer_loss_mean,
    restore_glm52_fp32_modules,
)
from fsdp_turbo.ops import set_ops_backend_config
from fsdp_turbo.training.trainer import BaseTrainer
from fsdp_turbo.utils.log import print_rank
from fsdp_turbo.utils.model import convert_model_dtype, set_fused_overrides

logger = logging.getLogger(__name__)


def _has_checkpoint_files(model_path):
    """True if the model dir contains loadable weight shards (safetensors/bin)."""
    if not os.path.isdir(model_path):
        return False
    return any(name.endswith((".safetensors", ".bin")) for name in os.listdir(model_path))


def _overwrite_glm52_config(model_config, config):
    """Apply GLM-5.2-specific config overrides on the HuggingFace model_config.

    Fused-kernel and indexer knobs are model-specific and set directly on the
    HuggingFace config here — matching the convention used by the qwen3_8
    example. Chunk loss is read from the generic ``memory`` plan.
    """
    set_fused_overrides(model_config, config)
    model_config.ops = {name: value for name, value in asdict(config.ops).items() if value is not None}
    model_config.use_sparse_flash_attn = config.model.use_sparse_flash_attn
    model_config.indexer_loss_coeff = config.model.indexer_loss_coeff
    model_config.use_grouped_expert_matmul = getattr(config.model, "use_grouped_expert_matmul", False)
    model_config.enable_chunk_loss = config.memory.chunk_loss
    model_config.chunk_loss_size = config.memory.chunk_loss_size


class Glm52Trainer(BaseTrainer):
    def prepare_batch(self, batch):
        """Drop padding before the forward, then shard for CP.

        The sparse-flash-attention kernel has no padding-mask input: padded
        keys are selected by the indexer and still contribute to attention.
        Removing them makes the SFA path see exactly the same tokens as the
        eager path, so toggling the switch compares the same computation.
        Batches whose padding cannot be removed safely are passed through
        unchanged.
        """
        batch = self._move_batch_to_device(batch)
        batch = self._trim_padding(batch)
        return self._split_batch_for_context_parallel(batch)

    def _trim_padding(self, batch):
        mask = batch.get("attention_mask")
        if not isinstance(mask, torch.Tensor) or mask.dim() != 2 or mask.shape[-1] <= 1:
            return batch
        lengths = mask.sum(dim=-1)
        true_len = int(lengths.max().item())
        if true_len <= 0 or true_len >= mask.shape[-1]:
            return batch
        positions = torch.arange(mask.shape[-1], device=mask.device)
        # Right padding: real tokens occupy [0, L); keep that prefix.
        right_padded = positions.unsqueeze(0) < lengths.unsqueeze(1)
        # Left padding: real tokens occupy [S - L, S); keep that suffix only
        # when every row has the same real length (true for batch_size=1).
        left_padded = positions.unsqueeze(0) >= (mask.shape[-1] - lengths).unsqueeze(1)
        if torch.equal(mask.bool(), right_padded):
            start, end = 0, true_len
        elif torch.equal(mask.bool(), left_padded) and bool((lengths == true_len).all()):
            start, end = mask.shape[-1] - true_len, mask.shape[-1]
        else:
            return batch
        cp_pad_len = 0
        if self.config.distributed.kv_allgather_parallel_size > 1:
            multiple = (
                2 * self.config.distributed.kv_allgather_parallel_size * self.config.distributed.ulysses_parallel_size
            )
            rounded = min(mask.shape[-1], (true_len + multiple - 1) // multiple * multiple)
            if start == 0:
                # Right-padded input: extend into the existing right padding.
                end = rounded
            else:
                # Left-padded input: keep the exact real suffix and append the
                # rounding padding; sparse attention causally masks trailing pad
                # keys, whereas padding before the real tokens is attended.
                cp_pad_len = rounded - true_len
        trimmed = {}
        for key, value in batch.items():
            if (
                key in ("input_ids", "attention_mask", "labels", "position_ids")
                and isinstance(value, torch.Tensor)
                and value.dim() >= 1
                and value.shape[-1] == mask.shape[-1]
            ):
                original = value
                value = value[..., start:end]
                if cp_pad_len:
                    pad_shape = value.shape[:-1] + (cp_pad_len,)
                    if key == "input_ids":
                        pad = original[..., :cp_pad_len]
                    elif key == "attention_mask":
                        pad = torch.zeros(pad_shape, dtype=value.dtype, device=value.device)
                    elif key == "labels":
                        pad = torch.full(pad_shape, -100, dtype=value.dtype, device=value.device)
                    else:  # position_ids
                        last = value[..., -1:].expand(pad_shape[:-1] + (1,))
                        steps = torch.arange(1, cp_pad_len + 1, dtype=value.dtype, device=value.device)
                        pad = last + steps
                    value = torch.cat([value, pad], dim=-1)
                value = value.contiguous()
            trimmed[key] = value
        return trimmed

    def build_model(self):
        print_rank(logger.info, "> Building GLM-5.2 Model...")

        ops = {name: value for name, value in asdict(self.config.ops).items() if value is not None}
        if ops.get("lightning_indexer") == "eager":
            ops.setdefault("lightning_indexer_kl_loss", "eager")
        set_ops_backend_config(ops)

        model_config = AutoConfig.from_pretrained(self.config.model.model_name_or_path)
        model_config._attn_implementation = self.config.model.attn_implementation

        _overwrite_glm52_config(model_config, self.config)

        ep_size = self.config.distributed.expert_parallel_size
        if ep_size > 1 and model_config.n_routed_experts % ep_size != 0:
            raise ValueError(
                f"n_routed_experts={model_config.n_routed_experts} is not "
                f"divisible by distributed.expert_parallel_size={ep_size}."
            )

        init_weights = None
        if self.config.model.load_pretrained_weights:
            model_path = self.config.model.model_name_or_path
            if os.path.isdir(model_path) and not _has_checkpoint_files(model_path):
                raise ValueError(
                    f"model.load_pretrained_weights is enabled but {model_path} contains no "
                    "safetensors/bin weight shards."
                )
            model = Glm52ForCausalLM.from_pretrained(
                model_path,
                config=model_config,
                torch_dtype=self.config.model.torch_dtype,
                ignore_mismatched_sizes=True,
                low_cpu_mem_usage=True,
            )
        else:
            # Meta-device construction: no host memory is allocated; fully_shard
            # keeps the parameters on meta for deferred init and each rank
            # materializes only its own shard after the parallelism is applied.
            print_rank(logger.info, "> Building GLM-5.2 from config (meta-device random init)...")
            with torch.device("meta"):
                model = Glm52ForCausalLM._from_config(
                    model_config,
                    dtype=self.config.model.torch_dtype,
                )
            init_weights = model._init_weights

        convert_model_dtype(model, self.config.model.torch_dtype)
        # Undo the blanket cast for the fp32-strict router bias (the indexer
        # weight projection follows the model dtype).
        restore_glm52_fp32_modules(model)

        total_params = sum(parameter.numel() for parameter in model.parameters())
        print_rank(logger.info, f"> Total model parameters: {total_params / 1e9:.3f} B")
        print_rank(logger.info, f"> Model structure:\n{model}")

        print_rank(logger.info, "> Applying FSDPTurbo parallelism...")
        model = FSDPTurbo(self.config, model)

        if init_weights is not None:
            # Materialize the FSDP/EP-sharded parameters on the device mesh
            # (rank-local shards only), then initialize them in place.
            device = torch.accelerator.current_accelerator()
            model.to_empty(device=device)
            with torch.no_grad():
                model.apply(init_weights)

        print_rank(logger.info, "> Model built successfully")
        return model

    def train_step(self, batch):
        """Single training step, logging the DSA indexer loss alongside the main loss."""
        batch["use_cache"] = False
        outputs = self.model(**batch)
        loss = outputs.loss
        if loss is None:
            raise RuntimeError("Model did not return a loss. Make sure the batch contains labels.")
        indexer_loss = pop_indexer_loss_mean()
        if indexer_loss is not None:
            print_rank(logger.info, f"[indexer] mean KL loss={indexer_loss:.6f}")
        loss = loss / self.config.run.gradient_accumulation_steps
        loss.backward()
        aux_loss = outputs.aux_loss if hasattr(outputs, "aux_loss") else None
        return loss, aux_loss


def parse_args():
    parser = argparse.ArgumentParser(description="GLM-5.2 FSDP2 Training")
    parser.add_argument("--config", type=str, default="config.yaml", help="Path to YAML config file")
    return parser.parse_args()


def main():
    args = parse_args()

    config_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), args.config)
    config = load_config_from_yaml(config_path)

    trainer = Glm52Trainer(config=config)
    trainer.setup()
    trainer.train()


if __name__ == "__main__":
    main()
