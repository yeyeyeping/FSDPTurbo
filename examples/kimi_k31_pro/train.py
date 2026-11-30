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

import argparse
import logging
from pathlib import Path
from typing import TYPE_CHECKING

import torch

from fsdp_turbo.fsdp_turbo import FSDPTurbo
from fsdp_turbo.fsdp_turbo_config import FSDPTurboConfig, load_config_from_yaml
from fsdp_turbo.ops import set_ops_backend_config
from fsdp_turbo.training.trainer import BaseTrainer
from fsdp_turbo.utils.log import print_rank
from fsdp_turbo.utils.model import convert_model_dtype, set_attn_implementation, set_num_hidden_layers

if TYPE_CHECKING:
    from torch.optim.lr_scheduler import LRScheduler
    from torch.utils.data import DataLoader
    from transformers import PreTrainedTokenizerBase

logger = logging.getLogger(__name__)


class KimiK31ProTrainer(BaseTrainer):
    """Build the local Kimi K3.1 Pro adapter and reuse FSDPTurbo's training lifecycle."""

    def __init__(self, config: FSDPTurboConfig, num_hidden_layers: int | None = None) -> None:
        super().__init__(config)
        self.num_hidden_layers = num_hidden_layers
        if any(
            getattr(config.distributed, name) != 1
            for name in (
                "ulysses_parallel_size",
                "kcp_parallel_size",
                "kda_p2p_parallel_size",
                "kv_allgather_parallel_size",
            )
        ):
            raise ValueError("This Kimi K3.1 Pro example requires context parallelism size 1")
        if config.memory.chunk_loss:
            raise ValueError("This example uses ordinary CE; MindSpeed-MM CCE is not wired into this trainer")

    def build_tokenizer(self) -> PreTrainedTokenizerBase:
        """Load the Kimi K3.1 Pro multimodal processor and expose its tokenizer."""
        from fsdp_turbo.models.kimi.kimi_k31_pro.kimi_k31_pro_processor import KimiK31ProProcessor

        source = self.config.model.tokenizer_name_or_path or self.config.model.model_name_or_path
        self.processor = KimiK31ProProcessor.from_pretrained(source, trust_remote_code=True)
        self.processor.tokenizer.model_max_length = self.config.data.max_seq_length
        return self.processor.tokenizer

    def build_model(self) -> torch.nn.Module:
        """Load BF16 weights or materialize a performance-only meta model, then shard."""
        from fsdp_turbo.memory.recompute.recompute import register_replay_context
        from fsdp_turbo.models.kimi.kimi_k31_pro.adapter import (
            KimiK31ProTrainingModel,
            kimi_k31_pro_dsa_loss_replay_context,
        )
        from fsdp_turbo.models.kimi.kimi_k31_pro.configuration_kimi_k31_pro import KimiK31ProConfig

        options = self.config.model
        architecture = KimiK31ProConfig.from_pretrained(options.model_name_or_path)
        layers = self.num_hidden_layers if self.num_hidden_layers is not None else options.num_hidden_layers
        set_num_hidden_layers(architecture, layers)
        set_attn_implementation(architecture, options.attn_implementation)
        text = architecture.text_config
        if text.dsa_config is None:
            raise ValueError("The checkpoint must contain a Kimi K3.1 Pro dsa_config")
        # Converted BF16 checkpoints must not activate the source MXFP4 loader.
        for component in (architecture, text):
            component.__dict__.pop("quantization_config", None)
        text.dsa_config = {**text.dsa_config, "implementation": options.dsa_implementation}
        text.use_grouped_expert_matmul = getattr(options, "use_grouped_expert_matmul", True)
        text.skip_kda_recompute = getattr(options, "skip_kda_recompute", True)
        text.attn_res_implementation = getattr(options, "attn_res_implementation", "auto")
        text.use_cache = False
        architecture.use_cache = False
        set_ops_backend_config(self.config.ops)
        if options.skip_weight_load:
            with torch.device("meta"):
                model = KimiK31ProTrainingModel(architecture)
            model.tie_weights()
        else:
            model = KimiK31ProTrainingModel.from_pretrained(
                options.model_name_or_path,
                config=architecture,
                torch_dtype=options.torch_dtype,
                low_cpu_mem_usage=True,
                use_safetensors=True,
            )
        convert_model_dtype(model, options.torch_dtype)
        register_replay_context(kimi_k31_pro_dsa_loss_replay_context)
        turbo_model = FSDPTurbo(self.config, model)
        if options.skip_weight_load:
            device = (
                torch.device("cpu")
                if self.config.distributed.fsdp_plan.cpu_offload
                else torch.accelerator.current_accelerator()
            )
            model.to_empty(device=device)
            with torch.no_grad():
                for parameter in model.parameters():
                    parameter.zero_()
                for buffer in model.buffers():
                    buffer.zero_()
                    if device.type == "cpu":
                        buffer.data = buffer.to(torch.accelerator.current_accelerator())
            print_rank(logger.warning, "Weights were zero-filled for performance testing; losses are not meaningful")
        print_rank(
            logger.info, f"Kimi K3.1 Pro: layers={text.num_hidden_layers}, DSA={options.dsa_implementation}, CP=1"
        )
        return turbo_model

    def build_dataloader(self) -> DataLoader:
        """Use the shared conversation/image loader with the Kimi K3.1 Pro processor."""
        from fsdp_turbo.training.dataloader import build_dataloader

        return build_dataloader(self.config.data, tokenizer=self.tokenizer, processor=self.processor)

    def build_scheduler(self) -> LRScheduler:
        """Apply the reference's linear warmup followed by cosine decay."""
        from torch.optim.lr_scheduler import CosineAnnealingLR, LinearLR, SequentialLR

        steps = self._resolve_max_steps()
        warmup = int(steps * self.config.optimizer.warmup_ratio)
        cosine = CosineAnnealingLR(
            self.optimizer,
            T_max=max(1, steps - warmup),
            eta_min=self.config.optimizer.min_lr,
        )
        if warmup == 0:
            return cosine
        linear = LinearLR(self.optimizer, start_factor=1.0 / warmup, total_iters=warmup)
        return SequentialLR(self.optimizer, schedulers=[linear, cosine], milestones=[warmup])

    def train_step(self, batch: dict[str, object]) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Backpropagate the adapter's CE plus any available KL once per micro batch."""
        batch["use_cache"] = False
        output = self.model(**batch)
        if output.loss is None:
            raise RuntimeError("Kimi K3.1 Pro training requires labels and a model loss")
        loss = output.loss / self.config.run.gradient_accumulation_steps
        auxiliary = output.get("loss_metrics", {}).get("dsa_loss")
        del output
        if not torch.isfinite(loss):
            raise FloatingPointError("Non-finite Kimi K3.1 Pro training loss")
        loss.backward()
        return loss, auxiliary


def main() -> None:
    """Load the example YAML and start distributed training."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=str(Path(__file__).with_name("config.yaml")))
    parser.add_argument("--num-hidden-layers", type=int, default=None)
    args = parser.parse_args()
    trainer = KimiK31ProTrainer(load_config_from_yaml(args.config), args.num_hidden_layers)
    try:
        trainer.setup()
        trainer.train()
    finally:
        if torch.distributed.is_initialized():
            torch.distributed.destroy_process_group()


if __name__ == "__main__":
    main()
