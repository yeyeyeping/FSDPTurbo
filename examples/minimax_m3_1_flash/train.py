# Copyright (c) 2026, Huawei Technologies Co., Ltd. All rights reserved.
import argparse
import logging
import os

import torch
from transformers import AutoModelForImageTextToText, AutoProcessor

from fsdp_turbo.fsdp_turbo import FSDPTurbo
from fsdp_turbo.fsdp_turbo_config import load_config_from_yaml
from fsdp_turbo.models.minimax.minimax_m3_1_flash import (
    MiniMaxM31FlashSparseForConditionalGeneration,
    register_minimax_m3_1_flash,
)
from fsdp_turbo.training.trainer import BaseTrainer
from fsdp_turbo.utils.log import print_rank
from fsdp_turbo.utils.model import (
    convert_model_dtype,
    set_fused_overrides,
    set_num_hidden_layers,
)

logger = logging.getLogger(__name__)


class MiniMaxM31FlashTrainer(BaseTrainer):
    def build_processor(self):
        if not self.config.data.is_multimodal:
            return None
        source = self.config.model.tokenizer_name_or_path or self.config.model.model_name_or_path
        print_rank(logger.info, "> Building Processor...")
        # The processor code ships with the model directory, so remote code must be allowed.
        return AutoProcessor.from_pretrained(source, trust_remote_code=True)

    def build_model(self):
        print_rank(logger.info, "> Building MiniMax-M3.1-Flash Model...")
        register_minimax_m3_1_flash()

        # Loads the config from model_name_or_path and applies the MiniMax attention
        # settings: the text model uses model.attn_implementation, the vision tower
        # falls back to flash_attention_2 when the text model uses minimax_m3_msa.
        model_config = MiniMaxM31FlashSparseForConditionalGeneration.overwrite_transformer_config(
            None, self.config.model, self.config
        )
        set_num_hidden_layers(model_config, self.config.model.num_hidden_layers)
        set_fused_overrides(model_config, self.config)

        model = AutoModelForImageTextToText.from_pretrained(
            self.config.model.model_name_or_path,
            config=model_config,
            torch_dtype=torch.bfloat16,
        )
        convert_model_dtype(model, self.config.model.torch_dtype)

        print_rank(logger.info, "> Applying FSDPTurbo parallelism...")
        model = FSDPTurbo(self.config, model)

        print_rank(logger.info, "> Model built successfully")
        return model

    def train_step(self, batch):
        batch["use_cache"] = False
        return super().train_step(batch)


def parse_args():
    parser = argparse.ArgumentParser(description="MiniMax-M3.1-Flash / M3.1-Flash Training")
    parser.add_argument("--config", type=str, default="config.yaml", help="Path to YAML config file")
    parser.add_argument("--model-name", type=str, default=None, help="Override model name or path")
    parser.add_argument(
        "--num-hidden-layers",
        type=int,
        default=None,
        help="Override language model layer count",
    )
    return parser.parse_args()


def main():
    args = parse_args()

    config_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), args.config)
    config = load_config_from_yaml(config_path)

    if args.model_name:
        config.model.model_name_or_path = args.model_name
    if args.num_hidden_layers is not None:
        config.model.num_hidden_layers = args.num_hidden_layers

    trainer = MiniMaxM31FlashTrainer(config=config)
    trainer.setup()
    trainer.train()


if __name__ == "__main__":
    main()
