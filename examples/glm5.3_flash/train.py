import argparse
import logging
import os
import torch

from fsdp_turbo.fsdp_turbo import FSDPTurbo
from fsdp_turbo.fsdp_turbo_config import load_config_from_yaml
from fsdp_turbo.training.trainer import BaseTrainer
from fsdp_turbo.utils.log import print_rank
from fsdp_turbo.utils.model import convert_model_dtype, set_num_hidden_layers

logger = logging.getLogger(__name__)


class Glm53FlashTrainer(BaseTrainer):
    def build_model(self):
        from transformers import AutoConfig

        print_rank(logger.info, "> Building GLM5.3-flash Model...")

        model_config = AutoConfig.from_pretrained(self.config.model.model_name_or_path)
        model_config._attn_implementation = "eager"
        # Propagate to text_config too: unset values auto-resolve to "sdpa"
        # there, bypassing the local attention (NPU fused dispatch).
        if getattr(model_config, "text_config", None) is not None:
            model_config.text_config._attn_implementation = "eager"
        # DSA implementation from config.yaml (not config.json); read at
        # __init__ time, so must be set before from_pretrained.
        dsa_implementation = self.config.model.dsa_implementation
        if dsa_implementation not in ("dense", "sfa"):
            raise ValueError(f"model.dsa_implementation must be 'dense' or 'sfa', got {dsa_implementation!r}.")
        if getattr(model_config, "text_config", None) is not None:
            model_config.text_config.dsa_implementation = dsa_implementation
        print_rank(logger.info, f"> DSA implementation: {dsa_implementation}")
        # Indexer implementation, same route; 'triton' is what 'sfa' requires.
        indexer_implementation = self.config.model.indexer_implementation
        if getattr(model_config, "text_config", None) is not None:
            model_config.text_config.indexer_implementation = indexer_implementation
        print_rank(logger.info, f"> Indexer implementation: {indexer_implementation}")
        # NPU fused-attention switch (text + vision), from config.yaml only.
        # Disabled keeps the bit-exact eager path.
        npu_fused_attention = self.config.model.npu_fused_attention
        if npu_fused_attention not in (0, 1, True, False):
            raise ValueError(f"model.npu_fused_attention must be 1/0/true/false, got {npu_fused_attention!r}.")
        use_npu_fused_attention = bool(npu_fused_attention)
        for sub_config_name in ("text_config", "vision_config"):
            sub_config = getattr(model_config, sub_config_name, None)
            if sub_config is not None:
                sub_config.use_npu_fused_attention = use_npu_fused_attention
        print_rank(logger.info, f"> NPU fused attention: {use_npu_fused_attention}")
        set_num_hidden_layers(model_config, self.config.model.num_hidden_layers)

        # fp8 checkpoints need the HF quantizer to dequantize at load time,
        # but its validate_environment checks CUDA capability and crashes on
        # NPU; bypass only that check.
        if getattr(model_config, "quantization_config", None):
            from transformers.quantizers import quantizer_finegrained_fp8 as _fp8_mod

            _orig_validate = _fp8_mod.FineGrainedFP8HfQuantizer.validate_environment

            def _npa_validate_environment(self, *args, **kwargs):
                try:
                    return _orig_validate(self, *args, **kwargs)
                except TypeError:
                    # compute_capability is None on NPU; dequant needs plain torch ops.
                    print_rank(logger.info, "> Skipping CUDA-only fp8 environment check (NPU).")
                    return None

            _fp8_mod.FineGrainedFP8HfQuantizer.validate_environment = _npa_validate_environment
            print_rank(
                logger.info,
                f"> Checkpoint carries quantization_config "
                f"({model_config.quantization_config.get('quant_method')}); "
                f"weights will be dequantized to {self.config.model.torch_dtype} on load.",
            )

        # Use the local modeling file: AutoModelForImageTextToText would
        # resolve "glm5_next" to transformers' copy and bypass all NPU
        # customizations.
        from fsdp_turbo.models.glm5_next.modeling_glm5_next import Glm5NextForConditionalGeneration

        model, loading_info = Glm5NextForConditionalGeneration.from_pretrained(
            self.config.model.model_name_or_path,
            config=model_config,
            torch_dtype=torch.bfloat16,
            output_loading_info=True,
        )

        # Dequantize fp8 experts to bf16 before convert_model_dtype (a blind
        # .to(bf16) drops the fp8 scales) and before FSDPTurbo wrapping.
        from fsdp_turbo.models.glm5_next.glm5_fp8_dequant import dequantize_glm5_experts_fp8

        dequantized = dequantize_glm5_experts_fp8(model)
        print_rank(logger.info, f"> Dequantized fp8 on {dequantized} modules")

        convert_model_dtype(model, self.config.model.torch_dtype)

        if self.config.memory.chunk_loss:
            # Chunked lm_head loss (docs/zh/features/chunk_loss.md); the GLM
            # forward is CP-aware, so no extra flag is needed.
            model.enable_chunk_loss = True
            model.chunk_size = self.config.memory.chunk_loss_size
            print_rank(logger.info, f"> Chunk loss enabled (chunk_size={model.chunk_size})")

        if self.config.model.use_fused_clipped_swiglu:
            # One fused kernel for clamp + silu(gate)*up in the experts' gate path.
            from fsdp_turbo.models.glm5_next.modeling_glm5_next import Glm5NextTextExperts

            n_experts = 0
            for module in model.modules():
                if isinstance(module, Glm5NextTextExperts):
                    module.use_fused_clipped_swiglu = True
                    n_experts += 1
            print_rank(logger.info, f"> Fused clipped SwiGLU enabled on {n_experts} experts modules")

        print_rank(logger.info, "> Applying FSDPTurbo parallelism...")
        model = FSDPTurbo(self.config, model)
        print_rank(logger.info, "> Model built successfully")
        return model

    def train_step(self, batch):
        batch['use_cache'] = False
        return super().train_step(batch)


def parse_args():
    parser = argparse.ArgumentParser(description="GLM5.3-flash")
    parser.add_argument("--config", type=str, default="config.yaml", help="Path to YAML config file")
    parser.add_argument("--model-name", type=str, default=None, help="Override model name or path")
    parser.add_argument("--ulysses-size", type=int, default=None, help="Override Ulysses parallel size")
    return parser.parse_args()


def main():
    args = parse_args()

    config_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), args.config)
    config = load_config_from_yaml(config_path)

    if args.model_name:
        config.model.model_name_or_path = args.model_name
    if args.ulysses_size:
        config.distributed.ulysses_parallel_size = args.ulysses_size

    trainer = Glm53FlashTrainer(config=config)
    trainer.setup()
    trainer.train()


if __name__ == "__main__":
    main()
