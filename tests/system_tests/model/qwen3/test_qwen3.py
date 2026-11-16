import glob
import os
import time

import torch

try:
    import torch_npu
except ImportError:
    torch_npu = None
from torch.optim import AdamW
from transformers import AutoModelForCausalLM, AutoTokenizer
from datasets import load_dataset

from fsdp_turbo.fsdp_turbo import FSDPTurbo
from fsdp_turbo.fsdp_turbo_config import (
    FSDPTurboConfig,
    FSDPPlanConfig,
    EPPlanConfig,
    MoonEPConfig,
    TPPlanConfig,
    DistributedConfig,
    MemoryConfig,
    QuantizeConfig,
    QuantizationConfig,
    ChunkBatchPlanConfig,
)
from fsdp_turbo.training.clip_grads import compute_grad_norm
from fsdp_turbo.utils.device import set_accelerator_compatible
from fsdp_turbo.utils.log import set_log_level
from fsdp_turbo.utils.random import set_seed
from fsdp_turbo.quantization.cache import hook_optimizer_step


# ============================================================
# Configuration
# ============================================================
MODEL_PATH = os.environ.get('MODEL_PATH', 'Qwen/Qwen3-30B-A3B')
DATASET_PATH = os.environ.get('DATASET_PATH', 'wikitext')
DATASET_CONFIG = os.environ.get('DATASET_CONFIG', 'wikitext-2-raw-v1')
DATASET_SPLIT = os.environ.get('DATASET_SPLIT', 'train')
DATASET_PARQUET_PATH = os.environ.get('DATASET_PARQUET_PATH')
SEED = 42
LOG_LEVEL = 'INFO'

# Training hyperparameters
BATCH_SIZE = int(os.environ.get('BATCH_SIZE', '1'))
MAX_LENGTH = int(os.environ.get('MAX_LENGTH', '512'))
LR = 1e-4
NUM_STEPS = int(os.environ.get('NUM_STEPS', '10'))

# Parallel configuration
TENSOR_PARALLEL_SIZE = int(os.environ.get('TENSOR_PARALLEL_SIZE', '2'))
EXPERT_PARALLEL_SIZE = int(os.environ.get('EXPERT_PARALLEL_SIZE', '8'))
EXPERT_FULLY_SHARD_PARALLEL_SIZE = int(os.environ.get('EXPERT_FULLY_SHARD_PARALLEL_SIZE', '1'))
FULLY_SHARD_PARALLEL_SIZE = int(os.environ.get('FULLY_SHARD_PARALLEL_SIZE', '4'))

# Expert dispatcher. Selectable so this case can serve as the baseline for
# another dispatcher without editing the file: run it once as-is and once with
# EP_DISPATCHER=moonep, and the two runs differ in nothing else.
EP_DISPATCHER = os.environ.get('EP_DISPATCHER', 'all2all')

# Shuffling is on by default, as it has always been here. Turn it off when
# comparing two dispatchers: the sampler is seeded from the global RNG at
# iteration time, so anything that draws a different number of random values
# during setup reorders the batches and makes the losses incomparable.
SHUFFLE = os.environ.get('SHUFFLE', '1').lower() in ('1', 'true', 'yes', 'on')

# Chunk batch configuration
ENABLE_CHUNK_BATCH = os.environ.get('ENABLE_CHUNK_BATCH', '0').lower() in ('1', 'true', 'yes', 'on')
CHUNK_MBS = int(os.environ.get('CHUNK_MBS', '1'))
CHUNK_BATCH_DIM = int(os.environ.get('CHUNK_BATCH_DIM', '0'))

# Quantization configuration
ENABLE_QUANT = os.environ.get('ENABLE_QUANT', '0').lower() in ('1', 'true', 'yes', 'on')

# Profiler configuration
ENABLE_PROFILER = os.environ.get('ENABLE_PROFILER', '0').lower() in ('1', 'true', 'yes', 'on')
PROFILE_MEMORY = os.environ.get('PROFILE_MEMORY', '0').lower() in ('1', 'true', 'yes', 'on')
PROFILE_DIR = os.environ.get('PROFILE_DIR', './profile')


def initialization():
    """Initialize distributed environment, accelerator compatibility, seed, and logging."""
    local_rank = int(os.environ.get("LOCAL_RANK", 0))
    torch.npu.set_device(local_rank)

    set_accelerator_compatible()
    set_seed(SEED)
    set_log_level(LOG_LEVEL)


def get_model_tokenizer():
    """Load the Qwen3 model and tokenizer from pretrained weights."""
    tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH)
    model = AutoModelForCausalLM.from_pretrained(MODEL_PATH, torch_dtype=torch.bfloat16)
    return model, tokenizer


def get_dataloader(tokenizer, batch_size=BATCH_SIZE, max_length=MAX_LENGTH):
    """Load and tokenize the wikitext dataset, returning a DataLoader."""
    if DATASET_PARQUET_PATH:
        from datasets import Dataset

        files = sorted(glob.glob(f'{DATASET_PARQUET_PATH}/*.parquet'))
        if not files:
            raise FileNotFoundError(f'No parquet files in {DATASET_PARQUET_PATH}')
        dataset = Dataset.from_parquet(files)
    else:
        dataset = load_dataset(DATASET_PATH, DATASET_CONFIG, split=DATASET_SPLIT)

    def tokenize_function(examples):
        return tokenizer(examples['text'], truncation=True, max_length=max_length, padding='max_length')

    tokenized_dataset = dataset.map(tokenize_function, batched=True)
    tokenized_dataset.set_format(type='torch', columns=['input_ids', 'attention_mask'])

    def add_labels(examples):
        examples['labels'] = examples['input_ids'].clone()
        return examples

    tokenized_dataset = tokenized_dataset.map(add_labels)
    dataloader = torch.utils.data.DataLoader(tokenized_dataset, batch_size=batch_size, shuffle=SHUFFLE)
    return dataloader


def get_ep_plan():
    """Build the EP plan for EP_DISPATCHER.

    MoonEP needs its static token shape declared up front: on Ascend every
    symmetric allocation is registered before the symmetric heap comes up, so the
    shape cannot be inferred on the first expert forward the way it is on CUDA.
    ``padding='max_length'`` above is what makes BATCH_SIZE * MAX_LENGTH the token
    count on every step rather than an upper bound.
    """
    if EP_DISPATCHER != 'moonep':
        # main 的 Qwen3 ST 默认 fused + fixed_router=True（G-a 重排后）。
        # 非 moonep 路径必须带上，避免 rebase 把默认用例从 True 改回字段默认 False。
        return EPPlanConfig(
            apply_modules=['model.layers.{*}.mlp.experts'],
            dispatcher=EP_DISPATCHER,
            use_fused_ops=False,
            fixed_router=True,
        )

    from transformers import AutoConfig

    top_k = getattr(AutoConfig.from_pretrained(MODEL_PATH), 'num_experts_per_tok', None)
    if not isinstance(top_k, int) or top_k <= 0:
        raise ValueError(
            f'MoonEP needs the router width; {MODEL_PATH} reports '
            f'num_experts_per_tok={top_k!r}. This model is not a top-k MoE.'
        )
    return EPPlanConfig(
        apply_modules=['model.layers.{*}.mlp.experts'],
        dispatcher='moonep',
        moonep_config=MoonEPConfig(
            tokens_per_rank=BATCH_SIZE * MAX_LENGTH,
            top_k=top_k,
        ),
    )


# ============================================================
# Complete configurations
# ============================================================
def get_complete_custom_config():
    """
    Get complete FSDP configuration with all features enabled (Custom Implementation).

    Features:
    - FSDP2 with fully sharded data parallel
    - Expert Parallel with the EP_DISPATCHER dispatcher
    - Tensor Parallel
    - Recompute for memory optimization
    - Mixed Precision (BF16 param/output, FP32 reduce)
    - Hook Module for fine-grained control
    - Prefetch for communication optimization
    """
    chunk_batch_plan = None
    if ENABLE_CHUNK_BATCH:
        # Qwen3 decoder layers receive hidden_states with shape [B, S, H].
        # The attention mask may also carry the full batch dimension, e.g.
        # [B, 1, S, S], so it must be chunked together with hidden_states.
        chunk_batch_plan = ChunkBatchPlanConfig(
            chunk_mbs=CHUNK_MBS,
            apply_modules=['model.layers.{*}'],
            batch_dim=CHUNK_BATCH_DIM,
            chunk_arg_indexes=[0],
            chunk_kwarg_names=['hidden_states', 'attention_mask'],
        )

    return FSDPTurboConfig(
        distributed=DistributedConfig(
            fully_shard_parallel_size=FULLY_SHARD_PARALLEL_SIZE,
            fsdp_plan=FSDPPlanConfig(
                ignored_modules=[],
                apply_modules={
                    'model.layers.{*}': {},
                    'model.embed_tokens': {},
                    'lm_head': {},
                },
                param_dtype='bf16',
                reduce_dtype='fp32',
                output_dtype='bf16',
                hook_modules=['model.layers.{*}'],
                fsdp_implementation='native',
                num_to_forward_prefetch=1,
                num_to_backward_prefetch=1,
            ),
            tensor_parallel_size=TENSOR_PARALLEL_SIZE,
            tp_plan=TPPlanConfig(
                colwise_parallel=['*.q_proj', '*.k_proj', '*.v_proj'],
                rowwise_parallel=['*.o_proj'],
            ),
            expert_parallel_size=EXPERT_PARALLEL_SIZE,
            expert_fully_shard_parallel_size=EXPERT_FULLY_SHARD_PARALLEL_SIZE,
            ep_plan=get_ep_plan(),
        ),
        memory=MemoryConfig(
            recompute=True,
            recompute_plan=['model.layers.{*}'],
            chunk_batch=ENABLE_CHUNK_BATCH,
            chunk_batch_plan=chunk_batch_plan,
        ),
        quantization=QuantizationConfig(
            quantization_plan=QuantizeConfig(
                quant_recipe="mxfp8" if ENABLE_QUANT else None,
                quant_format="E4M3",
                converters=["quantize.linear.mx", "quantize.moe.mx"],
                quant_apply_modules=["model.layers.{*}"],
            ),
        ),
    )


# ============================================================
# Training loop
# ============================================================
def train_step(model, batch, optimizer):
    """Execute a single training step: forward, backward, grad norm, optimizer step, zero_grad."""
    input_ids = batch['input_ids'].npu()
    attention_mask = batch['attention_mask'].npu()
    labels = batch['labels'].npu()

    outputs = model.forward(input_ids=input_ids, attention_mask=attention_mask, labels=labels)
    loss = outputs.loss

    loss.backward()
    grad_norm = compute_grad_norm(list(model.parameters()))

    optimizer.step()
    model.zero_grad()

    return loss, grad_norm


def trainer_with_config(config, config_name, description, num_steps=NUM_STEPS, enable_profiler=False):
    """
    Train with a specific configuration.

    Args:
        config: FSDPTurboConfig instance.
        config_name: Name of the configuration.
        description: Description of the configuration.
        num_steps: Number of training steps to run.
        enable_profiler: Whether to enable NPU profiler.
    """
    initialization()

    if torch.accelerator.current_device_index() == 0:
        print(f'\n{"=" * 60}')
        print(f'Test: {config_name}')
        print(f'Description: {description}')
        print(f'{"=" * 60}\n')

    model, tokenizer = get_model_tokenizer()
    model = FSDPTurbo(config, model)
    dataloader = get_dataloader(tokenizer)

    if torch.accelerator.current_device_index() == 0:
        print(model)
    model.model.train(True)

    optimizer = AdamW(model.model.parameters(), lr=LR)
    hook_optimizer_step(model, optimizer)

    if enable_profiler:
        experimental_config = torch_npu.profiler._ExperimentalConfig(
            aic_metrics=torch_npu.profiler.AiCMetrics.PipeUtilization,
            profiler_level=torch_npu.profiler.ProfilerLevel.Level1,
            l2_cache=False,
        )
        prof_ctx = torch_npu.profiler.profile(
            activities=[torch_npu.profiler.ProfilerActivity.NPU, torch_npu.profiler.ProfilerActivity.CPU],
            record_shapes=False,
            profile_memory=PROFILE_MEMORY,
            with_stack=False,
            experimental_config=experimental_config,
            schedule=torch_npu.profiler.schedule(wait=0, warmup=0, active=1, repeat=1, skip_first=5000),
            on_trace_ready=torch_npu.profiler.tensorboard_trace_handler(PROFILE_DIR),
        )
    else:
        from contextlib import nullcontext

        prof_ctx = nullcontext()

    with prof_ctx as prof:
        for i, batch in enumerate(dataloader):
            if i >= num_steps:
                break

            torch.distributed.barrier()
            torch.npu.reset_peak_memory_stats()

            step_start = time.perf_counter()
            loss, grad_norm = train_step(model, batch, optimizer)
            torch.npu.synchronize()
            step_time = time.perf_counter() - step_start

            if enable_profiler:
                prof.step()

            torch.distributed.barrier()
            if torch.accelerator.current_device_index() == 0:
                print(
                    f'[Rank {torch.accelerator.current_device_index()}] step {i} '
                    f'step time: {step_time:.4f}s '
                    f'loss: {loss.item():.4f} '
                    f'grad norm: {grad_norm:.4f} '
                    f'memory: {torch.npu.memory_allocated() / 1024**3:.4f} GB '
                    f'max memory: {torch.npu.max_memory_allocated() / 1024**3:.4f} GB',
                )

    # Release backend resources while the process group is still up, the way
    # BaseTrainer._release_model_resources does; MoonEP's symmetric heap and
    # reserved VMM handles are freed here rather than at interpreter teardown.
    close = getattr(model, 'close', None)
    if callable(close):
        close()

    if torch.accelerator.current_device_index() == 0:
        print(f'\n Test completed: {config_name}\n')


# ============================================================
# Unified test entry point
# ============================================================
def test_qwen3():
    """
    Test Qwen3 with complete FSDP configurations.

    This test will run the following configuration.:
    All features enabled (FSDP2, EP, TP, Recompute, Mixed Precision, Hook Module, Prefetch)
    """

    trainer_with_config(
        config=get_complete_custom_config(),
        config_name='complete_custom',
        description=(
            'FSDP2 + EP + TP + Recompute + Mixed Precision + Hook Module + Prefetch (Custom)'
            f' + ChunkBatch={ENABLE_CHUNK_BATCH}, ChunkMBS={CHUNK_MBS}'
            f', Dispatcher={EP_DISPATCHER}, TP={TENSOR_PARALLEL_SIZE}'
            f', EP={EXPERT_PARALLEL_SIZE}, Shuffle={SHUFFLE}'
        ),
        enable_profiler=ENABLE_PROFILER,
    )

    if torch.accelerator.current_device_index() == 0:
        print(f'\n{"#" * 60}')
        print('All tests completed successfully!')
        print(f'{"#" * 60}\n')


if __name__ == '__main__':
    test_qwen3()
