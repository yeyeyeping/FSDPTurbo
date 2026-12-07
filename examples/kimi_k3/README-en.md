# Kimi K3 Training Example

This directory provides a training example for the Kimi K3 multimodal MoE model. The default [`config.yaml`](./config.yaml) has already enabled Ulysses Context Parallel (CP), with CP parallelism of 2. Hybrid P2P is also supported; see the end of this document for its configuration.

## Model File Preparation

Copy `media_utils.py` from the downloaded Kimi-K3 model directory to the `fsdp_turbo/models/kimi/kimi_k3/` directory of FSDPTurbo, so that it is at the same level as `kimi_k3_processor.py`.

Execute the following command on the training server, and replace the path with the actual location:

```bash
HF_PATH="/download/Kimi-K3"

cp "${HF_PATH}/media_utils.py" "${TURBO_PATH}/fsdp_turbo/models/kimi/kimi_k3/"
```

Keep the adapted implementation files such as `modeling_kimi_k3.py` and `modeling_kimi_linear.py` in the repository. The model configuration and weights are specified by `model.model_name_or_path` in `config.yaml`, and the tokenizer and processor resources are specified by `model.tokenizer_name_or_path`.

## Model Code Loading

`train.py` and the system tests first call `fsdp_turbo.models.kimi.kimi_k3.register_kimi_k3()` to register `KimiK3Config`, `KimiLinearConfig`, and `KimiK3ForConditionalGeneration` from the repository with Transformers. Then `trust_remote_code=False` is used to load the configuration and model, ensuring that `modeling_kimi_k3.py` and `modeling_kimi_linear.py` in `fsdp_turbo/models/kimi/kimi_k3/` are used, including local operators and MoE adaptation. `model_name_or_path` still specifies the source of configuration and weights; the processor explicitly uses `KimiK3Processor` from the repository, preserving adaptation for list text input. Its tokenizer and image processor continue to be loaded from the model directory through `trust_remote_code=True`.

This method corresponds to the process of "importing the local model package, registering classes, and loading weights", connected through the Transformers registry, with no need to modify the modeling files in the model directory.

## Enabling Ulysses CP

When CP is enabled, the configuration must include the following four parts simultaneously:

```yaml
distributed:
  # Number of ranks in each CP group. Ulysses CP is enabled when it is greater than 1.
  ulysses_parallel_size: 2

  cp_plan:
    ulysses_function_patches:
      # Kimi MLA full attention: the model selects the kernel based on whether CP is enabled (CP→flash, otherwise eager),
      # The CP wrapper is uniformly installed on modeling_kimi_linear.dispatch_attention.
      - target_functions:
          - modeling_kimi_linear.dispatch_attention
        type: full_attention

      # Kimi Delta Attention (KDA): use a forward that supports Ulysses.
      - target_functions:
          - modeling_kimi_linear.KimiDeltaAttention.forward
        type: kda

    # Complete label shift and normalization on the complete CP group to ensure correct loss/gradient on each rank.
    loss_function_patches:
      - target_functions:
          - transformers.loss.loss_utils.ForCausalLMLoss
        type: causal_lm_loss

# Kimi K3 must first complete text and image token fusion before splitting the sequence.
module_patches:
  - target: modeling_kimi_k3.KimiK3ForConditionalGeneration.forward
    replacement: fsdp_turbo.models.kimi.kimi_k3.kimi_k3_cp.kimi_k3_model_forward
```

The functions of each configuration item are as follows:

- `ulysses_parallel_size`: sets the Ulysses CP parallelism; `ulysses_function_patches` and the CP loss patch
  are applied only when the value is greater than 1.
- `full_attention`: installs the Ulysses all-to-all wrapper for Kimi's MLA full attention; the wrapper target is
  `modeling_kimi_linear.dispatch_attention`, and the specific kernel (eager/flash) is selected by the model based on the CP state.
- `kda`: replaces the `forward` of each `KimiDeltaAttention` instance so that KDA supports sequence splitting.
- `causal_lm_loss`: labels keep the complete sequence, and the CP-aware loss performs global shift, splitting, and normalization.
- `module_patches`: Kimi K3 is a multimodal model, and image tokens change the sequence length, so it must first fuse
  image-text embedding, and then split by CP rank; it cannot be split in advance at the dataloader output.

Kernel selection on the CP path is driven by the CP state: when `KimiMLAAttention.forward` detects that CP is enabled, it switches to `modeling_kimi_linear.dispatch_attention` (flash kernel), and the vision tower uses the same signal to switch to the fusion implementation during forward. The non-CP (single rank) path keeps the upstream logic unchanged: the kernel and mask are still determined by `model.attn_implementation` / transformers' `_attn_implementation` (the example config.yaml uses `flash_attention_2`); set it to `eager` when an eager numerical reference is required.

## Using fla_npu Ascend C Operators

Build a wheel matching the current CANN/SoC from the flash-linear-attention-npu source code. The new repository recommends first performing an environment pre-check, and then generating a complete wheel that includes the Ascend C OPP and Python wrapper:

```bash
source /usr/local/Ascend/ascend-toolkit/set_env.sh
python scripts/check_npu_env.py

# Atlas A2 training products/910B use ascend910b; Atlas A3 training products use ascend910_93
FLA_NPU_SOC=ascend910_93 python scripts/build_wheel.py
python -m pip install --force-reinstall --no-cache-dir --no-deps dist/<the exact wheel filename generated this time>.whl
```

It is not recommended to use the old bare `bash build.sh` process to build the legacy PyTorch extension; the old `torchnpugen` cannot parse the optional return value `Tensor?` in the operator schema. After installation, confirm:

```bash
python -c "import fla_npu; from fla_npu.ops.ascendc import chunk_kda_fwd, chunk_kda_bwd, causal_conv1d, causal_conv1d_bwd"
```

KDA and causal conv1d do not require `module_patches` configuration. The model uniformly calls the FSDPTurbo operator registration entry, and at runtime selects Ascend C, Triton, and eager implementations in order; a warning is output when falling back to eager. The current Ascend C KDA path is used for training with `use_cache=False` and does not support generation/cache. Hybrid P2P requires a matched staged KDA interface and does not use the automatic fallback path described above.

## Parallelism Constraints

The total number of processes (world size) of `torchrun` must satisfy the following divisibility relations respectively:

```text
world_size % (fully_shard_parallel_size * tensor_parallel_size) == 0
world_size % (expert_fully_shard_parallel_size * expert_parallel_size) == 0
world_size % (ulysses_parallel_size * tensor_parallel_size) == 0
```

FSDP, EP, and CP use independent device meshes, so the three groups of parallelism do not need to be multiplied by each other. The current 16-rank configuration of `config.yaml` is:

```yaml
distributed:
  fully_shard_parallel_size: 16
  tensor_parallel_size: 1
  ulysses_parallel_size: 2
  expert_parallel_size: 16
  expert_fully_shard_parallel_size: 1
```

In addition, `ulysses_parallel_size` must be able to divide KDA's `num_heads` and the number of query heads of full attention. The sequence length after image-text fusion does not need to be manually aligned to CP parallelism; forward automatically pads to the right before splitting and excludes padding tokens through `attention_mask`.

## Environment Dependencies

Before executing Kimi K3 pre-training on <term>Ascend 950PR&950DT products</term>, the [`mindspeed_ops`](https://gitcode.com/Ascend/MindSpeed-Ops) library must first be downloaded and installed.

### Installing ops-transformer to Adapt the Ascend C Version of attn_res

Attention Residual (attn_res) automatically selects the backend through the operator registration entry. Using the Ascend C implementation on NPU requires installing the `block_attention_residuals` forward and backward operators of [`ops-transformer`](https://gitcode.com/cann/ops-transformer). The reference version and installation method are as follows:

```bash
git clone https://gitcode.com/cann/ops-transformer.git
cd ops-transformer
git checkout a041b05638
source /usr/local/Ascend/cann/set_env.sh
# Select based on device: Atlas A2 training products=ascend910b, Atlas A3 training products=ascend910_93, Ascend 950PR&950DT products=Ascend950
soc_series=ascend910_93
bash build.sh --pkg --soc=${soc_series} \
  --ops=block_attention_residuals,block_attention_residuals_grad -j16
bash build/cann-ops-transformer-custom_linux-aarch64.run
bash build.sh --torch_extension
pip install torch_extension/dist/*.whl --force-reinstall --no-deps
export LD_LIBRARY_PATH=${ASCEND_OPP_PATH}/vendors/custom_transformer/op_api/lib/:${LD_LIBRARY_PATH}
```

`${soc_series}` is selected based on the device; for example, <term>Atlas A2 training products</term> use `ascend910b`, <term>Atlas A3 training products</term> use `ascend910_93`, and <term>Ascend 950PR&950DT products</term> use `Ascend950`. When the extension is missing, it automatically falls back to the eager implementation.

After installation is complete, verify that the extension can be imported in the Python environment used for training:

```bash
python -c "from cann_ops_transformer import block_attention_residuals"
```

Normal exit of the above command indicates that the forward Python interface can be imported; the correctness of the backward operator still needs to be verified through actual training. Each terminal that starts training needs to load the corresponding CANN environment and set the above `LD_LIBRARY_PATH`.

## Starting Training

First modify the model, dataset, and parallelism in `config.yaml` according to the actual environment, then run:

```bash
cd examples/kimi_k3
GPUS_PER_NODE=16 LOG_PATH=./kimi_k3.log bash run.sh
```

It can also be started directly with torchrun (parallelism, model path, etc. are all determined by `config.yaml`):

```bash
cd examples/kimi_k3
torchrun --nproc_per_node=16 train.py --config config.yaml
```

## Current Limitations

Kimi K3's Ulysses CP currently targets complete sequence training and does not support the following usages:

- generation/cache input (`past_key_values`, `cache_position`, or `use_cache=True`);
- KDA's pre-packaged `cu_seqlens` input.

Chunk loss is already supported to be enabled simultaneously with CP (see "Long Sequence (100k+/1M) Training" below), and it is a required option for ultra-long sequences.

The example's `train_step` has already set `use_cache=False`. If a custom training entry is used, this setting must also be kept. If the module path in the model's remote-code changes, `target_functions` and `module_patches.target` must also be modified synchronously; otherwise, configuration validation or patch matching will directly report an error. For Hybrid P2P usage limits, see [Hybrid P2P](#hybrid-p2p-two-dimensional-cp).

## Long Sequence (100k+/1M) Training

This section applies to Ulysses/KCP. Hybrid P2P does not support chunk loss.

Ultra-long sequences have three hard device memory bottlenecks, each with a corresponding switch (the third is multimodal only):

1. **Attention intermediate values**: the eager `[batch, 1, S, S]` mask and scores/probs directly OOM at 1M;
   After CP is enabled, the model automatically switches to the flash kernel (causality is natively expressed by the kernel, and device memory scales linearly with S).
2. **lm_head/logits**: full materialization of `[local_seq, vocab]` is about 200 GiB/rank (1M, CP=8, vocab≈160k);
   After chunk loss is enabled, computation is performed in blocks, and the peak drops to about 2 GiB (chunk 1024).
3. **Image-text merging temporary copy**: a single assignment materializes the full text embedding (about 14 GiB at 1M, before CP splitting each rank
   executes in full); after `memory.mm_merge_chunk_tokens` is set to a positive integer, data is moved in blocks, and the result is bitwise identical to single assignment (for 1M multimodal, `65536` is recommended, and `0` disables it).

Recommended combination (using Ulysses as an example; KCP is similar):

```bash
NUM_HIDDEN_LAYERS=4 GPUS_PER_NODE=16 LOG_PATH=./kimi_k3_1m.log bash run.sh
```

```yaml
memory:
  chunk_loss: true
  chunk_loss_size: 1024
  mm_merge_chunk_tokens: 65536  # Recommended to enable for multimodal 1M; no effect on the text-only path
  recompute: true
  recompute_plan:
    - language_model.model.layers.{*}
```

Environment variables supported by `run.sh`: `NUM_HIDDEN_LAYERS` (layer reduction for debugging). The switches for chunk loss and image-text merge chunking are both in the `memory` section of `config.yaml` (`chunk_loss` / `chunk_loss_size` / `mm_merge_chunk_tokens`); when starting directly with torchrun, they correspond to `train.py --config config.yaml`.

The CP path does not require manual kernel selection: any CP configuration (any of ulysses/kcp/kv_allgather >1) makes the model use the flash kernel. Non-CP (single rank) runs follow the upstream `model.attn_implementation` selection (the example config.yaml defaults to `flash_attention_2`); set it to `eager` when an eager numerical reference is required.

Other notes:

- `data.batch_size` is kept at 1 (mandatory in KCP mode); the sequence length is automatically right-padded to an integer
  multiple of the CP degree, with no need for manual alignment.
- KDA's `skip_kda_recompute` is kept at the default False (the kernel internally recomputes backward to trade for device memory; enabling it at 1M
  requires storing GB-level h tensors for each layer).
- flash and eager have kernel-level numerical differences; after switching, the precision baseline must be regenerated.
- If CP is enabled but the flash patch does not take effect (for example, the patch list was trimmed on your own), the flash forward will explicitly
  report an error instead of silently computing incorrectly.

## Enabling KCP

The default [`config.yaml`](./config.yaml) already includes the KCP patch configuration, but KCP is not enabled. When switching from the default Ulysses mode to KCP, only the Context Parallel parallelism needs to be modified:

```yaml
distributed:
  tensor_parallel_size: 1
  kcp_parallel_size: 2
  ulysses_parallel_size: 1

  cp_plan:
    kcp_function_patches:
      # MLA uses Ulysses all-to-all (recommended for 1M).
      - target_functions:
          - modeling_kimi_linear.dispatch_attention
        type: full_attention

      # KDA uses state Context Parallel.
      - target_functions:
          - modeling_kimi_linear.KimiDeltaAttention.forward
        type: kda

    loss_function_patches:
      - target_functions:
          - transformers.loss.loss_utils.ForCausalLMLoss
        type: causal_lm_loss
```

KCP and Ulysses are mutually exclusive modes; `kcp_parallel_size` and `ulysses_parallel_size` cannot both be greater than 1. KCP selects strategies for the two types of layers respectively on the same CP communication group:

- **MLA (full attention)**: `full_attention` (Ulysses all-to-all, the same implementation as the Ulysses mode,
  only the communication group differs). Kimi K3 has 96 heads, and the KV per rank in a2a shrinks as cp increases.
- **KDA (linear attention)**: locally merge state summaries, obtain the initial state of each shard through AllGather and prefix computation, with no need to collect the complete Q/K/V.

The world size constraints for KCP are:

```text
world_size % (kcp_parallel_size * tensor_parallel_size) == 0
```

### KCP Current Limitations

- `tensor_parallel_size` must be 1.
- `kv_allgather_parallel_size` must be 1 (the default value is 1 when not configured).
- `data.batch_size` and the actual forward batch size must be 1.
- Only three-dimensional BSH input is supported; TND/packed input or pre-packaged `cu_seqlens` is not supported.
- generation/cache input is not supported (chunk loss is already supported, see above).
- KDA key head dimension cannot exceed 256; when safe gate is enabled, `lower_bound` must be located in
  `[-5, 0)`.

## Hybrid P2P (Two-Dimensional CP)

KDA splits heads through Ulysses in the U group and merges states through P2P in the K group; the complete CP size is `P=U*K`. Here U=`ulysses_parallel_size`, K=`kda_p2p_parallel_size`, and `kcp_parallel_size` is kept at 1. In the same `config.yaml`, fully configure the following `cp_plan` and `module_patches`:

```yaml
model:
  attn_implementation: eager
distributed:
  tensor_parallel_size: 1
  kv_allgather_parallel_size: 1
  ulysses_parallel_size: 2
  kcp_parallel_size: 1
  kda_p2p_parallel_size: 4
  cp_plan:
    kda_backend: hybrid_p2p
    mla_backend: ulysses
    ulysses_function_patches: []
    kcp_function_patches: []
    kv_allgather_function_patches: []
    loss_function_patches: []
module_patches: []
data:
  batch_size: 1
memory:
  chunk_loss: false
  chunk_batch: false
```

- `mla_backend: ulysses` uses sequential splitting; `kv_allgather` uses head-tail splitting. MLA communicates in the complete P domain, and the independent `kv_allgather_parallel_size` is kept at 1; Ring is not yet supported.
- U and K must be powers of 2 (including 1). TP=1, and two-dimensional CP requires `world_size % (U*K) == 0`, and must satisfy the divisibility constraints of FSDP and EP respectively.
- The number of KDA heads must be divisible by U; when MLA uses Ulysses, its number of query heads must be divisible by P.
- U=1 degenerates to P2P, K=1 degenerates to Ulysses, and U=K=1 has no cross-process CP communication.
- Only padding of a single continuous valid token interval is supported; packed/cache, chunk batch, or chunk loss is not supported.
- NPU requires a matched `fla_npu` staged interface, BF16 Q/K/V, head_dim=128, chunk_size=64, and the model's existing `gate_lower_bound` located in `[-5,0)`. The gating of a trained model must not be modified to bypass the limit.

When switching back to Ulysses/KCP, set `kda_p2p_parallel_size` to 1, `kda_backend` to `kcp`, and `mla_backend` to `ulysses`, and restore the corresponding function and model entry patches; Ulysses has `kcp_parallel_size=1`, and KCP has U=1.

For more CP configuration instructions, see [Context Parallel](../../docs/en/features/context_parallel.md).
