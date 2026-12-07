# GLM-5.3-Flash Usage Guide

## Table of Contents

- [GLM-5.3-Flash Usage Guide](#glm-53-flash-usage-guide)
  - [Release Notes](#release-notes)
    - [Reference Implementation](#reference-implementation)
    - [Change Log](#change-log)
  - [Environment Installation](#environment-installation)
    - [1. Environment Preparation](#1-environment-preparation)
    - [2. Environment Setup](#2-environment-setup)
    - [3. Install the Matching Version of Triton Ascend](#3-install-the-matching-version-of-triton-ascend)
    - [4. Install fla-npu](#4-install-fla-npu)
    - [5. Install cann-ops-transformer](#5-install-cann-ops-transformer)
  - [Dataset Preparation and Processing](#dataset-preparation-and-processing)
  - [Training](#training)
    - [1. Configuration Parameters](#1-configuration-parameters)
    - [2. Start Training](#2-start-training)
  - [Recommendations for Long Sequence and Parallel Configuration](#recommendations-for-long-sequence-and-parallel-configuration)
  - [Environment Variable Declaration](#environment-variable-declaration)
  - [Notes](#notes)

## Release Notes

The current directory provides example configurations for GLM-5.3-Flash in the FSDPTurbo training pipeline. The model implementation is located in `fsdp_turbo/models/glm5_next`, and the training configuration and startup script are located in `examples/glm5.3_flash`.

### Reference Implementation

```shell
url=https://huggingface.co/zai-org/GLM-5.3-Flash-BF16/tree/main
```

### Change Log

2026.10.25: Initial support for the GLM-5.3-Flash model

---

## Environment Installation

### 1. Environment Preparation

[The matching environment version is recommended for model development]

Refer to the [Installation Guide](../../docs/en/training/install_guide.md) to complete the Ascend software installation.

The recommended environment versions are as follows:

| Component | Recommended Version |
|------|----------|
| Python | 3.12 |
| torch | 2.10.0 |
| TorchNPU | 2.10.0.post4 and above |
| CANN | 9.2.0 and above |

### 2. Environment Setup

Pull the FSDPTurbo code repository and enter the repository root directory:

```bash
git clone https://gitcode.com/Ascend/FSDPTurbo.git
cd FSDPTurbo
pip3 install -e .
```

Execute the following command to install the base dependencies:

```bash
# Install the transformer library
pip install transformers==5.17.0
pip install tiktoken==0.13.0
```

### 3. Install the Matching Version of Triton Ascend

The linear attention fusion operators of GLM-5.3-Flash, such as KDA (Kimi Delta Attention), are implemented based on Triton. In the Ascend environment, the matching version of Triton-Ascend needs to be installed.

Install triton:

```bash
pip install triton==3.6.0
```

Install triton_ascend:
Download and install triton_ascend 3.6.0 from the version release testing.

The KDA operator implementation depends on the `triton-ascend-kernels` operator library (`chunk_kda` in `modeling_glm5_next.py` comes from this package). The installation steps are as follows:

<term>Atlas A3 training products</term> installation steps:

```bash
# Pull the triton-ascend-kernels code repository
git clone https://gitcode.com/mhh111/triton-ascend-kernels.git
cd triton-ascend-kernels
git checkout kda_a5_cp
pip install -e . --no-build-isolation --no-deps
cd ..
```

### 4. Install fla-npu

Install fla-core and fla-linear-attention:

```bash
pip install fla-linear-attention==0.6.0
```

The GLM-5.3-Flash adaptation includes the AscendC KDA wrapper, so fla-npu needs to be installed to ensure that the related modules can be imported normally.

Mode 1 (recommended): Install the daily-built whl package of flash-linear-attention-npu
Install the latest whl package from the daily build website of flash-linear-attention-npu:

```bash
pip install --no-deps *.whl
```

Mode 2: Install from source code

```bash
git clone https://github.com/flashserve/flash-linear-attention-npu
cd flash-linear-attention-npu
```

For the installation steps, refer to the fla-npu repository README: [flash-linear-attention-npu](https://github.com/flashserve/flash-linear-attention-npu/blob/main/README.md), and refer to "one-click source compilation and wheel generation" for the complete fla compilation.

```bash
# fla requires gawk to be installed
python -m pip install -r requirements.txt
# Check that the compilation environment meets the requirements; if not, resolve the issues
python scripts/check_npu_env.py
# FLA_NPU_SOC corresponds to Atlas A2 training products/ Atlas A3 training products/ Ascend 950PR&950DT products, filled with ascend910b/ascend910_93/ascend950 respectively
FLA_NPU_BUILD_ARGS="-j256" FLA_NPU_SOC=ascend910_93 python scripts/build_wheel.py
# Install after successful compilation
pip install --force-reinstall --no-cache-dir --no-deps ./dist/*.whl
cd ..
```

After installation, check whether fla-npu is installed successfully:

```bash
pip list | grep fla
```

### 5. Install cann-ops-transformer

```bash
git clone https://atomgit.com/cann/ops-transformer.git && cd ops-transformer
bash build.sh --pkg --soc=ascend910_93 -j16  # Compile all operators
./build_out/cann-ops-transformer-*linux*.run --install-path=/<specified path>
source <specified path>/set_env.sh
```

---

**Parameter description**:

| Parameter | Default Value | NOTE |
|------|--------|------|
| `--src` | - | Official GLM-5.3-Flash-BF16 weights |
| `--dst` | - | Output directory (self-contained bf16 HF checkpoint) |
| `--num-hidden-layers` | **None** | Number of reserved language model layers; at least 4 layers are recommended, and the KDA+DSA structure must be included |
| `--n-routed-experts` | **None** | Number of reserved experts; must be divisible by `expert_parallel_size` |

`--num-hidden-layers` and `--n-routed-experts` **have no default values** and must be passed explicitly through the command line.

**Description**:

- The conversion is completed on a single-process CPU and **streams the source shards on demand**: only the reserved layers and experts are loaded (4 layers + 64 experts require only tens of GiB of host memory), instead of loading the entire model;
- The conversion automatically completes fp8→bf16 dequantization (by 128x128 block scale), **the concatenation from the official unfused layout to the fused layout of this repository** (q/k/v → `qkv_proj`, `q_conv1d/k_conv1d/v_conv1d` → `conv1d`, `gate/up` → `gate_up_proj`, per-expert weights → fused expert tensors, `hc_attn_*/hc_ffn_*` → `attn_hc.*/ffn_hc.*`), layer truncation (synchronously trimming `layer_types` / `mlp_layer_types` / `indexer_types`), expert trimming, and cleans up `quantization_config` in config.json, with tokenizer/processor files copied along;
- Before the conversion ends, `load_state_dict(strict=True)` is used to verify that all weights have been loaded from the source checkpoint; if a parameter is not converted/mapped, an error is reported directly instead of silently storing it as random initialization;
- The Vision tower and the multimodal fusion structure remain unchanged;
- On the training side, there is no need to manually modify the layer/expert count fields in `config.json`, nor to manually clear `quantization_config` (which would cause fp8 tensors to be loaded as bf16 garbage data).

---

## Dataset Preparation and Processing

- Train with the **geo3k dataset**: refer to [Data Construction for VL Models · Using Real Datasets](../../docs/en/training/geo3k_finetune_guide.md)

## Training

### 1. Configuration Parameters

The training configuration file is [config.yaml](./config.yaml).

[Model path configuration]

Point `model_name_or_path` and `tokenizer_name_or_path` to the weight path:

```yaml
model:
  model_name_or_path: "zai-org/GLM-5.3-Flash-BF16"
  tokenizer_name_or_path: "zai-org/GLM-5.3-Flash-BF16"
  torch_dtype: "bf16"
```

**Description**: The code repository already includes the model implementation file `fsdp_turbo/models/glm5_next` adapted to FSDPTurbo, so no additional download or replacement is needed.

[Data configuration]

Modify the data path in `config.yaml` according to the actual situation:

```yaml
data:
  dataset_path: "/path/to/dataset.json"
  max_seq_length: 2048
  is_multimodal: true
```

[Checkpoint saving configuration]

```yaml
checkpoint:
  output_dir: "./output/GLM-5.3-Flash-BF6"
  save_steps: 10000
  save_optim: true
  load_optim: true
  resume_from_checkpoint: null   # Point to the checkpoint to be restored when resuming training
```

[Description of main configuration items]

| Configuration Item | Configuration Path | Parameter Description | Value |
|--------|----------|----------|------|
| `expert_parallel_size` | `distributed` | EP expert parallelism; a value of 1 indicates disabled, and it only takes effect for MoE models | Default `16` |
| `ulysses_parallel_size` | `distributed` | Ulysses CP sequence parallelism; when only it is enabled, both MLA/DSA and KDA use Ulysses | Default `1` |
| `kcp_parallel_size` | `distributed` | KCP state parallelism; when greater than 1, MLA/DSA use KV-AllGather + matrix absorption, and KDA uses KCP. It shares the same domain as `ulysses_parallel_size` and must be equal when enabled simultaneously | Default `1` |
| `kda_implementation` | `model` (config.json) | KDA implementation selection | `triton` / `eager` |
| `causal_conv1d_implementation` | `model` (config.json) | KDA short convolution implementation selection | `triton` / `eager` |
| `dsa_implementation` | `model` | DSA attention implementation selection | `sfa` / `dense` |
| `indexer_implementation` | `model` | DSA indexer implementation selection | `triton` / `eager` |
| `npu_fused_attention` | `model` | NPU fused attention switch (MLA/DSA text attention and vision tower) | Default `1` |
| `use_fused_clipped_swiglu` | `model` | The expert MLP gated activation uses the CANN fused clipped SwiGLU single operator (clamp + `silu(gate) * up`); when disabled, it falls back to the eager clamp + silu combination | Default `false` |
| `recompute` | `memory` | Recomputation switch; when enabled, it saves device memory occupation | Default `true` |
| `chunk_loss` | `memory` | chunk loss switch; it must be used together with `chunk_loss_size` | Default `true` |

[Single-node run configuration]

The startup script [run.sh](./run.sh) is configured for a single node with 16 cards by default:

```shell
NNODES=1
GPUS_PER_NODE=16
MASTER_ADDR=127.0.0.1
MASTER_PORT=29500
NODE_RANK=0
```

To change to another number of cards, `GPUS_PER_NODE` and `distributed.expert_parallel_size` must be adjusted synchronously (the number of experts must be divisible by the EP parallelism).

[Multi-node run configuration]

Use [run_multinode.sh](./run_multinode.sh) to statically assign ranks through the `HOSTS` list (master first), and all nodes execute the same command:

```shell
MASTER_ADDR=10.0.0.1 HOSTS=10.0.0.1,10.0.0.2 bash run_multinode.sh
```

### 2. Start Training

After completing the environment installation, checkpoint conversion, and data path configuration, execute:

```shell
cd FSDPTurbo
bash examples/glm5.3_flash/run.sh
```

The training log is written to `examples/glm5.3_flash/log/train_glm53flash.log` by default.

`run.sh` / `run_multinode.sh` have already added the repository root directory to `PYTHONPATH`. If starting manually with
`python examples/glm5.3_flash/train.py`, it must be added manually; otherwise `import fsdp_turbo`
will fall back to the old copy installed in site-packages (whose configuration validation and modeling are inconsistent with this repository):

```shell
PYTHONPATH=$PWD torchrun ... train.py --config examples/glm5.3_flash/config.yaml
```

The `distributed.cp_plan.ulysses_function_patches` / `kcp_function_patches` in the configuration
must be explicitly written as `[]` (the CP forward of GLM-5.3-Flash is built into the modeling), and must not be left empty.

---

## Recommendations for Long Sequence and Parallel Configuration

The CP forward of GLM-5.3-Flash is already built into the model implementation (`Glm5NextModel` / `Glm5NextTextAttention` / `Glm5NextTextLinearAttention`), so no additional patch configuration is needed to enable CP.

**Enabling `kcp_parallel_size > 1` enters the KV-AllGather + KCP mode:**

- **MLA/DSA layers**: the sequence remains a contiguous shard, and each layer only all-gathers the compressed KV latent (`kv_lora_rank`), folds `W_UK`/`W_UV` into the query, and then performs a single `npu_sparse_flash_attention` on the causal prefix of the local rank; neither the query nor the output is communicated. It requires `dsa_implementation: "sfa"`; the dense path falls back to Ulysses.
- **KDA linear attention layers**: they use KCP state parallelism, where each rank keeps all heads and its local sequence shard, and the convolution halo and delta-rule recurrence state are passed across ranks by the kernel.

When only `ulysses_parallel_size > 1` is set, both types of layers use the Ulysses head/sequence all-to-all; the two describe the same CP domain and must be equal when enabled simultaneously.

Prerequisites for the KV-AllGather path: `data.batch_size = 1`, `dsa_implementation: "sfa"`, the model pads the fused sequence to `cp_size * index_kpool` (the local length of each rank must be an integer multiple of `index_kpool`), and cache and left padding are not supported. Under contiguous sharding, the later the rank, the longer its causal prefix, and the theoretical worst-case DSA indexer score is about 2 times the average.

Recommended configurations for different sequence lengths (the `model` section of `config.yaml`; chunk loss is in the `memory` section):

**Sequence length <= 256K**:
It is recommended to enable Ulysses CP

```yaml
model:
  indexer_implementation: "triton"
  dsa_implementation: "sfa"

ep_plan:
  dispatcher: "custom_ep_forward_fused"

memory:
  chunk_loss: true
  chunk_loss_size: 8192
```

**Sequence length >= 512K** (the `[B, S, NH, P]` fp32 score tensor and dense mask of the eager indexer will both OOM, so the SFA path must be switched to):
It is recommended to enable kcp + kvallgather-cp

```yaml
model:
  indexer_implementation: "triton"
  dsa_implementation: "sfa"
  npu_fused_attention: 1

ep_plan:
  dispatcher: "chunkmoe"
  moe_chunk_size: 4096
  chunk_moe_recompute: true

memory:
  chunk_loss: true
  chunk_loss_size: 8192
```

**Performance optimization configuration**:

- [Recomputation](../../docs/en/features/recompute.md):

```yaml
memory:
  recompute: true   # true indicates enabled, false indicates disabled
  recompute_plan:
    # Vision tower (runs on the full sequence under Ulysses CP).
    - model.visual.blocks.{*}
    # LM decoder layers (run on the local CP shard; one unit per layer).
    - model.language_model.layers.{*}
```

- [chunk loss](../../docs/en/features/chunk_loss.md):

```yaml
memory:
  chunk_loss: true          # true indicates enabled, false indicates disabled
  chunk_loss_size: 8192      # When computing loss, split the seq dimension into small chunks of size chunk_loss_size for computation
```

No additional switch is needed when enabled simultaneously with CP: the model forward of GLM-5.3-Flash has a built-in CP chunk loss path (global label shift + cross-rank normalization), and `memory.chunk_loss: true` can be directly combined with CP.

---

## Environment Variable Declaration

| Environment Variables | Description | Value Description |
|----------|------|----------|
| `ASCEND_LAUNCH_BLOCKING` | Debug switch for synchronous execution of NPU operators | Default `0` |
| `TASK_QUEUE_ENABLE`      | Controls the level of task_queue operator dispatch queue optimization | `0`: disabled<br>`1`: enable Level 1 optimization<br>`2`: enable Level 2 optimization |
| `CPU_AFFINITY_CONF`      | Controls the processor affinity of CPU-side operator tasks, i.e., sets task core binding | Set to `0` or unset: indicates that the core binding feature is not enabled<br>`1`: indicates coarse-grained core binding is enabled<br>`2`: indicates fine-grained core binding is enabled |
| `HCCL_CONNECT_TIMEOUT`   | Limits the timeout waiting time for socket connection establishment between different devices | Must be configured as an integer, with a value range of `[120,7200]`, a default value of `120`, and a unit of `s` |
| `PYTORCH_NPU_ALLOC_CONF` | Controls the cache allocator behavior | `expandable_segments:<value>`: enables the memory pool expandable segment feature, i.e., the virtual memory feature |
| `MULTI_STREAM_MEMORY_REUSE` | Configures whether multi-stream memory reuse is enabled | `0`: disable multi-stream memory reuse<br>`1`: enable multi-stream memory reuse |
| `TRITON_ALWAYS_COMPILE`  | Controls whether Triton operators are always recompiled | `0`: do not recompile when the compilation cache is hit<br>`1`: force recompilation on every run (generally used for operator debugging) |

---

## Notes

1. The CANN path in the startup script is an example environment path and must be changed to the actual path of the current node before use.
2. The default configuration uses 16-card single-node training. Before running, check `npu-smi info` to avoid occupying other users' tasks.
3. `dsa_implementation: "sfa"` depends on `torch_npu.npu_sparse_flash_attention`; if the current TorchNPU does not support this interface, switch to `dense` first for functional verification.
4. After the image tokens of multimodal samples are expanded, the actual sequence length may exceed `max_seq_length`. When configuring long sequence training, reserve a sufficient length budget for multimodal tokens.
