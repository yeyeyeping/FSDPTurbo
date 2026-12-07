# GLM-5.2 Training Example

This directory provides an FSDP2 training example for GLM-5.2 (Transformers `glm_moe_dsa`). The model structure consists of MLA attention + DSA sparse attention indexer + DeepSeek-style sigmoid routing MoE (256 routing experts + 1 shared expert).

The default [`config.yaml`](./config.yaml) is organized for **128 NPUs (16 nodes × 8 cards), 512k sequence length**, and enables the following capabilities:

- FSDP2 full sharding (`fully_shard_parallel_size: 128`)
- Native KV-AllGather context parallelism (`kv_allgather_parallel_size: 64`, `cp_plan.kv_allgather_native: true`)
- Expert parallelism + expert FSDP (`expert_parallel_size: 64`, `expert_fully_shard_parallel_size: 2`, all2all dispatcher)
- Activation recomputation and activation swapping (`memory.recompute`, `memory.swap_activation`)
- NPU fused operators (sparse flash attention, lightning indexer, grouped matmul)

## Directory Structure

```text
glm5_2/
├── README.md    # This document
├── config.yaml  # Training configuration (used by run.sh by default)
├── run.sh       # Startup script (driven by environment variables)
└── train.py     # GLM-5.2 Trainer and entry point
```

## Model File Preparation

`model.model_name_or_path` in `config.yaml` points to `./GLM-5.2` by default. Place the `config.json` and tokenizer files (`tokenizer.json`, `tokenizer_config.json`, etc.) of GLM-5.2 in that directory.

By default, `model.load_pretrained_weights: false`: the model is randomly initialized on the meta device according to the config, and weight sharding is not required, which is suitable for functional verification and small-scale debugging. When real weights need to be loaded:

```yaml
model:
  model_name_or_path: "./GLM-5.2"   # The directory must contain safetensors/bin weight shards
  load_pretrained_weights: true
```

The modeling code of GLM-5.2 is located in `fsdp_turbo/models/glm/glm52/`. The training entry point reads the configuration from the model directory, and the model class is provided by the repository.

`n_routed_experts` in `config.json` must be divisible by `distributed.expert_parallel_size`.

## Data Preparation

`data.dataset_path` points to `./data/len_524288/data.jsonl` by default, with one JSON per line:

```json
{"text": "..."}
```

The remaining fields are controlled by `data.text_column` and `data.max_seq_length`. `data.batch_size` is fixed to 1 (CP requires a micro-batch of 1).

## Starting Training

The script describes the cluster via environment variables, and single-node and multi-node use the same `run.sh`.

```bash
# Single-node 8 cards
NNODES=1 NODE_RANK=0 GPUS_PER_NODE=8 MASTER_ADDR=127.0.0.1 bash run.sh

# Multi-node: each node executes the same command, only NODE_RANK differs
NODE_RANK=0 MASTER_ADDR=192.168.1.10 bash run.sh
NODE_RANK=1 MASTER_ADDR=192.168.1.10 bash run.sh
```

Note that the `distributed` section of `config.yaml` is configured for world=128 (1×128×1 = 128, 1×2×64 = 128, 2×64×1×1 = 128). When the number of nodes or the number of cards per node changes, `fully_shard_parallel_size`, `kv_allgather_parallel_size`, `expert_parallel_size`, and other fields must be adjusted accordingly so that the product of all parallelism dimensions remains consistent.

### Environment Variables

| Variable | Default | NOTE |
|---|---|---|
| `NNODES` | `16` | Number of nodes |
| `GPUS_PER_NODE` | `8` | Number of NPUs per node |
| `NODE_RANK` | `0` | Current node rank (different on each node) |
| `MASTER_ADDR` | `127.0.0.1` | Address of the rank 0 node |
| `MASTER_PORT` | `6605` | torchrun communication port |
| `CONFIG_FILE` | `config.yaml` | Configuration file name (relative to the current directory) |
| `CANN_DIR` | `/usr/local/Ascend` | CANN installation directory (used to source set_env.sh) |
| `LOG_DIR` / `LOG_PATH` | `./logs` | Log directory and full log path |

`run.sh` adds the repository root directory (`SCRIPT_DIR/../..`) to `PYTHONPATH` and executes `train.py` in the current directory, so the output directories (`./output/glm5_2`, `./profile`, `./memory_snapshot`) are all relative to the current directory.

For nodes with multiple network interface cards, set the network interface card environment variables as needed, for example:

```bash
export GLOO_SOCKET_IFNAME=enp35s0f2
export HCCL_SOCKET_IFNAME=enp35s0f2
```

## Key Configuration Description

### Context Parallelism (KV-AllGather)

GLM-5.2 natively implements KV-AllGather in `Glm52Attention`, and function replacement is not required:

```yaml
distributed:
  kv_allgather_parallel_size: 64
  ulysses_parallel_size: 1
  cp_plan:
    kv_allgather_native: true
    kv_allgather_function_patches: []
    ulysses_function_patches: []
```

`data.max_seq_length` must be divisible by `2 * kv_allgather_parallel_size * ulysses_parallel_size` (currently 524288 / 128 = 4096). It can also be combined with Ulysses (`ulysses_parallel_size > 1`); see [`docs/en/features/context_parallel.md`](../../docs/en/features/context_parallel.md).

### Expert Parallelism

```yaml
distributed:
  ep_plan:
    apply_modules: ["model.layers.{*}.mlp.experts"]
    dispatcher: "all2all"      # mc2 / chunkmoe / allgather / domino can also be used
    fixed_router: true         # For debugging: deterministic round-robin routing
    apply_efsdp_modules: ["model.layers.{*}.mlp.experts"]
```

`dispatcher` supports `all2all` / `allgather` / `chunkmoe` / `mc2` / `domino`; `fixed_router` takes effect only when `expert_parallel_size > 1`, and is used to verify the communication path.

### Chunk Loss

`memory.chunk_loss: true` + `memory.chunk_loss_size: 1024` makes the LM head and cross-entropy execute in sequence chunks, avoiding materializing the `[local_seq, vocab]` logits. This implementation in GLM-5.2 is compatible with context parallelism (labels are shifted globally and normalized by the CP group). This option is disabled in the default configuration.

### Device Memory Optimization

`memory.recompute` (layer-wise recomputation) and `memory.swap_activation` (offloading activations to host) are enabled by default. The default FSDP prefetch wiring (`num_to_forward_prefetch` / `num_to_backward_prefetch`) is consistent with the layer execution order.

### Device Memory Snapshot

`run.memory_snapshot.enable: true` can collect the allocator history per step for device memory analysis; see [`docs/en/features/memory_snapshot.md`](../../docs/en/features/memory_snapshot.md).

## FAQs

- **`source set_env.sh` fails**: point `CANN_DIR` to the actual CANN installation directory.
- **Port conflict**: set `MASTER_PORT`.
- **Wrong network interface card selected in multi-node**: explicitly set `GLOO_SOCKET_IFNAME` / `HCCL_SOCKET_IFNAME`.
- **Insufficient device memory**: reduce `kv_allgather_parallel_size`, or increase
  `expert_fully_shard_parallel_size`.
- **Log**: written to `./logs/glm5_2_node<rank>_<time>.log` by default.
