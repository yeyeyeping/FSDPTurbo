# GLM-5.2训练示例

本目录提供GLM-5.2（Transformers `glm_moe_dsa`）的FSDP2训练示例。模型结构为
MLA注意力 + DSA稀疏注意力索引器 + DeepSeek风格sigmoid路由MoE（256路由专家 +
1共享专家）。

默认[`config.yaml`](./config.yaml)按**128 NPU（16节点 × 8卡）、512k序列长度**
组织，开启以下能力：

- FSDP2全分片（`fully_shard_parallel_size: 128`）
- 原生KV-AllGather上下文并行（`kv_allgather_parallel_size: 64`，`cp_plan.kv_allgather_native: true`）
- 专家并行 + 专家FSDP（`expert_parallel_size: 64`、`expert_fully_shard_parallel_size: 2`，all2all dispatcher）
- 激活重计算与激活交换（`memory.recompute`、`memory.swap_activation`）
- NPU融合算子（sparse flash attention、lightning indexer、grouped matmul）

## 目录结构

```text
glm5_2/
├── README.md    # 本文档
├── config.yaml  # 训练配置（默认被run.sh使用）
├── run.sh       # 启动脚本（环境变量驱动）
└── train.py     # GLM-5.2 Trainer与入口
```

## 模型文件准备

`config.yaml`中的`model.model_name_or_path`默认指向`./GLM-5.2`。把GLM-5.2
的`config.json`、tokenizer文件（`tokenizer.json`、`tokenizer_config.json`等）
放到该目录即可。

默认`model.load_pretrained_weights: false`：模型按config在meta device上随机初始化，
不需要权重分片，适合功能验证与小规模调试。需要加载真实权重时：

```yaml
model:
  model_name_or_path: "./GLM-5.2"   # 目录中需包含safetensors/bin权重分片
  load_pretrained_weights: true
```

GLM-5.2的建模代码位于`fsdp_turbo/models/glm/glm52/`。训练入口从模型目录读取配置，模型类由仓库提供。

`config.json`里的`n_routed_experts`必须能被
`distributed.expert_parallel_size`整除。

## 数据准备

`data.dataset_path`默认指向`./data/len_524288/data.jsonl`，每行一个JSON：

```json
{"text": "..."}
```

其余字段由`data.text_column`、`data.max_seq_length`控制。`data.batch_size`
固定为1（CP要求微批为1）。

## 启动训练

脚本通过环境变量描述集群，单机与多机使用同一个`run.sh`。

```bash
# 单机8卡
NNODES=1 NODE_RANK=0 GPUS_PER_NODE=8 MASTER_ADDR=127.0.0.1 bash run.sh

# 多机：每个节点执行同一条命令，只有NODE_RANK不同
NNODES=2 NODE_RANK=0 GPUS_PER_NODE=8 MASTER_ADDR=192.168.1.10 bash run.sh
NODE_RANK=1 MASTER_ADDR=192.168.1.10 bash run.sh
```

注意`config.yaml`的`distributed`段按world=128配置（1×128×1 = 128、
1×2×64 = 128、2×64×1×1 = 128）。节点数或单机卡数变化时，需要同步调整
`fully_shard_parallel_size`、`kv_allgather_parallel_size`、`expert_parallel_size`
等字段，使各并行维度乘积一致。

### 环境变量

| 变量 | 默认值 | 说明 |
|---|---|---|
| `NNODES` | `16` | 节点数 |
| `GPUS_PER_NODE` | `8` | 每节点NPU数 |
| `NODE_RANK` | `0` | 当前节点序号（每台机器不同） |
| `MASTER_ADDR` | `127.0.0.1` | rank 0节点地址 |
| `MASTER_PORT` | `6605` | torchrun通信端口 |
| `CONFIG_FILE` | `config.yaml` | 配置文件名（相对本目录） |
| `CANN_DIR` | `/usr/local/Ascend` | CANN安装目录（用于source set_env.sh） |
| `LOG_DIR` / `LOG_PATH` | `./logs` | 日志目录与完整日志路径 |

`run.sh`会把仓库根目录（`SCRIPT_DIR/../..`）加入`PYTHONPATH`，并在本目录下执行
`train.py`，因此输出目录（`./output/glm5_2`、`./profile`、`./memory_snapshot`）
都相对本目录。

多网卡机器请按需自行设置网卡环境变量，例如：

```bash
export GLOO_SOCKET_IFNAME=enp35s0f2
export HCCL_SOCKET_IFNAME=enp35s0f2
```

## 关键配置说明

### 上下文并行（KV-AllGather）

GLM-5.2在`Glm52Attention`内原生实现KV-AllGather，不需要函数替换：

```yaml
distributed:
  kv_allgather_parallel_size: 64
  ulysses_parallel_size: 1
  cp_plan:
    kv_allgather_native: true
    kv_allgather_function_patches: []
    ulysses_function_patches: []
```

要求`data.max_seq_length`能被`2 * kv_allgather_parallel_size * ulysses_parallel_size`
整除（当前为524288 / 128 = 4096）。

GLM-5.2的KV-AllGather也可与Ulysses组合，三种模式（仅Ulysses / 仅KV-AllGather / 组合）
共用一套配置，平衡嵌套切分机制与组合约束见
[`docs/zh/features/context_parallel.md`](../../docs/zh/features/context_parallel.md)的
"Ulysses × KV-AllGather组合"一节。组合模式示例（8机64卡、512k、CP=32）：

```yaml
distributed:
  fully_shard_parallel_size: 64
  kv_allgather_parallel_size: 16
  ulysses_parallel_size: 2
  expert_parallel_size: 32
  cp_plan:
    kv_allgather_native: true
    ulysses_function_patches: []
    kv_allgather_function_patches: []
```

参考配置：[`config.yaml`](./config.yaml)（纯KV-AllGather）；组合模式同时设置
`kv_allgather_parallel_size > 1`与`ulysses_parallel_size > 1`即可。

若开启`indexer_loss_coeff > 0`，建议`U ∈ {1, 2}`：此时`H/U`为64或32，
fused indexer KL loss kernel支持；`U=4`时`H/U=16`会退回eager fallback，长序列
显存开销较大。

### 专家并行

```yaml
distributed:
  ep_plan:
    apply_modules: ["model.layers.{*}.mlp.experts"]
    dispatcher: "all2all"      # 也可用mc2 / chunkmoe / allgather / domino
    fixed_router: true         # 调试用：确定性轮转路由
    apply_efsdp_modules: ["model.layers.{*}.mlp.experts"]
```

`dispatcher`支持`all2all` / `allgather` / `chunkmoe` / `mc2` / `domino`；
`fixed_router`只在`expert_parallel_size > 1`时生效，用于跑通通信路径。

### Chunk loss

`memory.chunk_loss: true` + `memory.chunk_loss_size: 1024`让LM head与
交叉熵按序列分块执行，避免物化`[local_seq, vocab]`的logits。GLM-5.2的该实现
与上下文并行兼容（标签在全局移位，并按CP组归一化）。默认配置关闭该项。

### 显存优化

`memory.recompute`（按层重计算）与`memory.swap_activation`（激活卸载到host）
默认开启。FSDP预取的默认接线（`num_to_forward_prefetch` /
`num_to_backward_prefetch`）与层执行顺序一致。

### 显存快照

`run.memory_snapshot.enable: true`可按步采集分配器历史用于显存分析，详见
[`docs/zh/features/memory_snapshot.md`](../../docs/zh/features/memory_snapshot.md)。

## 常见问题

- **`source set_env.sh`失败**：通过`CANN_DIR`指向实际CANN安装目录。
- **端口冲突**：设置`MASTER_PORT`。
- **多机选错网卡**：显式设置`GLOO_SOCKET_IFNAME` / `HCCL_SOCKET_IFNAME`。
- **显存不足**：降低`kv_allgather_parallel_size`，或提高
  `expert_fully_shard_parallel_size`。
- **日志**：默认写入`./logs/glm5_2_node<rank>_<时间>.log`。
