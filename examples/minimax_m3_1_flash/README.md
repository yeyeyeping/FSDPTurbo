# MiniMax-M3.1-Flash 训练示例

本目录提供MiniMax-M3.1-Flash在FSDPTurbo上的多模态训练示例。
M3.1-Flash使用MiniMax稀疏注意力架构，包含Lightning Indexer、块稀疏注意力、MoE和视觉塔。

| 文件 | 作用 |
|------|------|
| [`train.py`](./train.py) | 注册模型、加载权重、应用FSDPTurbo并行并启动训练 |
| [`config.yaml`](./config.yaml) | 单机8卡FSDP+EP默认配置 |
| [`run.sh`](./run.sh) | `torchrun`启动脚本 |

## 模型命名说明

FSDPTurbo使用的主配置名称为：

```text
model_type = minimax_m3_1_flash
architectures = MiniMaxM31FlashSparseForConditionalGeneration
```

因此：

- 用户示例目录使用权重版本名`examples/minimax_m3_1_flash/`。
- 可复用模型代码位于`fsdp_turbo/models/minimax/minimax_m3_1_flash/`。
- Transformers注册名、`model_type`和`architectures`统一使用M3.1-Flash名称。

已发布权重如果仍声明旧的共享架构配置名，注册函数会通过兼容别名加载，不需要修改权重文件。

## 环境准备

建议使用与其他FSDPTurbo示例一致的环境：

- PyTorch 2.10.0
- torch_npu 2.10.0
- torchvision 0.25.0
- Transformers 5.12.0或5.16.1
- 支持MiniMax MSA的CANN（仅在启用`minimax_m3_msa`时需要）

## 模型代码加载

`train.py`先调用`register_minimax_m3_1_flash()`，把`MiniMaxM31FlashConfig`、
`MiniMaxM31FlashSparseForConditionalGeneration`和`minimax_m3_msa`注意力实现注册到Transformers。
随后通过`AutoModelForImageTextToText`加载仓库内的modeling，不依赖模型目录中的远程modeling。

模型config由`MiniMaxM31FlashSparseForConditionalGeneration.overwrite_transformer_config`生成：

- 文本模型按`model.attn_implementation`选择注意力实现。
- 文本模型启用`minimax_m3_msa`时，视觉塔自动使用`flash_attention_2`。
- 配置通过`local_files_only=True`读取，因此`model.model_name_or_path`必须是本地目录。

processor随模型目录发布，`train.py`使用`trust_remote_code=True`加载。

## 权重准备

`model.model_name_or_path`应指向MiniMax-M3.1-Flash的本地权重目录。

官方M3.1-Flash权重为量化格式：

- 路由专家：NVFP4。
- 其他线性层：MXFP8。

反量化和HF->DCP转换由[FSDPTraining](https://gitcode.com/Ascend/FSDPTraining)的`examples/minimax_m3_1_flash`提供。

## 数据集准备

使用多模态图文数据：

```json
[
  {
    "messages": [
      {"role": "user", "content": "<image>What is in the picture?"},
      {"role": "assistant", "content": "A red circle on a light background."}
    ],
    "images": ["img_000.jpg"]
  }
]
```

在`config.yaml`中修改`data.dataset_path`。

## 配置与启动

默认配置面向单机8卡。主要配置如下：

默认示例使用 2048 的序列长度，便于快速跑通。60 层、16K 序列的端到端训练配置由
[FSDPTraining](https://gitcode.com/Ascend/FSDPTraining) 的 `examples/minimax_m3_1_flash` 维护。

| 配置 | 说明 |
|------|------|
| `distributed.expert_parallel_size` | EP并行度。路由专家数为128，EP并行度必须整除128 |
| `distributed.fsdp_plan.apply_modules` | 视觉塔整体作为一个FSDP单元；投影层、词表、每个解码层和`lm_head`分别切分 |
| `distributed.ep_plan` | 专家使用`all2all`分发；`enable_ep_balance`支持`all2all`和`allgather` |
| `model.attn_implementation` | `flash_attention_2`（默认）、`minimax_m3_msa`、`sdpa`、`eager` |
| `model.minimax_plan` | Indexer分块与稀疏注意力调优项（见下文） |
| `memory.recompute_plan` | 对文本解码层和视觉层启用重计算 |

启动：

```bash
bash examples/minimax_m3_1_flash/run.sh
```

可覆盖的环境变量：

`CONFIG_FILE`、`GPUS_PER_NODE`（默认8）、`NNODES`、`NODE_RANK`、
`MASTER_ADDR`、`MASTER_PORT`、`NUM_HIDDEN_LAYERS`。

多机训练时，各节点使用相同配置，并分别设置`NNODES`、`NODE_RANK`和`MASTER_ADDR`。

## 注意力实现

`minimax_m3_msa`调用CANN的`minimax_sparse_attention_split_kv`：

- `head_dim`必须为128。
- Query头数与KV头数之比必须在1到16之间。
- CANN缺少对应算子时会明确报错。
- 该算子没有attention mask输入，因此含padding的批次会被拒绝。

本示例不支持序列packing。Lightning Indexer依赖`position_ids`判断因果可见性；
packing会让每个样本的`position_ids`重新从0开始，导致选块结果错误。

## 稀疏注意力与Indexer配置

通过`config.yaml`中的`model.minimax_plan`配置Lightning Indexer与稀疏注意力行为：
该段由MiniMax模型侧解析和校验，不属于通用`FSDPTurboConfig`字段。

| 字段 | 默认值 | 说明 |
|------|--------|------|
| `index_chunk_size` | `2048` | Indexer每次处理的query token数（必须为正整数），长序列下避免构造完整分数矩阵 |
| `enable_msa_fast_opt` | `true` | 开启`minimax_m3_msa`零同步CSR/BNKQ融合构造与重计算索引缓存 |
| `enable_skip_fa_indexer` | `false` | 在`flash_attention_2`路径下跳过不被消费的稀疏Indexer |
| `enable_fa_build_block_mask` | `false` | 在`flash_attention_2`路径下展开4D block mask |
| `enable_indexer_bf16` | `false` | Indexer使用原生BF16/FP16分块矩阵乘打分 |
| `msa_direct_fwd_cache_layer_num` | `0` | 激活重计算下直接缓存前向MSA输出的稀疏层数 |
| `index_topk_blocks` | `null` | 覆盖每个query选择的最大key block数（按模型上限截断） |
