# 模型使用导读

FSDPTurbo提供端到端的大语言模型训练方案，涵盖分布式预训练与分布式微调。

在 [快速入门](./quick_start_fsdpturbo.md) 中，用户可以基于Qwen3.5-27B模型快速掌握大语言模型的预训练和微调任务，下表详细介绍了FSDPTurbo的模型使用方法。

**表1**模型训练方案及使用说明

| 分类 | 内容 | 使用场景 | 说明 |
|---|---|---|---|
| 预训练 | [大模型分布式预训练](./pretrain/pretrain.md) | 基于大规模无标签语料进行模型离线预训练 | FSDPTurbo直接加载HuggingFace格式权重，无需离线权重转换，dtype转换由训练脚本按`torch_dtype`配置完成；数据启动时自动加载与Tokenize，无需预处理。 |
| 微调 | [模型微调](./finetune/finetune.md) | 基于预训练模型，使用指令/对话数据进行全参数微调 | 模型规模、序列长度、batch size和并行规模需要根据设备数量及显存容量进行调整。 |

## 训练流程总览

FSDPTurbo的训练流程如下：

1. **编写训练入口**（`train.py`）：使用Transformers原生方式加载模型，通过`FSDPTurbo(config, model)`应用并行化。
2. **编写训练配置**（`config.yaml`）：配置模型路径、优化器、数据集、并行策略与内存优化。
3. **编写启动脚本**（`run.sh`）：通过`torchrun`拉起分布式训练。

核心代码：

```python
import torch
from transformers import AutoModelForCausalLM

from fsdp_turbo.fsdp_turbo import FSDPTurbo
from fsdp_turbo.fsdp_turbo_config import load_config_from_yaml
from fsdp_turbo.training.trainer import BaseTrainer


class MyTrainer(BaseTrainer):
    def build_model(self):
        model = AutoModelForCausalLM.from_pretrained(
            self.config.model.model_name_or_path,
            torch_dtype=torch.bfloat16,
        )
        return FSDPTurbo(self.config, model)   # 一行代码应用并行化


config = load_config_from_yaml("config.yaml")
trainer = MyTrainer(config=config)
trainer.setup()
trainer.train()
```

## 优化器配置

公共学习率、权重衰减和训练控制项位于`optimizer`。需要组合多个优化器（例如Muon加AdamW）时，在`optimizer.optimizers`下按名字列出，每个条目的`type`选择实现，其余键作为构造函数参数；`lr`、`weight_decay`是条目未设置时的默认值。`type: Muon`、`type: AdamW`的全部可配字段及默认值见`fsdp_turbo/fsdp_turbo_config.py`中的`MuonOptimizerConfig`、`AdamWOptimizerConfig`，写错字段名会在加载配置时报错。例如开启两者的状态交换：

```yaml
optimizer:
  lr: 1.0e-4
  weight_decay: 0.01
  optimizers:
    muon:
      type: Muon
      momentum: 0.95
      ns_steps: 5
      swap: true
    adamw:
      type: AdamW
      betas: [0.9, 0.95]
      swap: true
```

不写`optimizers`时沿用`optimizer_type`、`adam_beta1`、`adam_beta2`、`adam_epsilon`的原有方式，`optimizer_type: AdamWSwap`仍使用原有交换实现。自定义优化器同样写成`optimizers`条目，并用`optimizer.routes`指定参数。完整字段与参数归属规则见[Muon优化器](../features/muon.md)。

## 与Transformers原生训练的差异

FSDPTurbo与HuggingFace Transformers原生训练的主要差异：

- **并行化**：通过`FSDPTurbo(config, model)`自动应用FSDP2/TP/EP/CP多维并行，无需手动编写分布式代码。
- **配置方式**：通过YAML配置文件统一管理训练参数与并行策略。
- **数据加载**：内置基于HuggingFace `datasets`的数据加载器，支持纯文本与多模态对话数据。
- **训练流程**：提供`BaseTrainer`封装训练循环，包含断点续训、梯度裁剪、日志监控等能力。

## 典型训练场景

- **Dense模型训练**：Qwen3.5-27B等Dense模型，配置FSDP2 + TP + Ulysses CP + 重计算。
- **MoE模型训练**：Qwen3.5-35B-A3B等MoE模型，在Dense基础上增加EP + EFSDP。
- **多模态模型训练**：Qwen3.5等多模态模型，通过`is_multimodal`与对话列配置加载图文数据。
- **在线打包（online packing）**：启动期把多条多模态样本合并为packed-TND记录，通过`data.pack_online`开启，详见[在线打包](../features/online_packing.md)。

## 数据与在线打包配置

数据加载配置项在`FSDPTurboConfig.__post_init__`的`validate_data_config`中校验。

| 配置项 | 默认值 | 说明 |
|---|---|---|
| `data.pack_online` | `false` | 启动期构建pack plan，不落盘；对应Megatron `--pack` |
| `data.max_documents_per_pack` | `0` | 单个pack最多文档数，`0`表示不限 |
| `data.pack_oversized_policy` | `"error"` | 超长文档策略：`error`报错，`skip`跳过，`truncate`截断到`max_seq_length` |
| `data.balance_sample_lengths` | `false` | 当每个data rank的`batch_size`为大于1的整数时，在同一个全局microbatch内均衡有效token数 |
| `data.sample_length_column` | `null` | 样本长度均衡使用的可选预计算token数列 |

`data.pack_online: true`要求`data.is_multimodal: true`且`data.sfa_layout: "TND"`；
`data.max_documents_per_pack`必须是非负整数；`data.pack_oversized_policy`只能是
`error`、`skip`或`truncate`。完整行为与限制见[在线打包](../features/online_packing.md)。

样本长度均衡适用于未打包的数据，详见[样本长度均衡](../features/sample_length_balancing.md)。

详见 [模型支持列表](../models/supported_models.md) 与 [模型适配指南](../develop/model_adaptation.md)。

DeepSeek-V4.1在`data.sfa_layout: "TND"`时可同时开启`memory.chunk_loss: true`，
通过`memory.chunk_loss_size`控制输出头每块的token数。标签按完整打包流移位、屏蔽文档边界并全局归一化，
支持不等长CP分片及全忽略标签；padding标签须由上游数据处理设为`-100`。
该组合可同时启用Block级重计算，须设置`flatten_inputs: true`、`early_stop: false`，且重计算范围不能包含head或根模块。详见[分块损失计算](../features/chunk_loss.md)和[激活重计算](../features/recompute.md)。

EP 通信方式通过 `distributed.ep_plan.dispatcher` 选择（默认 `all2all`）；融合算子通过
`use_fused_ops` 控制（默认 `true`）。
无效 dispatcher 在配置初始化时直接报错，详细用法见 [专家并行](../features/expert_parallel.md)。
昇腾使用MoonEP时，可在`distributed.ep_plan.moonep_config`中按算子设置`*_use_udma`，例如`dispatch_use_udma: true`。各开关默认关闭。

DeepSeek-V4.1的Engram后端通过 `ops.engram_gate` 选择：`eager`（默认）、
`pypto` 或 `tilekernels`，配置初始化时拒绝其他取值。该参数替代
`model.use_fused_engram` 和 `model.tilekernels.engram_gate`，三种实现互斥。
原生KV-AllGather CP要求使用 `eager`。迁移方式和TileKernels输入约束见
[TileKernels Engram Gate](../features/tilekernels.md#engram-gate)。

Kimi K3的Hybrid P2P通过`distributed.cp_plan.kda_backend: hybrid_p2p`开启，
`distributed.ulysses_parallel_size`与`distributed.kda_p2p_parallel_size`分别设置Ulysses和P2P并行度，完整CP大小为两者之积。
`kda_p2p_parallel_size`默认为1，Hybrid P2P的`kcp_parallel_size`保持1。
使用Ulysses或KCP时，`kda_p2p_parallel_size`保持1，配置示例见 [上下文并行](../features/context_parallel.md)。
开启 `memory.recompute` 后，可在 `memory.recompute_plan` 中使用模块列表或结构化配置。
使用算子重放时，通过 `op_replay_scopes` 指定缓存范围和可选的 `quantizer`，并通过 `memory.swap_plan` 配置交换容量和预取。详见 [激活重计算](../features/recompute.md)。
设置`memory.recompute_plan.swap_inputs: true`可交换`apply_modules`指定的checkpoint边界输入。输入交换和算子重放共用`memory.swap_plan`。详见 [激活重计算](../features/recompute.md)。
MiniMax-M3.1-Flash的稀疏注意力与Lightning Indexer调优项通过`model.minimax_plan`配置，包含`index_chunk_size`（默认`2048`，必须为正整数）、`enable_msa_fast_opt`（默认`true`）、`enable_skip_fa_indexer`（默认`false`）、`enable_fa_build_block_mask`（默认`false`）、`enable_indexer_bf16`（默认`false`）、`msa_direct_fwd_cache_layer_num`（默认`0`）及可选`index_topk_blocks`（默认`null`，设置时按模型上限截断）。

量化通过 `quantization.quantization_plan.converters` 选择，例如
`quantize.linear.w4a16`、`quantize.moe.w4a16`。W4A16 固定使用
`block_size: 32`，专家权重布局由 `extra_args.weight_layout` 指定。
`FSDPTurboConfig.validate_quantization_config` 在初始化时完成校验并计算重计算标记。
模型先量化，再通过 `expert_parallelize_modules` 包装独立的专家计算方法；
标准 EP 无需二次量化。配置示例和限制见 [量化训练](../features/quantization.md)。
设置`memory.swap_activation: true`并选择`memory.swap_activation_plan.impl: stash`，可通过`apply_modules`选择激活交换范围。所有可交换张量均进入共享缓存；设置`memory.swap_plan.eviction_policy: size_order`可在容量压力下优先换出大payload，小张量同样受容量管理。该策略与`fifo`（默认）、`belady`并列，需配合大于0的`keep_rate`保留候选张量以体现选择差异。该模式仅支持`memory.swap_backend: local`，与输入交换、算子重放共享`memory.swap_plan`配置的缓存，并由`FSDPTurbo.on_step_end()`统一结束迭代。详见[激活值交换](../features/swap_activation.md)。

设置`distributed.vocab_parallel_size > 1`并在`distributed.vp_plan.apply_modules`中指定嵌入层后，VP按DTensor的`Shard(0)`切分词表。只满足其中一项时会给出警告并跳过VP。末尾分片可能较短或为空，权重与断点均使用原始词表行数，输入ID范围为`[0, num_embeddings)`。

设置`distributed.vp_plan.host_by_cpu: true`可将不使用`padding_idx`的可训练词表及Adam状态保留在主机。V-FSDP大小为1，VP切行，VDP复制相同的窗口，VP与VDP大小的乘积等于进程总数。副本在裁剪或更新前按行汇总梯度。`meta`主机词表需在查表前由模型初始化或从断点加载。查表仍使用all-to-all，Trainer自动对命中行应用SparseAdam，并将稀疏梯度计入全局裁剪。未命中行的权重及状态保持原值，该更新不对词表应用AdamW权重衰减。

CPU词表默认启用请求端去重（`dedup`）、设备端跨microbatch合并梯度（`device_merge`）和侧流异步回传梯度（`async_offload`），可分别关闭。`device_merge: true`时保留各microbatch的设备梯度，在裁剪或更新前统一排序合并，再回传唯一行；关闭时可设置`device_sort: true`，对每次回传的行排序，跨microbatch合并仍在CPU执行。`device_sort`默认关闭，与MM一致。启用`prefetch: true`后，各rank可提前调用`finish = embedding.vp_prefetch(ids)`，消费时调用一次`finish()`。此时开启`prefetch_split`会将第二次all-to-all推迟到消费时执行。主机词表关闭预取时，`prefetch_split`不起作用。设备词表要求`prefetch`和`prefetch_split`均关闭。各rank必须以相同顺序发起并完成集合通信。

SparseAdam复用PyTorch稀疏更新公式，动量通过`zeros_like(param)`创建，dtype与词表参数一致，与MM保持一致。
