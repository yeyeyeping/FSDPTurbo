# 词表并行

FSDPTurbo面向超大词表嵌入表（如Qwen4-Exp的PLE n-gram表，~510亿参数）提供词表并行（Vocabulary Parallel，VP），将`nn.Embedding`的`[vocab, dim]`权重沿词表维（dim 0）切分到多个设备，token ID通过All-to-All通信分发到持有对应词表分片的设备上查表，使超大嵌入表**常驻设备且可训练**。VP是专家并行（EP）在嵌入表上的对应物：专家按专家维切分，嵌入表按词表维切分。

## 配置方法

在`distributed`段配置词表并行度与VP计划（以Qwen4-Exp PLE n-gram表为例）：

```yaml
distributed:
  vocab_parallel_size: 8
  vocab_fully_shard_parallel_size: 1
  vocab_data_parallel_size: 1
  vp_plan:
    apply_modules:
      - model.language_model.layers.{*}.ple.ple_embedding.ngram_embedding
```

完整训练示例见`examples/qwen3_8`。

## 参数说明

| 参数 | 说明 |
|---|---|
| `vocab_parallel_size` | 词表并行度，嵌入表按词表维切分到VP组 |
| `vocab_fully_shard_parallel_size` | 词表FSDP2（V-FSDP）并行度，对VP分片进一步全分片；不设置时自动按`world_size // (vocab_parallel_size × vocab_data_parallel_size)`计算 |
| `vocab_data_parallel_size` | 词表数据并行度 |
| `vp_plan.apply_modules` | 应用VP的模块列表，支持`model.language_model.layers.{*}`通配符，匹配目标必须是`nn.Embedding` |
| `vp_plan.apply_vfsdp_modules` | 应用V-FSDP的模块列表，默认与`apply_modules`相同 |
| `vp_plan.gradient_divide_factor` | 回传All-to-All的梯度除法因子，默认`WORLD_SIZE`（与FSDP对稠密参数的梯度平均语义一致） |

## 功能原理

1. **权重切分**：`vocab_parallelize_modules`将匹配到的嵌入权重沿词表维`Shard(0)`切分为DTensor，并记录各rank的词表区间`[start, end)`。对驻留主机的表（如经`/dev/shm`共享的PLE表），仅将本rank的分片搬上加速器，避免整表上卡导致OOM。
2. **All-to-All查表**：模块forward替换为all-to-all dispatcher：按token ID所属rank排序分组 → All-to-All分发ID → 各rank用本地分片`F.embedding`查表 → 可微分的All-to-All回传嵌入向量 → 逆排列恢复输入顺序。VP组同时充当数据并行组（各rank嵌入不同的token）。
3. **V-FSDP二级分片**：`vocab_fully_shard_modules`在VP分片之上叠加FSDP2全分片，单卡显存进一步降为`[vocab/(vp×vfsdp), dim]`，forward解分片只重组本rank的连续词表窗口，任何rank都不会物化整表。
4. **纯VP模式**：当`vocab_data_parallel_size × vocab_fully_shard_parallel_size == 1`时跳过fully_shard，VP参数保持在FSDP单元之外，混合精度转换与梯度除法改在回传All-to-All中完成。

VP使用独立的`vdp/vfsdp/vp` mesh，可与专家并行共存。`FSDPTurbo`在应用FSDP之前执行VP：V-FSDP模块由`vp_plan`接管（相关模块自动从`fsdp_plan.apply_modules`移除），纯VP模块自动加入`fsdp_plan.ignored_modules`，均无需手动调整FSDP计划。

## 模块要求

- 匹配目标必须是`nn.Embedding`。
- 不支持`nn.Embedding`的`max_norm`、`scale_grad_by_freq`与`sparse`选项。

## 注意事项

- **开启条件**：配置`vp_plan`要求`vocab_parallel_size > 1`，否则报错。不配置`vp_plan`时，超大嵌入表可回退到冻结的CPU卸载路径（如`ple_embedding_on_cpu`，表不可训练）。
- **并行度组合约束**：`vocab_data_parallel_size × vocab_fully_shard_parallel_size × vocab_parallel_size`必须等于总设备数。
- **与FSDP的关系**：VP模块不能被祖先FSDP单元接管，配置校验会自动处理模块归属，无需手动调整。
- **显存估算**：以~51B参数（bf16）的PLE表为例，`vp=8, vfsdp=1`时每卡约12.8GB参数量及对应优化器状态。

VP自动按行补齐，每个rank持有相同数量的物理行。输入ID范围为[0, num_embeddings)，DCP分片包含尾部填充行。

设置`distributed.vp_plan.host_by_cpu: true`可将不使用`padding_idx`的可训练词表及Adam状态保留在主机。V-FSDP大小为1，VP切行，VDP复制相同的窗口，VP与VDP大小的乘积等于进程总数。副本在裁剪或更新前按行汇总梯度。各rank应从相同权重分片或恢复DCP；meta表按嵌入层的标准正态分布初始化。查表仍使用all-to-all，Trainer自动对命中行应用SparseAdam，并将稀疏梯度计入全局裁剪。未命中行的权重及状态保持原值，该更新不对词表应用AdamW权重衰减。

CPU词表默认启用请求端去重（`dedup`）、设备端跨microbatch合并梯度（`device_merge`）和侧流异步回传梯度（`async_offload`），可分别关闭。`device_merge: true`时保留各microbatch的设备梯度，在裁剪或更新前统一排序合并，再回传唯一行；关闭时可设置`device_sort: true`，对每次回传的行排序，跨microbatch合并仍在CPU执行。`device_sort`默认关闭，与MM一致。启用`prefetch: true`后，各rank可提前调用`finish = embedding.vp_prefetch(ids)`，消费时调用一次`finish()`。启用`prefetch_split: true`时，第二次all-to-all在消费时执行。各rank必须以相同顺序发起并完成集合通信。

SparseAdam复用PyTorch稀疏更新公式，动量通过`zeros_like(param)`创建，dtype与词表参数一致，与MM保持一致。

### 优化器职责

`optimizer/cpu_sparse_optimizer.py`中的`VocabSparseAdam`更新主机词表的有效行并维护动量；`distributed/vocab_parallel/vocab_optimizer.py`中的`VocabOptimizer`组合已有dense优化器与稀疏优化器，统一提供调度器参数组、清梯度和DCP接口。`training/trainer.py`负责按参数类型创建它们。组合器本身不实现更新公式，也不额外创建CPU线程。仅有主机词表时直接使用`VocabSparseAdam`；未启用主机词表时仍使用原优化器。

`VocabOptimizer`仅作为VP内部的临时组合器，不从包入口导出；未来框架提供通用`MultiOptimizer`后，应切换到通用实现并删除该临时组合器。
