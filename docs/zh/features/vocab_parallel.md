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

- **开启条件**：`vocab_parallel_size > 1`且`vp_plan.apply_modules`非空时启用VP。只设置并行度或只指定模块时，会给出警告并沿用模型和普通FSDP的词表处理方式。
- **并行度组合约束**：网格中VDP、V-FSDP与VP的乘积等于进程总数。省略V-FSDP时，VDP与VP的乘积必须为正且能整除进程总数。例如12个进程配置VP为4、VDP为2时无法划分，配置VDP为3时可推导出V-FSDP为1。显式设置V-FSDP时，网格按V-FSDP和VP的乘积推导VDP。
- **与FSDP的关系**：VP模块不能被祖先FSDP单元接管，配置校验会自动处理模块归属，无需手动调整。
- **显存估算**：以~51B参数（bf16）的PLE表为例，`vp=8, vfsdp=1`时每卡约12.8GB参数量及对应优化器状态。

VP按DTensor的`Shard(0)`切分词表，末尾分片可能较短或为空。权重与断点均使用原始词表行数，输入ID范围为`[0, num_embeddings)`。

设置`distributed.vp_plan.host_by_cpu: true`可将不使用`padding_idx`的可训练词表及Adam状态保留在主机。V-FSDP大小为1，VP切行，VDP复制相同的窗口，VP与VDP大小的乘积等于进程总数。副本在裁剪或更新前按行汇总梯度。查表仍使用all-to-all，优化器工厂为主机词表选择SparseAdam，统一裁剪入口将稀疏梯度计入全局范数。未命中行的权重及状态保持原值，该更新不对词表应用AdamW权重衰减。

CPU词表默认启用请求端去重（`dedup`）、设备端跨microbatch合并梯度（`device_merge`）和侧流异步回传梯度（`async_offload`），可分别关闭。`device_merge: true`时保留各microbatch的设备梯度，在裁剪或更新前统一排序合并，再回传唯一行；关闭时可设置`device_sort: true`，对每次回传的行排序，跨microbatch合并仍在CPU执行。`device_sort`默认关闭，与MM一致。启用`prefetch: true`后，各rank可提前调用`finish = embedding.vp_prefetch(ids)`，消费时调用一次`finish()`。此时开启`prefetch_split`会将第二次all-to-all推迟到消费时执行。主机词表关闭预取时，`prefetch_split`不起作用。设备词表要求`prefetch`和`prefetch_split`均关闭。各rank必须以相同顺序发起并完成集合通信。

训练续跑使用DCP。

SparseAdam复用PyTorch稀疏更新公式，动量通过`zeros_like(param)`创建，dtype与词表参数一致，与MM保持一致。

### 优化器职责

`create_optimizer(model, config=...)`通过`host_vocab_row_grads(model)`从主机`embedding`取得权重和行梯度累加器的配对。`VocabSparseAdam`按有效行更新主机词表。若模型还有普通参数，`VocabOptimizer`组合普通优化器和稀疏优化器，为调度器、清梯度和DCP提供统一入口。模型只有主机词表时直接使用`VocabSparseAdam`，没有主机词表时直接使用配置的普通优化器。

Trainer向工厂提供钩子安装回调。工厂把量化缓存清理和状态预取钩子挂到`optimizer_type`路径创建的普通优化器上。若普通优化器为`AdamWSwap`，`optimizer.clip_grad_keep_on_device: true`也适用于组合优化器中的普通梯度。主机词表的有效行梯度由稀疏优化器处理。

`VocabOptimizer`负责主机VP的组合状态与DCP恢复。命名优化器使用`MultiOptimizer`及其参数路由清单，当前配置入口对主机VP要求使用`optimizer_type`。

安装VP时，每个匹配的`embedding`都在模块上登记权重的放置方式。设备表与主机表均由VP管理，通用权重物化和HF广播仅对常驻主机的表采用CPU放置。

VP对`meta`主机词表只分配当前rank的CPU分片。训练入口需在首次查表前完成模型初始化或加载权重。从零随机初始化时，模型初始化流程需要保证不同VP分片使用不同的随机序列，并保证同一分片的VDP副本一致。
