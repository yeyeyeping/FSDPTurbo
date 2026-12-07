# 样本长度均衡

每个data rank的microbatch包含相同数量的样本时，其有效token数仍可能相差很大。开启样本长度均衡后，DataLoader按token数估计负载，在同一个全局microbatch内重新分配样本。

## 配置

```yaml
data:
  batch_size: 4
  balance_sample_lengths: true
  # sample_length_column: token_count
```

| 配置项 | 默认值 | 说明 |
|---|---|---|
| `data.balance_sample_lengths` | `false` | 在多个data rank之间均衡负载。要求`data.batch_size`为大于1的整数，且样本未打包。 |
| `data.sample_length_column` | `null` | 可选的预计算token数列，值必须为非负整数。图文样本可填入视觉token展开后的总长度。 |

省略长度列时，纯文本样本优先按`attention_mask`统计有效token数。图文样本优先使用processor的`measure_document()`，其他processor按渲染后的文本估计长度。后一种估计只计入文本及其媒体占位符。在图像大小或数量变化较大的数据集上，可用预计算长度覆盖该估计。对于指定长度列的本地图文JSONL，DataLoader构建偏移索引时会一起读入长度，采样时直接查询内存。其余长度按需读取，每个进程缓存已读取的长度。

## 分发行为

- 采样器沿用`DistributedSampler`的全局shuffle和尾部补齐规则。每步的全局样本集合、每个rank的样本数以及步数与默认采样一致。
- 每个全局microbatch内，先分配长样本，将样本放到还有容量且累计token数最少的rank。若该方案未降低最大rank负载或改善同一最大负载下的分布，则沿用默认分配。
- TP和CP副本沿用同一个data rank的结果。分发只依赖全局样本顺序和长度，无需新增进程间通信。
- 断点续训按本data rank的采样数恢复epoch和位置。针对同一数据源，checkpoint会校验有序样本内容的摘要、均衡开关、每个rank的batch大小、采样器的shuffle和seed、长度配置及data rank数量。开启均衡续训时，需要使用已记录匹配的摘要和采样设置的checkpoint。
- 本地图文JSONL在构建偏移索引时计算摘要。其他本地单文件对原始文件内容计算摘要，其余数据集按加载后的行顺序计算摘要。续训时需保持tokenizer、processor及记录引用的外部媒体内容一致。

均衡目标是每个rank的有效token数。使用固定长度padding时，执行的算力开销仍受padding和内核实现影响。按rank局部token数归一化loss的模型也可能因批次重新分组而得到不同的loss。
