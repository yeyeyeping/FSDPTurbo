# 分块损失计算

分块损失（Chunk Loss）将损失计算分块流水处理，避免大词表场景下logits全量物化带来的显存峰值。

## 功能原理

大词表模型（如词表150k+）中，`lm_head`的输出logits形状为`[batch, seq_len, vocab_size]`，全量物化会占用大量显存。Chunk Loss将hidden states沿序列维按`chunk_size`切分，逐块通过`lm_head`计算logits与损失，利用`torch.func.grad_and_value`逐块计算梯度并累加，最后聚合为总损失。

## 配置方法

Chunk Loss通过`config.yaml`的`memory`段开启。开关是否生效取决于所用训练入口的
接线（各示例接法不同，以对应示例的README为准）；完成接线的入口会按配置自动设置
模型属性`enable_chunk_loss` / `chunk_size`，无需手工改模型：

```yaml
memory:
  chunk_loss: true
  chunk_loss_size: 512   # 每块处理的token数
```

`chunk_loss_size` 是每块的序列token数，必须为正整数，建议不超过4096，默认值为512。字段校验在`FSDPTurboConfig.__post_init__`的`validate_chunk_loss_config`中；chunk loss不能与head/root的recompute/swap_activation钩子叠加（启动时报错）。开启后模型前向按块计算lm_head与交叉熵，`logits=None`。

## 与上下文并行（CP）的关系

Qwen3.8和Kimi K3的Chunk Loss均支持与CP组合。Kimi K3在超长序列（100k+）下推荐同时开启。CP前向（`fsdp_turbo/models/kimi/kimi_k3/kimi_k3_cp.py`）检测到
`memory.chunk_loss`后走`cp_chunk_lm_loss`（`fsdp_turbo/distributed/context_parallel/loss.py`）：

GLM-5.2的原生KV-AllGather在模型内完成label对齐，允许与`memory.chunk_loss`组合使用。

- CP的`loss_function_patches`负责全局label shift对齐与跨rank loss规约，仍会在本rank物化完整的local logits。
- Chunk Loss通过逐块计算规避全量logits物化，需要接管完整的hidden states → lm_head → loss计算流程。
- 标签仍按**完整序列**全局移位后切分到本rank（与CP感知损失同一套`_shift_and_shard_labels`），跨rank边界样本不丢失。
- hidden states按`chunk_size`分块，逐块通过`torch.func.grad_and_value`计算logits与梯度，任意时刻只物化一个`[chunk_size, vocab]`块。
- 跨rank归一化沿用CP损失机制：loss和在forward内all-reduce（反向乘`world_size`补偿FSDP平均），分母为全局有效token数。
- 输出`logits=None`（训练器只消费`loss`）。

DeepSeek-V4.1的原生KV-AllGather CP支持`enable_chunk_loss: true`，并以`chunk_loss_size`控制每次输出头投影的token数。它通过输出头回调复用`cp_chunk_lm_loss`的标签移位、CP切分和全局归一化，同时保留DeepSeek输出头的计算精度设置。这样既保留跨rank边界的下一个token目标，也避免物化完整本地序列的logits。用法见[上下文并行](./context_parallel.md)。

DeepSeek-V4.1的packed-TND CP也支持`memory.chunk_loss: true`。完整labels先全局移位并屏蔽文档边界，再按runtime切点取本地目标；分母使用整条打包流的有效目标数，CP汇总loss并补偿FSDP梯度平均。支持不等长shard和全忽略标签，后者返回零loss及零梯度。padding标签须由上游数据处理设为`-100`。输出采用Transformers的`ModelOutput`，使FSDP能够识别loss并安装反向钩子。可与Block级重计算同时启用，须设置`flatten_inputs: true`、`early_stop: false`，且重计算范围不能包含head或根模块；详见[激活重计算](recompute.md)。

BSND与TND共用`cp_chunk_lm_loss`完成分块计算、CP归约和全局归一化。TND通过可选参数`local_shift_labels`传入已移位、已屏蔽文档边界且已按runtime切分的本地标签，形状须与`hidden_states.shape[:-1]`一致；该参数优先于`labels`，函数不再对其移位、补齐或切分。TND同时通过`num_items_in_batch`传入全局有效目标数。未提供`local_shift_labels`时，函数保持原有的完整标签移位及等长CP切分行为。

其他模型或CP实现仍需检查各自的接线，不能据此直接开启两者组合。

## 适用场景

- 大词表模型（vocab_size > 100k）
- 超长序列训练（seq_len > 32k）
- 显存紧张、无法承受全量logits物化的场景
