# VeOmni框架集成

`fsdp_turbo.integration.veomni`提供面向VeOmni训练框架的可逆适配器，在不侵入VeOmni原生权重加载、DCP断点续训、梯度裁剪、LoRA导出与优化器链路的前提下，支持通过`fsdp_implementation`选择FSDPTurbo的`native`或`custom`两种模式，并接管前后向多级参数预取、彻底关闭默认反向预取与MoE通信避让调度。该能力支持<term>Ascend 950PR&950DT系列产品</term>、<term>Atlas A3训练系列产品</term>和<term>Atlas A2训练系列产品</term>。

## 工作机制

- **单元切分完全继承VeOmni**：不额外引入`apply_modules`或`hook_modules`通配符规则，直接复用VeOmni按`_no_split_modules`、`ExtraParallel`（如`ep`、`emb`）及混合精度忽略列表构建的FSDP单元层级。
- **双模式按需重绑，保留原生`FSDPModule`/`DTensor`语义**：
  - `fsdp_implementation: native`（默认）：不替换`veomni.distributed.torch_parallelize.fully_shard`，沿用PyTorch原生FSDP2，仅可逆重绑`veomni.distributed.torch_parallelize.parallelize_model_fsdp2`；支持`backward_prefetch_on_moe_input`。
  - `fsdp_implementation: custom`：额外将`veomni.distributed.torch_parallelize.fully_shard`可逆重绑为`fsdp_turbo.distributed.fine_grained_fully_shard.fully_shard`（保持根模块`reshard_after_forward=False`），自动启用固定上限为2的`InflightQueue`通信限流、HSDP单槽AllReduce缓冲复用与单分片显存原地复用；遵循FSDPTurbo原约束，不支持`backward_prefetch_on_moe_input`。
- VeOmni适配器按同一父容器内的模块注册顺序设置预取目标，与Turbo原生训练共用反向预取和通信等待钩子。启用MoE调度时，适配器根据VeOmni保存的参数分片信息（`_fqn2spec_info`）识别EP参数所属模块，再从该层实际包装的FSDP单元（`_fsdp_modules`）中选取专家。移除补丁时一并注销MoE输入预取的前向钩子。
- **生命周期管理**：由VeOmni的`TextTrainer`或`VLMTrainer`在构建模型运行态前调用`apply_fsdp_turbo_patch`激活，并在`destroy_distributed`等待异步Checkpoint落盘完成后调用`remove_fsdp_turbo_patch`恢复。

## 配置说明

在VeOmni训练YAML中将`model.accelerator.fsdp_config.fsdp_mode`设为`turbo_fsdp2`，并通过`fsdp_turbo`子配置控制核心参数：

```yaml
model:
  accelerator:
    init_device: meta
    fsdp_config:
      fsdp_mode: turbo_fsdp2
      reshard_after_forward: true
      reshard_after_backward: true
      forward_prefetch: true
      fsdp_turbo:
        fsdp_implementation: native
        forward_prefetch_depth: 1
        backward_prefetch_depth: 1
        prefetch_wait_a2a: false
        backward_prefetch_on_moe_input: false
```

| 配置项 | 类型 | 默认值 | 说明 |
| --- | --- | --- | --- |
| `fsdp_implementation` | `str` | `"native"` | FSDP实现策略，可选`"native"`（保留PyTorch原生`fully_shard`）或`"custom"`（切换至`fine_grained_fully_shard.fully_shard`） |
| `forward_prefetch_depth` | `int` | `1` | 前向预取后续层数（`>= 0`）；设为`0`或外层`forward_prefetch: false`时关闭前向预取 |
| `backward_prefetch_depth` | `int` | `1` | 反向预取层数（`>= 0`）；设为`0`时彻底关闭反向预取（含PyTorch原生默认1层预取） |
| `prefetch_wait_a2a` | `bool` | `false` | VeOmni适配器在专家前向返回时记录事件，后续层的预取AllGather流等待最近一次事件。反向重算会保留原前向事件。启用MoE输入梯度预取时，反向使用输入梯度就绪时记录的事件。需`ep_size > 1` |
| `backward_prefetch_on_moe_input` | `bool` | `false` | 将MoE层的反向预取触发点移至MoE模块前向输入张量的梯度钩子（反向dispatch All-to-All完成后触发），需`fsdp_implementation="native"`、`ep_size > 1`且`backward_prefetch_depth >= 1` |
| `quantization_plan` | `dict \| None` | `None` | 透传FSDPTurbo的`QuantizeConfig`配置字典（`quant_recipe`、`quant_format`、`block_size`、`converters`、`quant_apply_modules`、`quant_ignored_modules`、`extra_args`），在FSDP封装前运行`apply_quantization_plan`并在权重加载后将已量化MoE专家的`forward`可逆替换为FSDPTurbo的EP/本地分发器（暂不支持`enable_fsdp_low_precision_all_gather: true`） |

## 低精度量化配置（`quantization_plan`）

VeOmni在转换MXFP8和W4A16模块时传入`weight_quant_fn=None`，由torchao-ascend执行内置权重量化或伪量化。Turbo原生训练默认传入`cached_weight_quant`。

当通过`fsdp_turbo.quantization_plan`接管模型低精度训练时，关闭VeOmni原生低精算子（保持`linear_implementation: eager`、`gated_mlp_implementation: eager`），即可复用FSDPTurbo的`quantize.linear.*`与`quantize.moe.*`转换器（支持`mxfp8`、`hif8`、`w8a16`、`w4a16`、`w4a8`），同时完全保留VeOmni的`ParallelPlan`切分、FSDP2封装、流式权重加载与DCP断点续训：

```yaml
model:
  ops_implementation:
    linear_implementation: eager
    gated_mlp_implementation: eager
    moe_implementation: fused_npu
  accelerator:
    init_device: meta
    ep_size: 4
    fsdp_config:
      fsdp_mode: turbo_fsdp2
      fsdp_turbo:
        quantization_plan:
          quant_recipe: mxfp8
          quant_format: E4M3
          block_size: 32
          converters: [quantize.linear.mx, quantize.moe.mx]
          quant_apply_modules: ["model.language_model.layers.{*}.*"]
          quant_ignored_modules: ["*lm_head*", "*visual*", "*.mlp.gate", "*.mlp.shared_expert_gate"]
```

## 约束与互斥项

- 仅支持`model.accelerator.init_device: meta`。
- 不支持与`torch_compile.enable: true`、`fsdp_config.extra_parallel_only: true`、`fsdp_config.low_precision_reduce_scatter_comm: true`或`fsdp_config.expert_weight_fp8_all_gather: true`同时开启。
- 配置`quantization_plan`时不支持与`lora_config`或VeOmni原生低精算子（`qat`/`deepgemm`/`torchao`等）同时开启；VeOmni暂不支持的低精通信等Turbo内部选项由适配层内部默认关闭，无需在VeOmni配置中设置。
- 不能与`hyper_fsdp2`适配器在同一进程内同时处于激活态。
