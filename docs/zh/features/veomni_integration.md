# VeOmni框架集成

`fsdp_turbo.integration.veomni`提供面向VeOmni训练框架的可逆适配器，在不侵入VeOmni原生权重加载、DCP断点续训、梯度裁剪、LoRA导出与优化器链路的前提下，将`fully_shard`切换至`fsdp_turbo.distributed.fine_grained_fully_shard.fully_shard`，并接管前后向多级参数预取、通信并发限流与MoE通信避让调度。该能力支持<term>Ascend 950PR&950DT系列产品</term>、<term>Atlas A3训练系列产品</term>和<term>Atlas A2训练系列产品</term>。

## 工作机制

- **单元切分完全继承VeOmni**：不额外引入`apply_modules`或`hook_modules`通配符规则，直接复用VeOmni按`_no_split_modules`、`ExtraParallel`（如`ep`、`emb`）及混合精度忽略列表构建的FSDP单元层级。
- **原生`FSDPModule`与`DTensor`兼容**：`fine_grained_fully_shard.fully_shard`返回标准PyTorch`FSDPModule`并使用原生`DTensor`存储本地分片，仅需可逆重绑`veomni.distributed.torch_parallelize.fully_shard`、`veomni.distributed.torch_parallelize.parallelize_model_fsdp2`以及（当开启`prefetch_wait_a2a`时）`veomni.distributed.moe.moe_layer.all_to_all`。
- **生命周期管理**：由VeOmni的`TextTrainer`或`VLMTrainer`在构建模型运行态前调用`apply_fsdp_turbo_patch`激活，并在`destroy_distributed`等待异步Checkpoint落盘完成后调用`remove_fsdp_turbo_patch`恢复。

## 配置说明

在VeOmni训练YAML中将`model.accelerator.fsdp_config.fsdp_mode`设为`turbo_fsdp2`，并通过`fsdp_turbo`子配置控制6项核心参数：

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
        forward_prefetch_depth: 1
        backward_prefetch_depth: 1
        max_inflight_all_gathers: 2
        max_inflight_reductions: 2
        prefetch_wait_a2a: false
        backward_prefetch_on_moe_input: false
```

| 配置项 | 类型 | 默认值 | 说明 |
| --- | --- | --- | --- |
| `forward_prefetch_depth` | `int` | `1` | 前向预取后续层数（`>= 0`）；设为`0`或外层`forward_prefetch: false`时关闭前向预取 |
| `backward_prefetch_depth` | `int` | `1` | 反向预取层数（`>= 0`）；设为`0`时彻底关闭反向预取（含PyTorch原生默认1层预取） |
| `max_inflight_all_gathers` | `int` | `2` | `InflightQueue`允许同时在途的最大AllGather拷出数量（`>= 1`） |
| `max_inflight_reductions` | `int` | `2` | `InflightQueue`允许同时在途的最大ReduceScatter/梯度归约数量（`>= 1`） |
| `prefetch_wait_a2a` | `bool` | `false` | 令前向/反向预取AllGather流等待最近一次MoE专家All-to-All完成事件，需`ep_size > 1` |
| `backward_prefetch_on_moe_input` | `bool` | `false` | 将MoE层的反向预取触发点移至MoE模块前向输入张量的梯度钩子（反向dispatch All-to-All完成后触发），需`ep_size > 1`且`backward_prefetch_depth >= 1` |

## 约束与互斥项

- 仅支持`model.accelerator.init_device: meta`。
- 不支持与`torch_compile.enable: true`、`fsdp_config.extra_parallel_only: true`、`fsdp_config.low_precision_reduce_scatter_comm: true`或`fsdp_config.expert_weight_fp8_all_gather: true`同时开启。
- 不能与`hyper_fsdp2`适配器在同一进程内同时处于激活态。
