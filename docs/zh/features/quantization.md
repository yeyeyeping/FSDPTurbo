# 量化训练

FSDPTurbo的`fsdp_turbo/quantization/__init__.py::apply_quantization_plan`
读取配置，调用torchao的`quantize_`。量化配置、模块转换和计算实现在
[torchao-ascend](https://gitcode.com/Ascend/torchao-ascend)中；FSDPTurbo负责并行通信和权重缓存。
torchao-ascend是仓库名，Python包名为`torchao_ascend`。

## 初始化与导入顺序

`fsdp_turbo/quantization/__init__.py`先导入torch，再尝试通过`import torchao_ascend`激活torchao-ascend。
后者调用`torchao_ascend/__init__.py::activate()`，注册量化转换器，并通过
`_mount_into_torchao()`将`mxfp8`、`distributed`等特性挂到torchao命名空间。
上层调用方统一从`fsdp_turbo.quantization`导入公共API。权重类型与重计算API通过
`from torchao.distributed import ...`直接导出原始对象；导入失败时不暴露这些后端API，
缓存接口和空量化配置仍可使用。

单独`import fsdp_turbo`不会显式激活量化扩展。未安装量化依赖时，
非量化训练仍可导入；实际使用量化或兼容API时需要安装torchao、torchao-ascend及其运行依赖。
`fsdp_turbo/quantization/mx_group_gemm.py::mx_quant_group_gemm()`在调用时延迟导入`torchao_ascend`，
保证独立调用该入口时也会激活扩展；已经激活时不会重复注册。

外部脚本若要使用同样的初始化入口，可以按以下顺序导入：

```python
import fsdp_turbo.quantization
from torchao.mxfp8 import MXFP8GMMConfig
```

## 上层框架兼容接口

`fsdp_turbo/quantization/__init__.py::build_model_converter`
保留上层框架的调用方式。返回对象的`convert()`复用
`apply_quantization_plan()`，按`converters`顺序调用`torchao.quantization.quantize_()`，
由torchao-ascend注册的处理函数执行转换，不再使用旧的转换器注册表。

```python
from fsdp_turbo.quantization import build_model_converter

build_model_converter(quantization_plan).convert(model)
```

`fsdp_turbo.quantization`统一导出以下API，原`converter`和`core`目录已删除：

- 模型转换：`build_model_converter`、`ModelConvertersContainer`。
- 权重类型：`PreQuantWeight`、`PostQuantWeight`。
- 重计算：`MXFP8WeightPhase`、`ensure_mxfp8_backward_phase`、`mark_module_for_recompute`、
  `mxfp8_recompute_context`、`register_recompute_aware_group`、
  `resolve_live_post_quant_weight`、`select_recompute_aware_phase`。
- 框架缓存：`cached_weight_quant`、`clear_weight_cache`、`hook_optimizer_step`。

权重类型和重计算API由torchao-ascend提供，公开入口返回原始类、枚举与函数，
保持`isinstance()`判断和阶段标记一致。缓存API直接导出`cache.py`中的实现，
与FSDPTurbo内部共享同一份缓存状态。上层项目必须同步迁移导入路径。

分组矩阵乘法入口移动到`fsdp_turbo/quantization/mx_group_gemm.py::mx_quant_group_gemm`：

```python
from fsdp_turbo.quantization.mx_group_gemm import mx_quant_group_gemm

output = mx_quant_group_gemm(inputs, weight, group_list, quant_config)
```

此入口保留输入量化、权重双轴量化、W4A8转换和LP-AG权重复用流程，
底层算子经`fsdp_turbo.ops.quantize`分发。启用重计算时，调用方可传入
`weight_owner`和`weight_attr`；使用LP-AG的`PostQuantWeight`时，这两个参数必须提供。
`fsdp_turbo/ops/npu/mx_grouped_matmul.py::MxGroupedMatmul.backward()`从
`torchao.distributed`导入`resolve_live_post_quant_weight()`，切换权重阶段后定位当前权重。
该分组量化计算需要NPU后端。
优化器仍通过`fsdp_turbo.quantization.hook_optimizer_step()`清理框架持有的缓存。

W4A8分支中，`mx_to_block_mx_quant()`依次返回量化权重、-1轴scale、-2轴scale。
Linear权重采用`[N,K]`布局，前向使用-1轴scale；GMM权重采用`[E,K,N]`布局，
前向沿K维（-2轴）归约，因此使用第三个返回值。GMM的输入梯度计算使用转置权重，
对应第二个返回值（-1轴scale），并对scale执行`transpose(1, 2)`。
底层封装中的`fwd`、`bwd`变量名沿用Linear语境，不表示GMM中的前向、反向次序。
`mx_to_block_mx_quant()`通过`fsdp_turbo.ops.mx_to_block_mx_quant`注册后端，
原有的`fsdp_turbo.ops.quantize`导入路径仍可使用。
NPU权重默认使用`ascendc`后端，其他设备使用纯PyTorch的`eager`实现。
缺少CANN算子时也回退到`eager`，可通过`ops.mx_to_block_mx_quant`显式选择后端。
`eager`实现先将E8M0共享指数转换为FP32再相减，避免小指数在`uint8`减法中回绕。

## 外部训练框架接入权重缓存

`fsdp_turbo.quantization.hook_optimizer_step(model, optimizer)`已支持外部调用，
无需使用FSDPTurbo内置Trainer。上层框架创建模型和优化器后，在首次量化前调用一次：

```python
from fsdp_turbo.quantization import hook_optimizer_step

hook_optimizer_step(model, optimizer)
```

该函数包装`optimizer.step()`，在更新权重前调用`clear_weight_cache()`。
同一步中，`cached_weight_quant()`可以复用量化结果；参数更新后，下一次调用会重新量化。
调用`optimizer.step()`前必须完成该步的反向传播和重计算，避免使用已释放的缓存。
内置Trainer的`build_optimizer()`已经安装此hook，使用内置训练流程无需再次调用。
当前接口使用进程级缓存和安装标记，面向单个训练优化器。

## 配置方法

以下为 W4A16 QAT 配置示例。模块名需按实际模型调整：

```yaml
quantization:
  quantization_plan:
    block_size: 32
    converters:
      - quantize.linear.w4a16
      - quantize.moe.w4a16
    quant_apply_modules:
      - "model.layers.*"
    quant_ignored_modules: []
    extra_args:
      weight_layout: out_first
```

`W4A16GMMConfig.weight_layout` 描述每个专家权重原本的存储方向：
`out_first` 为 `[out, in]`，`in_first` 为 `[in, out]`。
默认 `auto` 根据输入维度判断；方阵默认按 `out_first` 处理。
原本以 `in_first` 存储的方阵必须显式配置 `in_first`，避免把转置误当作 reshape。

`quant_apply_modules` 在 MXFP8/W4A16/W8A16 的 filter 中匹配
`layers.<编号>` 或 `blocks.<编号>` 层前缀，
`quant_ignored_modules` 匹配完整模块名。
W4A8 的 `w4a8_moe_filter` 按完整专家模块名匹配，
例如 `model.layers.*.mlp.experts`。只填写 converters 也会执行量化。

## 转换器与计算入口

| converters配置 | torchao-ascend配置类 | 文件 |
|---|---|---|
| `quantize.linear.mx` / `quantize.moe.mx` | `MXFP8LinearConfig` / `MXFP8GMMConfig` | `features/training/mxfp8/config.py` |
| `quantize.linear.w8a16` / `quantize.moe.w8a16` | `MXFP8LinearQATConfig` / `MXFP8GMMQATConfig`（`weight_only=True`） | `features/qat/mxfp8_qat/config.py` |
| `quantize.linear.w4a16` / `quantize.moe.w4a16` | `W4A16LinearConfig` / `W4A16GMMConfig` | `features/qat/w4a16/config.py` |
| `quantize.moe.w4a8` | `W4A8QATConfig` | `features/qat/w4a8/config.py` |

W4A16 目前只支持 `block_size=32`，且保留“不支持无梯度 forward”的限制。
W8A16的`block_size`取32/64/128。W8A16的MoE转换要求out_first融合权重
布局（`gate_up_proj [E, 2N, K]`、`down_proj [E, N, K]`），只执行prepare；
dense的prepare把`nn.Linear`类交换为`MXFP8LinearQAT`，convert将权重
固化到MXFP8网格。
W4A8 默认执行 prepare；`extra_args.w4a8_step: convert` 恢复原 forward，
`extra_args.quantize_weights` 控制是否固化并冻结权重。这里的 convert 指
W4A8 导出步骤，与其他配置通过 `quantize_` 转换模块不是同一个含义。

`fsdp_turbo_config.py::validate_quantization_config` 在配置初始化时计算
`_recompute_aware` 并校验 W4A16 块大小、布局和 EP 组合。
低精度 all-gather 仅用于 MX 计算路径，不用于纯 W4A16/W8A16/W4A8 QAT。
专家FSDP分片数不大于1时，MoE的LP-AG权重对无法经钩子填充，MoE转换在
运行期回退jit量化；普通Linear的LP-AG不受影响。

## 与专家并行的调用顺序

1. `apply_quantization_plan` 第一次调用 `quantize_` 后，量化专家同时具有
   完整的 `forward` 和独立的 `experts_forward`。
2. `expert_parallel.py::expert_parallelize_modules` 对权重分片后，将模块交给
   同文件的 `get_experts_forward_fn(ep_group, ep_plan, dispatcher, module)`。
3. `all2all`、`allgather`、`chunkmoe` 和 `domino` 路径
   包装已有的 `module.experts_forward`，不再次调用 `quantize_`。

配套的torchao-ascend必须为所用的MXFP8、W4A8、W4A16或W8A16模块安装
`experts_forward`，并接受`activation_fn`、`gate_up_weight`、`down_weight`和
`prepare_down_fn`。只有完整`forward`的旧版库不能直接用于此EP接口。
`get_experts_forward_fn`会在接线阶段报错，避免量化专家意外执行高精度计算。

独立方法的调用方式如下，输入 token 必须已按本地专家分组：

```python
local_output = module.experts_forward(local_tokens, tokens_per_local_expert)
```

`tokens_per_local_expert` 是每个本地专家的 token 数，不是累积结束位置。
Dispatcher 负责发送、调用独立计算方法、合并。
普通 BF16 专家仍使用 dispatcher 中的 `experts_computation`。

EP 显式传入接收完整 fc1 输出的 `activation_fn`，保留所选 dispatcher 的激活规则：
`dispatcher.py::experts_computation` 优先使用模型要求的 clipped SwiGLU，
W4A16 否则沿用主干的 SwiGLU；其他类型走 `apply_activation` 的自定义激活、
alpha/limit 或普通 SwiGLU 分支。Domino 保留自己的激活规则。
旧 MXFP8 `custom_ep_forward_eager/fused` 保留原激活、空专家降级和空 rank 路径，
通信回调由 `expert_parallel.py` 提供。其他 custom/callable 仍由调用方负责。
MC2 的融合 GMM 不能替换为这些量化计算，量化 MoE 与 MC2 的组合仍在配置阶段报错。

开启 EP balance 时，`dispatcher.py::experts_computation` 将通信后拼接的
`gate_up_weight`、原 `down_weight` 和 `prepare_down_fn` 传入库中的独立方法。
库在激活后调用 `prepare_down_fn(down_weight)`，再执行第二次 GMM，
保持主干的通信顺序。空 token 分支也完成 down 权重通信，并向两份权重返回零梯度。
MXFP8 的 LP-AG 权重包装目前不能参与 EP balance 的普通权重拼接。
验证负载均衡时应使用 JIT 量化，不能把此组合视为已支持。

W4A8 的 `enable_lp_all_gather`、`fsdp_world_size`、
`fsdp_low_precision_all_gather_mode`、`weight_quant_fn` 仅作为兼容字段保存。
`FSDPTurbo.apply_ep_modules` 将这些值交给
`expert_parallel.py::expert_parallelize_modules`，由后者连同通信回调一起赋值给
`W4A8QATConfig`。`quantization/__init__.py` 不再导入 `distributed`。
这些字段不代表本次实现了 W4A8 LP-AG。

W4A8 的 prepare 必须在 EP 包装前完成。重复 prepare 不覆盖已安装的通信 forward。
convert 应在 EP 包装前或独立导出模型上执行；本次不支持在已经包装的训练模型上
直接 convert 后继续 EP 训练。

## W4A16 缓存

`apply_quantization_plan` 把
`fsdp_turbo/quantization/cache.py::cached_weight_quant`
传给 W4A16 config 的 `weight_fakequant_fn`。库中的调用为：

```python
weight_fwd = config.weight_fakequant_fn(
    weight,
    quantizer=weight_rebuild,
    cache_source=source_weight,
    bias=bias,
    block_size=32,
)
```

`weight_rebuild` 是 `matmul_with_hp_or_lp_weight` 和
`gmm_with_hp_or_lp_weight` 各自保存的静态
`partial(rebuild_weight_fakequant, quantizer=quantizer)`，直接返回假量化权重。
每个 autograd 类共用一个 callable，模块和投影无需单独保存。静态访问保证
`id(quantizer)` 稳定；缓存键中的设备、存储地址、偏移和形状区分不同权重。
Linear 与 GMM 使用不同的 callable，避免两种重建规则共用结果。
同一存储的共享权重在缓存有效期内必须使用相同布局和重建参数。
`source_weight` 是布局和 dtype 转换前的本地主权重，不是新创建的临时 Tensor。

`fakequant_rebuild.py::rebuild_weight_fakequant` 只做数值计算，不保留identity缓存。
临时 identity 在缓存未命中时重建。
`cache.py::hook_optimizer_step` 安装后，同一步复用重建结果，
在 optimizer.step 更新主权重前清空缓存；清理前必须已经完成该步的反向和重计算。
未安装 hook 时，缓存函数直接重新计算。缓存结果必须有独立存储，不能与主权重共享。

ChunkMoE的MXFP8即时量化在一次双chunk调用内复用权重及scale的前反向布局，反向权重仍使用连续存储。重计算重新建立缓存，退出调用时清理，不跨microbatch或optimizer.step保留；激活量化、路由和各chunk的权重梯度保持独立。此复用不作用于W4A8或LP-AG权重。

未建立ChunkMoE缓存作用域时，权重准备使用调用内的临时字典，不跨调用复用。

ChunkMoE缓存作用域内，非LP-AG的MX系列专家统一进入框架GMM封装，包括空token输入、无梯度模式和W4A8。入口显式传递梯度模式，算子内部仅在需要梯度的普通MXFP8权重分支复用准备结果；缓存命中时同时跳过dtype转换和布局转换。空token输入不再回退到`_EmptyProjection`，前反向直接经过量化、激活和GMM算子，需使用支持该输入的NPU算子版本。LP-AG及其他量化类型保留原有专家计算入口。

## 验证范围

NPU算子和多卡EP/FSDP仍需在对应硬件上验证。CPU/mock测试不能证明训练Loss
严格一致。本次W8A16接入torchao-ascend的mxfp8_qat实现（MXFP8 QAT的
`weight_only=True`模式，MXFP8假量化网格 + STE），未恢复历史FSDPTurbo
独立W8A16算子的数值行为；历史Loss等价性仍待单独处理。
