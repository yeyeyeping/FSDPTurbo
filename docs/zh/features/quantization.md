# 量化训练

FSDPTurbo 的 `fsdp_turbo/quantization/__init__.py::apply_quantization_plan`
读取配置，调用 torchao 的 `quantize_`。量化配置、模块转换和计算实现在
torchao_npu 中；FSDPTurbo 负责并行通信和权重缓存。

## 初始化与导入顺序

`fsdp_turbo/__init__.py` 先执行 `import torch`，完成设备后端初始化，
再显式执行 `import torchao_npu`。后者会调用
`torchao_npu/__init__.py::activate()`，注册量化转换器，并通过
`_mount_into_torchao()` 将 `mxfp8` 等特性注册到 `torchao` 命名空间。
因此，FSDPTurbo 子模块可以直接 `from torchao.mxfp8 import MXFP8GMMConfig`。
导入任意 `fsdp_turbo` 子模块时，Python 都会先执行包的 `__init__.py`。

torchao_npu 的自动加载路径是：`import torch` 安装导入 hook，随后
`import torchao` 触发 hook 并激活扩展。FSDPTurbo 显式导入扩展，
不依赖该 hook 是否启用或是否已被使用；如果扩展已经激活，
`activate()` 会直接返回，不会重复注册。运行环境需要安装 torchao_npu
及其依赖，初始化失败会直接报错。

外部脚本若要使用同样的初始化入口，可以按以下顺序导入：

```python
import fsdp_turbo
from torchao.mxfp8 import MXFP8GMMConfig
```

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

| converters 配置 | torchao_npu 配置类 | 文件 |
|---|---|---|
| `quantize.linear.mx` / `quantize.moe.mx` | `MXFP8LinearConfig` / `MXFP8GMMConfig` | `features/training/mxfp8/config.py` |
| `quantize.linear.w8a16` / `quantize.moe.w8a16` | `W8A16LinearConfig` / `W8A16GMMConfig` | `features/qat/w8a16/config.py` |
| `quantize.linear.w4a16` / `quantize.moe.w4a16` | `W4A16LinearConfig` / `W4A16GMMConfig` | `features/qat/w4a16/config.py` |
| `quantize.moe.w4a8` | `W4A8QATConfig` | `features/qat/w4a8/config.py` |

W4A16 目前只支持 `block_size=32`，且保留“不支持无梯度 forward”的限制。
W4A8 默认执行 prepare；`extra_args.w4a8_step: convert` 恢复原 forward，
`extra_args.quantize_weights` 控制是否固化并冻结权重。这里的 convert 指
W4A8 导出步骤，与其他配置通过 `quantize_` 转换模块不是同一个含义。

`fsdp_turbo_config.py::validate_quantization_config` 在配置初始化时计算
`_recompute_aware` 并校验 W4A16 块大小、布局和 EP 组合。
低精度 all-gather 仅用于 MX 计算路径，不用于纯 W4A16/W8A16/W4A8 QAT。

## 与专家并行的调用顺序

1. `apply_quantization_plan` 第一次调用 `quantize_` 后，量化专家同时具有
   完整的 `forward` 和独立的 `experts_forward`。
2. `expert_parallel.py::expert_parallelize_modules` 对权重分片后，将模块交给
   同文件的 `get_experts_forward_fn(ep_group, ep_plan, dispatcher, module)`。
3. `all2all`、`allgather`、`chunkmoe` 和 `domino` 路径
   包装已有的 `module.experts_forward`，不再次调用 `quantize_`。

配套的 torchao_npu 必须为所用的 MXFP8、W4A8、W4A16 或 W8A16 模块安装
`experts_forward`，并接受 `activation_fn`、`gate_up_weight`、`down_weight` 和
`prepare_down_fn`。只有完整 `forward` 的旧版库不能直接用于此 EP 接口；
`get_experts_forward_fn` 会在接线阶段报错，避免量化专家意外执行高精计算。

独立方法的调用方式如下，输入 token 必须已按本地专家分组：

```python
local_output = module.experts_forward(local_tokens, tokens_per_local_expert)
```

`tokens_per_local_expert` 是每个本地专家的 token 数，不是累积结束位置。
Dispatcher 负责发送、调用独立计算方法、合并；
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
MXFP8 的 LP-AG 权重包装目前不能参与 EP balance 的普通权重拼接；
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

`fakequant_rebuild.py::rebuild_weight_fakequant` 只做数值计算，不保留 identity 缓存；
临时 identity 在缓存未命中时重建。
`cache.py::hook_optimizer_step` 安装后，同一步复用重建结果，
在 optimizer.step 更新主权重前清空缓存；清理前必须已经完成该步的反向和重计算。
未安装 hook 时，缓存函数直接重新计算。缓存结果必须有独立存储，不能与主权重共享。

## 验证范围

NPU 算子和多卡 EP/FSDP 仍需在对应硬件上验证。CPU/mock 测试不能证明训练 loss
严格一致。本次 W8A16 只接入当前 torchao_npu 实现和独立计算入口，
未恢复历史 FSDPTurbo 的数值及算子行为；历史 loss 等价性仍待单独处理。
