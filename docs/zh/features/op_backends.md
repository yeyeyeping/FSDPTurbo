# 多算子后端

通过顶层`ops.<算子名>`选择实现方式，`ops`与`model`同级。本文的`my_op`和`other_op`是示例名称，使用时替换为已注册的算子名。

## 配置

配置示例如下：

```yaml
model:
  model_name_or_path: /path/to/model
ops:
  my_op: ascendc
  other_op: eager
```

`backend`表示实现方式，支持以下类别；每个算子的实际可选实现由注册表决定。

| 后端 | 实现方式 |
| --- | --- |
| `ascendc` | Ascend C实现 |
| `tilelang` | TileLang实现 |
| `tilekernels` | TileKernels算子库实现，与`tilelang`独立注册 |
| `triton` | Triton实现 |
| `eager` | PyTorch实现 |

后端名不接受`cpu`、`npu`、`cuda`。设备类型用于选择同一后端内的适用实现，由输入张量决定；分发器不会移动张量。依赖包、设备型号、输入形状、精度和求导能力等要求由具体实现定义。

## 选择规则

1. 配置使用OpsConfig逐个声明算子字段，默认值为None；在FSDPTurboConfig.__post_init__中统一校验。传入字典时，ops及其config子配置分别转换为OpsConfig和OpsPolicyConfig后校验。
2. 模型初始化调用`set_ops_backend_config(config.ops)`应用配置。显式后端优先，否则按默认优先级自动选择可用后端。
3. 未配置后端（省略或null）的算子默认允许fallback；显式配置后端时fallback默认禁用，首选后端不可用时抛出RuntimeError。显式配置后端后，仅`ops.config.enable_fallback`名单中的算子允许继续尝试其他后端，全部不可用时抛出ModuleNotFoundError。
4. 其他计算异常直接抛出。CPU参考计算可显式选择eager；未配置后端时自动回退到可用实现。

```yaml
ops:
  sparse_flash_mla: ascendc
  mhc_post: tilekernels
  config:
    enable_fallback: [sparse_flash_mla, mhc_post]
```

名单使用实际注册算子名。省略config或使用空名单仅禁用显式配置后端的算子的fallback；非法后端和非法名单在配置构造时拒绝。配置构造不改变分发状态。config使用OpsPolicyConfig子配置，通过ops.config.enable_fallback读取名单；setter直接保存OpsConfig并清空缓存。单独构造OpsConfig不会触发FSDPTurboConfig.__post_init__的校验，训练入口应使用已校验的顶层配置。

## Python使用

下面的示例假设`my_op`已经完成注册。训练入口应将`config.ops`传给模型构造过程，并在模型初始化时设置配置：

```python
from fsdp_turbo.ops import set_ops_backend_config

# In model initialization, args.ops comes from the training configuration.
set_ops_backend_config(args.ops)
```

也可以直接设置配置，再通过算子的语义入口调用：

```python
import torch
from fsdp_turbo.ops import set_ops_backend_config
from fsdp_turbo.ops.my_op import my_op

set_ops_backend_config({"my_op": "eager"})
x = torch.randn(2, 16, requires_grad=True)
y = my_op(x)
y.sum().backward()
```

setter直接保存已校验的配置，不重复校验；初始化后配置保持只读。每次调用整份替换进程级配置，不合并历史调用的键；`set_ops_backend_config({})`恢复默认优先级。同一进程中的模型共享配置，以最后一次设置为准。每个训练进程应独立初始化，forward、backward和checkpoint重计算期间不要切换配置。

语义入口内部调用`dispatch_op`，调用方无需逐层传递后端参数。`get_op("my_op")`返回延迟分发的可调用对象，实际调用时选择实现，行为与`dispatch_op`一致。尚未使用实现后端分发的算子仍通过`legacy_registry`处理，其`get_op(name, device_type)`接口保持兼容。

## 分发与缓存

注册表结构为“算子名→后端→设备类型→函数”：

```python
{
    "my_op": {
        "triton": {"npu": my_op_triton_npu, "cuda": my_op_triton_cuda},
        "eager": {"*": my_op_eager},
    },
}
```

`_resolve_impl_func`统一解析设备和实现。`device_impls`是“设备类型→函数”映射，用于解析后端实现及`_CALLABLE_CACHE`中的缓存函数。`"*"`表示通用实现；映射仅包含`"*"`时无需识别设备。其他情况下优先检查首个位置参数是否为Tensor，再查找其余参数中的Tensor，读取其`device.type`；无Tensor时使用当前加速器类型，无加速器则使用CPU。一次调用中的多个候选复用设备信息，不触发设备同步。

首次成功执行后，按“算子名→设备类型→函数”缓存实现。同一算子、同一设备类型的后续调用直接执行缓存函数，不再遍历候选或重试之前缺失的依赖。若整个选择过程未依赖设备，则使用`"*"`缓存；否则仍按当前输入设备定位缓存。缓存只保存函数，不保存张量、输出或计算图，每次调用仍使用当前输入重新计算。

候选顺序仅在缓存未命中或失效时构造。未注册后端和不适用的设备实现直接进入下一候选，不通过抛出、捕获异常完成控制流。

缓存适用于配置、依赖和后端可用性在一次训练中保持稳定的场景。`set_ops_backend_config`（包括传入相同配置）和`register_op`均清空缓存。中途安装或恢复依赖后，需重新调用setter才能重新尝试高优先级后端。缓存函数抛出`ModuleNotFoundError`时自动清除该算子的缓存并按后端配置及名单决定是否回退，当前调用不重复执行刚失败的函数；其他计算错误直接抛出，反向失败不切换实现。

## 新算子接入

按算子组织目录：一个算子一个目录，目录名、主文件名与对外接口名三者一致，主文件负责语义接口和分发，后端文件负责具体实现。只添加真实实现，不创建占位文件：

```text
ops/
  my_op/
    __init__.py
    my_op.py
    my_op_eager.py
    my_op_triton.py
```

一个目录只导出一个对外接口，不把多个算子合并到同一目录或同一文件。实现接口拆成独立前向和反向（如`my_op_fwd`、`my_op_bwd`）时，可在`my_op.py`内完成前反向绑定，对外接口仍取`my_op`，实现侧保留`my_op_fwd`/`my_op_bwd`命名。

旧设备维度方案（`fsdp_turbo/ops/{cpu,npu,cuda}/`）已冻结：只允许删除，不得新增或修改代码；算子新接口落地后，同步删除它在旧方案中的实现。

在实现函数上注册后端及设备范围：

```python
from fsdp_turbo.ops.registry import register_op

@register_op("my_op", "eager")
def my_op_eager(x):
    return x * 2

@register_op("my_op", "triton", devices=("npu",))
def my_op_triton_npu(x):
    # Call the concrete kernel implementation here.
    ...

@register_op("my_op", "triton", devices=("cuda",))
def my_op_triton_cuda(x):
    ...
```

`devices`是实现的适用范围；省略时注册为通用实现。一个后端可分别注册NPU和CUDA实现，两段实现写在同一个后端文件里，后端名称仍统一使用`triton`。

主文件导入实现模块，完成注册后提供语义入口：

```python
import torch
from fsdp_turbo.ops.registry import dispatch_op

from . import my_op_eager, my_op_triton  # noqa: F401

def my_op(x: torch.Tensor) -> torch.Tensor:
    """Run my_op using the configured backend."""
    return dispatch_op("my_op", x)
```

目录的`__init__.py`导出语义入口，并通过`ops/__init__.py`接入，确保配置校验前完成注册。各后端应保持相同的调用接口、输出含义和所需梯度契约。

第三方内核包可在执行时延迟导入。缺少模块或必要内核导出时，应在计算或修改输入之前抛出`ModuleNotFoundError`，由分发器处理回退。训练实现应在forward前确认正反向依赖齐全；执行错误和反向失败不用于重新选择后端。

模型初始化设置`args.ops`，forward只调用语义入口。配置校验自动识别已注册的算子和合法后端名；新增实现无需修改通用分发器，训练入口仍需将`ops`传给使用它的模型。
