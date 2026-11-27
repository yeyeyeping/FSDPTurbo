# 内置模型自动注册

`fsdp_turbo.models`采用PEP 562惰性解析。导入`fsdp_turbo.models`或其子模块时，
`models/__init__.py`只导入`_BUILTIN_MODELS`名称映射；模型类只在`TYPE_CHECKING`下声明，
运行时不导入任何模型实现。访问包属性或按名称查询时，才由`importlib.import_module`导入对应模块，
再由模块中的`@register_model(...)`装饰器把类注册到`fsdp_turbo.models.utils`的类注册表。

因此可以直接导入查询函数，不需要先手动导入模型实现：

```python
from fsdp_turbo.models.utils import get_model_by_name

model_class = get_model_by_name("qwen4_exp")
```

当前内置模型名称与类的对应关系为：

| 模型名称 | 模型类 |
| --- | --- |
| `kimi_k3` | `KimiK3ForConditionalGeneration` |
| `qwen4_exp` | `Qwen4ExpForConditionalGeneration` |
| `qwen3_5` | `Qwen3_5ForConditionalGeneration` |
| `qwen3_5_moe` | `Qwen3_5MoeForConditionalGeneration` |

首次查询某个内置名称时，`get_model_by_name`导入对应模块并触发`@register_model(...)`，
随后返回实际模型类；未知名称返回`None`，名称按原字符串精确匹配。
重复导入使用Python的模块缓存，装饰器不会再次执行。

导入`fsdp_turbo.models.utils`只初始化父包并读取`_BUILTIN_MODELS`，不会导入或注册任何模型类；
注册发生在对应modeling模块首次被导入时。`models.utils`自身只提供注册和查询函数，
不反向导入模型实现，避免循环导入。仅导入`fsdp_turbo`或不经过`models`的其他子模块，
不会触发模型导入。

也可以通过包属性按需导入模型类：

```python
from fsdp_turbo.models import Qwen3_5ForConditionalGeneration
```

按需导入某个模型模块时，会同时执行其Transformers、PyTorch、算子与设备检测等依赖。
若该模块导入失败，异常会从查询或属性访问处向上传播，但不影响未导入的其他模型。

该类注册表独立于Transformers的`AutoConfig` / `AutoModel`注册表。
通过Transformers以`trust_remote_code=False`加载Kimi时，需要先调用模型包提供的注册函数，
把仓库内的配置和模型类注册到Transformers：

```python
from fsdp_turbo.models.kimi.kimi_k3 import register_kimi_k3

register_kimi_k3()
```

该函数与上文的`@register_model(...)`注册表是两套独立机制；完整加载流程见
[Kimi K3示例](../../../examples/kimi_k3/README.md)。
