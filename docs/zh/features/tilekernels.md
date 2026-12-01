# TileKernels

## 基本介绍

TileKernels是DeepSeek开源的高性能算子库，使用TileLang等技术实现计算内核，并提供Python调用接口。FSDPTurbo将其作为可选算子后端，用于替换模型中对应的计算，同时保留原有实现。

FSDPTurbo通过顶层`ops.mhc_post: tilekernels`和`ops.sqrtsoftplus_router: tilekernels`选择对应实现。`tilelang`仍是独立后端，不再承担此实现。mHC的旧布尔开关、独立TileKernels入口和设备注册均已删除。其他算子尚未迁移，不自动修改未接入的模型。

Engram Gate通过`model.engram_gate_impl`在`eager`（默认）、`pypto`和`tilekernels`中选择后端，不依赖量化配置。

<br />

## 环境配置

使用TileKernels需要额外安装TileKernels和tilelang：

- 安装tilelang

  ```bash
  git clone --recursive https://github.com/tile-ai/tilelang.git
  cd tilelang
  USE_CUDA=OFF USE_ROCM=OFF USE_ASCEND=ON python -m pip install -v .
  ```

- 安装tilekernels

  ```bash
  git clone --recursive https://github.com/deepseek-ai/TileKernels.git
  cd tilekernels
  # python>=3.12
  python -m pip install -v -e .

  # python<3.12
  python -m pip install --ignore-requires-python -v -e .
  ```

## 通用接入规范

新增TileKernels实现按[多算子后端](op_backends.md)注册到所属算子目录，后端名使用`tilekernels`，不再扩充TileKernels专属布尔开关。顶层`ops`配置由`FSDPTurboConfig.validate_ops_config`校验，经训练入口、builder和ModelArgs传给组件。

后端选择依据`ops`配置、默认优先级和实现的设备范围，不将历史测试shape写成分流规则。缺少实现或依赖时按统一规则回退，显式配置不可用时告警；输入错误、设备型号限制和内核执行错误直接抛出。拷贝、精度转换、保存状态和反向都应计入对应测量范围；单算子通过不等于整模型训练已验收。

mHC和sqrtsoftplus router后端在模型初始化时通过`set_ops_backend_config(args.ops)`设置进程级配置。builder的`ops=None`保留`model_args.ops`，传入dict时整份替换；空dict、缺少算子键或值为`null`均使用默认优先级，不与旧配置合并。一个进程内以最后一次设置为准，forward、backward和重计算期间保持配置不变。尚未迁移的Engram仍在Block构造时通过`engram_gate_impl`选择实现。

## 算子使用指导

后续新增算子在本节末尾追加独立小节，沿用“配置、执行契约、性能建议”的结构。

### mHC post

#### 配置

在DeepSeek-V4.1的`examples/deepseek_v41/config.yaml`、`config_A5.yaml`或使用中的`config_tnd.yaml`中设置：

```yaml
ops:
  mhc_post: tilekernels
```

显式配置后优先尝试TileKernels，不按shape分流；使用PyTorch实现可设为`eager`，优先使用CANN实现可设为`ascendc`。pre由自己的`ops.mhc_pre_sinkhorn_premix`控制，省略或填写`null`时按默认优先级选择。

直接调用前先用`set_ops_backend_config({"mhc_post": "tilekernels"})`设置配置，再调用`from fsdp_turbo.ops.mhc import mhc_post`导出的接口，无需传`backend`。CPU参考可将配置改为`{"mhc_post": "eager"}`；显式选择`tilekernels`但设备不适用或依赖缺失时仍会回退，性能测试需确认实际执行的是目标内核。

Python中使用`FSDPTurboConfig(ops={"mhc_post": "tilekernels"})`；训练入口向`build_deepseek_v41_model(ops=config.ops, ...)`传入配置组。完整样例见[多算子后端](op_backends.md)。

DeepSeek-V4.1的原生BSND KV-AllGather CP支持mHC的`ascendc`与`eager`后端，禁止显式选择TileKernels post。TND的post按token独立计算，接口语义兼容，但packed训练未验证；fused compressor的packed限制已放开（支持多文档TND），fused indexer的packed限制保持不变。

#### 算子输入

NPU路径要求<term>Ascend 950PR&950DT系列产品</term>，输入如下：

| 输入          | 形状                                   | 精度       |
| ----------- | ------------------------------------ | -------- |
| 子层输出x      | `[batch, seqlength, hidden_size]`    | BF16     |
| 残差residual | `[batch, seqlength, 4, hidden_size]` | BF16     |
| 扩展权重post   | `[batch, seqlength, 4]`              | 入口转FP32 |
| 混合权重comb   | `[batch, seqlength, 4, 4]`           | 入口转FP32 |

输入在同一设备，adapter负责连续化并保留转换的梯度。反向由autograd自动触发，返回四个输入的梯度，仅支持一阶。eager后端为PyTorch参考，不代表运行TileKernels内核。

#### Ascend TVM-FFI临时兼容补丁

本分支保留混合CANN pre backward与TileKernels post训练链路的输出分配规避方案。首次TileKernels mHC post调用在内核执行前，将Ascend TVM-FFI的`supports_callee_allocated_outputs`设为`False`，并关闭进程内TileLang缓存，避免复用旧输出ABI。Cython及已关闭该能力的后端不受影响。

所需内部API缺失时仅告警并跳过补丁，继续执行已安装后端的输出分配策略。此补丁具有进程级副作用，切换后端后应启动新进程；上游修复并完成混合训练回归后再移除补丁、恢复缓存。该方案尚需目标设备端到端验证，不代表SIGSEGV根因已确认或修复。

#### 性能建议

以下是<term>Ascend 950PR&950DT系列产品</term>上的历史完整前向加反向结果，并非本次重构复测。实测使用上述4路残差、连续BF16激活和FP32权重；加速比为“CANN耗时 / TK耗时”。

| batch | seqlength | hidden\_size | 加速比    | 建议               |
| ----- | --------- | ------------ | ------ | ---------------- |
| 1     | 8192      | 4096         | 1.818× | 有收益，建议在目标环境验证后开启 |
| 1     | 8192      | 5120         | 1.819× | 有收益，建议在目标环境验证后开启 |
| 1     | 1024      | 4096         | 0.899× | 更慢，建议关闭          |
| 1     | 1024      | 5120         | 0.821× | 更慢，建议关闭          |
| 1     | 4096      | 4096 / 5120  | 1.6x   | 建议开启             |

### Engram Gate

在DeepSeek-V4.1配置中开启：

```yaml
model:
  engram_gate_impl: tilekernels
```

`model.engram_gate_impl` 统一选择Engram实现，默认 `eager`：

| 取值 | 实现 |
| --- | --- |
| `eager` | 原生 `Engram` |
| `pypto` | 现有 `FusedEngram`，使用PyPTO-Pro融合路径 |
| `tilekernels` | `TileKernelsEngram`，保留原查表和WKV投影，只替换归一化、相关性、signed-sqrt、sigmoid、mask和残差更新组成的gate子图 |

`pypto` 保留现有行为：缺少PyPTO-Pro依赖时告警并使用torch参考实现。
`tilekernels` 缺少依赖时明确报错，不自动切换后端。

取值在 `FSDPTurboConfig.__post_init__` 中校验，通过示例train.py和builder传入ModelArgs，
Block构造时选择对应类。原生KV-AllGather CP要求 `engram_gate_impl: eager`。

旧的 `model.use_fused_engram` 和 `model.tilekernels.engram_gate` 已移除，请迁移为此参数：
旧TileKernels开关为true时选 `tilekernels`；否则旧fused开关为true时选 `pypto`；
两个旧开关均关闭时选 `eager`。

NPU路径要求Ascend 950、BF16 hidden/KV、4路Hyper-Connection，且hidden size为256的
倍数。adapter将TileKernels返回的融合权重梯度归约并拆分为query/key参数梯度，仅支持
一阶；CPU注册项提供等价torch参考。

### sqrtsoftplus router

#### 配置

```yaml
ops:
  sqrtsoftplus_router: tilekernels
```

以`ops.sqrtsoftplus_router`替代旧`model.tilekernels.tilekernels_sqrtsoftplus_router`布尔开关；原开关为false时设为`eager`，为true时设为`tilekernels`。省略或设为`null`按统一优先级自动选择，并不表示关闭。示例配置显式使用`eager`以保留原默认计算路径。初始化沿用ModelArgs的`ops`传递链，无需新增布尔字段。

Gate仅在`score_func="sqrtsoftplus"`、`norm_topk_prob=True`且`topk>1`时调用语义入口`fsdp_turbo.ops.sqrtsoftplus_router.sqrtsoftplus_router`。其他评分方式、未归一化路由及topk=1保留原计算路径。该算子不改变投影、温度缩放、EP分发或`fixed_router`替换。模型适配器在绑定原生BSND KV-AllGather CP多卡通信组时校验并拒绝显式选择TileKernels router，不向通用FSDPTurboConfig添加模型专属限制；CP配置应显式设置`eager`，避免默认优先级选择未经验证的融合路径。

#### 执行契约

输入logits为FP32的`[tokens, experts]`，所有输入在同一设备。图像bias与布尔image_mask必须成对提供。先计算`sqrt(softplus(logits))`，bias仅参与topk选路，再从无bias的分数中gather，除以选中分数之和加`1e-20`，最后乘以route_scale。输出依次为FP32权重和int64专家索引；bias和索引无梯度。

TileKernels实现要求<term>Ascend 950PR&950DT系列产品</term>和`1<topk<=min(32, num_experts)`，负责连续化以及bias转FP32，仅支持logits的一阶梯度。eager实现支持CPU及其他PyTorch设备，允许`1<topk<=num_experts`。输入错误、设备型号限制及内核执行错误直接抛出，不按shape自动回退。

正反向内核均在forward前解析，依赖缺失按[多算子后端](op_backends.md)规则回退；反向失败不切换实现。直接使用时先调用`set_ops_backend_config({"sqrtsoftplus_router": "tilekernels"})`，再调用语义入口；同进程配置共享及生命周期约束与mHC一致。

#### 性能建议与验证范围

本次重构未运行本地测试或目标设备测试。现有测试已迁移到新注册接口，覆盖eager数值和梯度、布局转换、图像bias、依赖回退及执行错误传播；CPU替身不能验证真实TileKernels内核数值或性能。启用前需在目标环境验证路由索引及权重、反向梯度、固定路由、重计算和完整训练，并将拷贝及转换计入耗时。无本次实测加速比。
