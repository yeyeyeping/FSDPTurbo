# TileKernels

## 基本介绍

TileKernels是DeepSeek开源的高性能算子库，使用TileLang等技术实现计算内核，并提供Python调用接口。FSDPTurbo将其作为可选算子后端，用于替换模型中对应的计算，同时保留原有实现。

FSDPTurbo仅通过顶层`ops.mhc_post: tilekernels`使用TileKernels的mHC post实现。`tilelang`仍是独立后端，不再承担此实现。mHC的旧布尔开关、独立TileKernels入口和设备注册均已删除。其他算子尚未迁移，不自动修改未接入的模型。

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

mHC后端在模型初始化时通过`set_ops_backend_config(args.ops)`设置进程级配置。builder的`ops=None`保留`model_args.ops`，传入dict时整份替换；空dict、缺少算子键或值为`null`均使用默认优先级，不与旧配置合并。一个进程内以最后一次设置为准，forward、backward和重计算期间保持配置不变。尚未迁移的Engram仍在Block构造时通过`engram_gate_impl`选择实现。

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
