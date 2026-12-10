# GLM-5.3-Flash 使用指南

## 目录

- [GLM-5.3-Flash 使用指南](#glm-53-flash-使用指南)
  - [版本说明](#版本说明)
    - [参考实现](#参考实现)
    - [变更记录](#变更记录)
  - [环境安装](#环境安装)
    - [1. 环境准备](#1-环境准备)
    - [2. 环境搭建](#2-环境搭建)
    - [3. 安装配套版本的 Triton Ascend](#3-安装配套版本的-triton-ascend)
    - [4. 安装 fla-npu](#4-安装-fla-npu)
    - [5. 安装 cann-ops-transformer](#5-安装-cann-ops-transformer)
  - [数据集准备及处理](#数据集准备及处理)
  - [训练](#训练)
    - [1. 配置参数](#1-配置参数)
    - [2. 启动训练](#2-启动训练)
  - [长序列与并行配置建议](#长序列与并行配置建议)
  - [环境变量声明](#环境变量声明)
  - [注意事项](#注意事项)

## 版本说明

当前目录提供 GLM-5.3-Flash 在 FSDPTurbo 训练流程中的示例配置。模型实现位于 `fsdp_turbo/models/glm5_next`，训练配置和启动脚本位于 `examples/glm5.3_flash`。

### 参考实现

```shell
url=https://huggingface.co/zai-org/GLM-5.3-Flash-BF16/tree/main
```

### 变更记录

2026.10.25: 首次支持 GLM-5.3-Flash 模型

---

## 环境安装

### 1. 环境准备

【模型开发时推荐使用配套的环境版本】

请参考[安装指南](../../docs/zh/training/install_guide.md)，完成昇腾软件安装。

推荐环境版本如下：

| 组件 | 推荐版本 |
|------|----------|
| Python | 3.12 |
| torch | 2.10.0 |
| TorchNPU | 2.10.0.post4 及以上 |
| CANN | 9.2.0 及以上 |

### 2. 环境搭建

拉取 FSDPTurbo 代码仓，并进入代码仓根目录：

```bash
git clone https://gitcode.com/Ascend/FSDPTurbo.git
cd FSDPTurbo
pip3 install -e .
```

执行如下指令安装基础依赖：

```bash
# 安装transformer库
pip install transformers==5.17.0
pip install tiktoken==0.13.0
```

### 3. 安装配套版本的 Triton Ascend

GLM-5.3-Flash 的 KDA（Kimi Delta Attention）等线性注意力融合算子基于 Triton 实现，在昇腾环境下需要安装配套版本的 Triton-Ascend。

安装 triton：

```bash
pip install triton==3.6.0
```

安装 triton_ascend：
下载版本转测里面的 triton_ascend 3.6.0 版本进行安装。

KDA算子实现依赖`fsdp_turbo.ops.kda`模块（`modeling_glm5_next.py`中的`chunk_kda`来自该模块）。如需Ascend C/Triton Ascend加速实现，可额外安装`triton-ascend-kernels`包，安装步骤如下：

<term>Atlas A3训练系列产品</term>安装步骤：

```bash
# 拉取 triton-ascend-kernels 代码仓
git clone https://gitcode.com/mhh111/triton-ascend-kernels.git
cd triton-ascend-kernels
git checkout kda_a5_cp
pip install -e . --no-build-isolation --no-deps
cd ..
```

### 4. 安装 fla-npu

安装 fla-core、fla-linear-attention：

```bash
pip install fla-linear-attention==0.5.2
```

GLM-5.3-Flash 适配包含 AscendC KDA wrapper，需安装 fla-npu 以保证相关模块可正常导入。

方式1（推荐）：安装 flash-linear-attention-npu 每日构建的 whl 包
从 flash-linear-attention-npu 每日构建的网站上安装最新的 whl 包：

```bash
pip install --no-deps *.whl
```

方式2：源码安装

```bash
git clone https://github.com/flashserve/flash-linear-attention-npu
cd flash-linear-attention-npu
```

安装步骤可参考 fla-npu 仓 README：[flash-linear-attention-npu](https://github.com/flashserve/flash-linear-attention-npu/blob/main/README.md)，参考"源码一键编译并生成 wheel"完整 fla 编译。

```bash
# fla需安装gawk
python -m pip install -r requirements.txt
# 检查编译环境满足要求, 如果不满足需解决
python scripts/check_npu_env.py
# FLA_NPU_SOC对应Atlas A2训练系列产品/Atlas A3训练系列产品/Ascend 950PR&950DT系列产品分别填ascend910b/ascend910_93/ascend950
FLA_NPU_BUILD_ARGS="-j256" FLA_NPU_SOC=ascend910_93 python scripts/build_wheel.py
# 编译成功后安装
pip install --force-reinstall --no-cache-dir --no-deps ./dist/*.whl
cd ..
```

安装后检验 fla-npu 是否安装成功：

```bash
pip list | grep fla
```

### 5. 安装 cann-ops-transformer

```bash
git clone https://atomgit.com/cann/ops-transformer.git && cd ops-transformer
bash build.sh --pkg --soc=ascend910_93 -j16  # 全部算子编译
./build_out/cann-ops-transformer-*linux*.run --install-path=/指定路径
source指定路径下的set_env.sh
```

---

**参数说明**：

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `--src` | - | 官方 GLM-5.3-Flash-BF16 权重 |
| `--dst` | - | 输出目录（自包含 bf16 HF 检查点） |
| `--num-hidden-layers` | **无** | 保留的语言模型层数，建议至少 4 层以上，需包含 KDA+DSA 结构 |
| `--n-routed-experts` | **无** | 保留的专家个数，需能被 `expert_parallel_size` 整除 |

`--num-hidden-layers` 与 `--n-routed-experts` **没有默认值**，必须通过命令行显式传入。

**说明**：

- 转换在单进程 CPU 上完成，**按需流式读取源分片**：只载入保留的层与专家（4 层 + 64 专家只需几十 GiB 主机内存），不再整模型载入；
- 转换会自动完成 fp8→bf16 反量化（按 128x128 block scale）、**官方未融合布局 → 本仓库融合布局的拼接**（q/k/v → `qkv_proj`、`q_conv1d/k_conv1d/v_conv1d` → `conv1d`、`gate/up` → `gate_up_proj`、逐专家权重 → 融合专家张量、`hc_attn_*/hc_ffn_*` → `attn_hc.*/ffn_hc.*`）、层截断（同步裁剪 `layer_types` / `mlp_layer_types` / `indexer_types`）、专家裁剪，并清理 config.json 中的 `quantization_config`，tokenizer/processor 文件随同拷贝；
- 转换结束前会用 `load_state_dict(strict=True)` 反证所有权重都已从源检查点加载；若某个参数没被翻译出来会直接报错，不会静默存成随机初始化；
- Vision tower 与多模态融合结构保持不变；
- 训练侧无需再手工修改 `config.json` 的层数/专家数字段，也不要手工清除 `quantization_config`（会导致 fp8 张量被当作 bf16 垃圾数据加载）。

---

## 数据集准备及处理

- 使用**geo3k数据集**训练：参考[针对VL模型的数据构造 · 使用真实数据集](../../docs/zh/training/geo3k_finetune_guide.md)

## 训练

### 1. 配置参数

训练配置文件为 [config.yaml](./config.yaml)。

【模型路径配置】

将 `model_name_or_path`、`tokenizer_name_or_path` 指向权重路径：

```yaml
model:
  model_name_or_path: "zai-org/GLM-5.3-Flash-BF16"
  tokenizer_name_or_path: "zai-org/GLM-5.3-Flash-BF16"
  torch_dtype: "bf16"
```

**说明**：代码仓中已包含适配 FSDPTurbo 的模型实现文件 `fsdp_turbo/models/glm5_next`，无需额外下载或替换。

【数据配置】

根据实际情况修改 `config.yaml` 中的数据路径：

```yaml
data:
  dataset_path: "/path/to/dataset.json"
  max_seq_length: 2048
  is_multimodal: true
```

【检查点保存配置】

```yaml
checkpoint:
  output_dir: "./output/GLM-5.3-Flash"
  save_steps: 10000
  save_optim: true
  load_optim: true
  resume_from_checkpoint: null   # 断点续训时指向待恢复的检查点
```

【主要配置项说明】

| 配置项 | 配置路径 | 参数说明 | 取值 |
|--------|----------|----------|------|
| `expert_parallel_size` | `distributed` | EP专家并行度，值为1时不开启，仅对MoE模型生效 | 默认 `16` |
| `ulysses_parallel_size` | `distributed` | Ulysses CP 序列并行度；只开它时 MLA/DSA 与 KDA 都走 Ulysses | 默认 `1` |
| `kcp_parallel_size` | `distributed` | KCP 状态并行度；大于 1 时 MLA/DSA 走 KV-AllGather + 矩阵吸收，KDA 走 KCP。与 `ulysses_parallel_size` 同域，同时开启时必须相等 | 默认 `1` |
| `kda_implementation` | `model`（config.json） | KDA 实现选择 | `triton` / `eager` |
| `causal_conv1d_implementation` | `model`（config.json） | KDA 短卷积实现选择 | `triton` / `eager` |
| `dsa_implementation` | `model` | DSA 注意力实现选择 | `sfa` / `dense` |
| `indexer_implementation` | `model` | DSA indexer 实现选择 | `triton` / `eager` |
| `npu_fused_attention` | `model` | NPU 融合注意力开关（MLA/DSA 文本注意力与视觉塔） | 默认 `1` |
| `use_fused_clipped_swiglu` | `model` | 专家 MLP 门控激活使用 CANN 融合 clipped SwiGLU 单算子（clamp + `silu(gate) * up`）；关闭时退回 eager 的 clamp + silu 组合 | 默认 `false` |
| `recompute` | `memory` | 重计算开关，开启后节省显存占用 | 默认 `true` |
| `chunk_loss` | `memory` | chunk loss 开关，需与 `chunk_loss_size` 配套 | 默认 `true` |

【单机运行配置】

启动脚本 [run.sh](./run.sh) 默认按单机 16 卡配置：

```shell
NNODES=1
GPUS_PER_NODE=16
MASTER_ADDR=127.0.0.1
MASTER_PORT=29500
NODE_RANK=0
```

如需改为其他卡数，需同步调整 `GPUS_PER_NODE` 与 `distributed.expert_parallel_size`（专家个数需能被 EP 并行度整除）。

【多机运行配置】

使用 [run_multinode.sh](./run_multinode.sh)，通过 `HOSTS` 列表（master 优先）静态分配 rank，所有节点执行相同命令即可：

```shell
MASTER_ADDR=10.0.0.1 HOSTS=10.0.0.1,10.0.0.2 bash run_multinode.sh
```

### 2. 启动训练

完成环境安装、检查点转换和数据路径配置后，执行：

```shell
cd FSDPTurbo
bash examples/glm5.3_flash/run.sh
```

训练日志默认写入 `examples/glm5.3_flash/log/train_glm53flash.log`。

`run.sh` / `run_multinode.sh` 已把仓库根目录加进 `PYTHONPATH`。若手动
`python examples/glm5.3_flash/train.py` 启动，必须自己带上，否则 `import fsdp_turbo`
会落到 site-packages 里安装的旧副本（配置校验、modeling 都与本仓库不一致）：

```shell
PYTHONPATH=$PWD torchrun ... train.py --config examples/glm5.3_flash/config.yaml
```

配置里的 `distributed.cp_plan.ulysses_function_patches` / `kcp_function_patches`
必须显式写成 `[]`（GLM-5.3-Flash 的 CP 前向内置于 modeling），不能留空不写。

---

## 长序列与并行配置建议

GLM-5.3-Flash 的 CP 前向已内置于模型实现（`Glm5NextModel` / `Glm5NextTextAttention` / `Glm5NextTextLinearAttention`），开启 CP 无需额外配置 patch。

**开启 `kcp_parallel_size > 1` 即进入 KV-AllGather + KCP 模式：**

- **MLA/DSA 层**：序列保持连续分片，每层只 all-gather 压缩 KV latent（`kv_lora_rank`），把 `W_UK`/`W_UV` 折进 query 后对本 rank 的因果前缀做一次 `npu_sparse_flash_attention`；query 与输出都不通信。要求 `dsa_implementation: "sfa"`，dense 路径会回退到 Ulysses。
- **KDA 线性注意力层**：走 KCP 状态并行，每个 rank 保留全部 head 与本地序列分片，卷积 halo 与 delta-rule 递推状态由 kernel 跨 rank 传递。

只设置 `ulysses_parallel_size > 1` 时，两类层都走 Ulysses 的 head/sequence all-to-all；两者描述同一个 CP 域，同时开启时必须相等。

KV-AllGather 路径的前提：`data.batch_size = 1`、`dsa_implementation: "sfa"`、模型会把融合序列 pad 到 `cp_size * index_kpool`（每个 rank 的本地长度须为 `index_kpool` 的整数倍）、不支持 cache 与左侧 padding。连续分片下越靠后的 rank 因果前缀越长，DSA indexer 评分量理论最坏约为平均值的 2 倍。

不同序列长度下的推荐配置（`config.yaml` 的 `model` 段，chunk loss 在 `memory` 段）：

**序列长度 <= 256K**：
建议开Ulysses cp

```yaml
model:
  indexer_implementation: "triton"
  dsa_implementation: "sfa"

ep_plan:
  dispatcher: "custom_ep_forward_fused"

memory:
  chunk_loss: true
  chunk_loss_size: 8192
```

**序列长度 >= 512K**（eager indexer 的 `[B, S, NH, P]` fp32 score 张量与 dense mask 均会 OOM，需切换 SFA 路径）：
建议开kcp + kvallgather-cp

```yaml
model:
  indexer_implementation: "triton"
  dsa_implementation: "sfa"
  npu_fused_attention: 1

ep_plan:
  dispatcher: "chunkmoe"
  moe_chunk_size: 4096
  chunk_moe_recompute: true

memory:
  chunk_loss: true
  chunk_loss_size: 8192
```

**性能优化配置**：

- [重计算](../../docs/zh/features/recompute.md)：

```yaml
memory:
  recompute: true   # true 表示开启，false 表示关闭
  recompute_plan:
    # Vision tower (runs on the full sequence under Ulysses CP).
    - model.visual.blocks.{*}
    # LM decoder layers (run on the local CP shard; one unit per layer).
    - model.language_model.layers.{*}
```

- [chunk loss](../../docs/zh/features/chunk_loss.md)：

```yaml
memory:
  chunk_loss: true          # true 表示开启，false 表示关闭
  chunk_loss_size: 8192      # 计算loss时在seq维度切分成大小为chunk_loss_size的小块进行计算
```

与 CP 同时开启时无需额外开关：GLM-5.3-Flash 的模型 forward 自带 CP chunk loss 路径（全局标签移位 + 跨 rank 归一化），`memory.chunk_loss: true` 与 CP 可直接组合。

---

## 环境变量声明

| 环境变量 | 描述 | 取值说明 |
|----------|------|----------|
| `ASCEND_LAUNCH_BLOCKING` | NPU 算子同步执行调试开关 | 默认 `0` |
| `TASK_QUEUE_ENABLE`      | 用于控制开启task_queue算子下发队列优化的等级 | `0`: 关闭<br>`1`: 开启Level 1优化<br>`2`: 开启Level 2优化 |
| `CPU_AFFINITY_CONF`      | 控制CPU端算子任务的处理器亲和性，即设定任务绑核 | 设置`0`或未设置: 表示不启用绑核功能<br>`1`: 表示开启粗粒度绑核<br>`2`: 表示开启细粒度绑核 |
| `HCCL_CONNECT_TIMEOUT`   | 用于限制不同设备之间socket建链过程的超时等待时间 | 需要配置为整数，取值范围`[120,7200]`，默认值为`120`，单位`s` |
| `PYTORCH_NPU_ALLOC_CONF` | 控制缓存分配器行为 | `expandable_segments:<value>`: 使能内存池扩展段功能，即虚拟内存特征 |
| `MULTI_STREAM_MEMORY_REUSE` | 配置多流内存复用是否开启 | `0`: 关闭多流内存复用<br>`1`: 开启多流内存复用 |
| `TRITON_ALWAYS_COMPILE`  | 控制Triton算子是否总是重新编译 | `0`: 命中编译缓存时不重复编译<br>`1`: 每次运行强制重新编译（一般用于算子调试） |

---

## 注意事项

1. 启动脚本中的 CANN 路径为示例环境路径，使用前需改为当前机器实际路径。
2. 默认配置使用 16 卡单机训练，运行前请检查 `npu-smi info`，避免占用他人任务。
3. `dsa_implementation: "sfa"` 依赖 `torch_npu.npu_sparse_flash_attention`；如果当前 TorchNPU 不支持该接口，可先切换为 `dense` 做功能验证。
4. 多模态样本的图片 token 展开后实际序列长度可能超过 `max_seq_length`，配置长序列训练时请为多模态 token 预留足够长度预算。
