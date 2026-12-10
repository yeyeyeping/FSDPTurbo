# DeepSeek-V4.1-Flash FSDP 训练示例

本目录独立适配 `deepseek-ai/DeepSeek-V4.1-Flash`
（`model_type=deepseek_v41`），不会修改或覆盖 `examples/deepseekv4` 中的旧版
DeepSeek-V4-Flash 示例。

官方模型仓库当前只发布了 `inference/model.py` 参考实现，没有发布可训练的
Transformers `deepseek_v41` 建模模块。所需参考源码已固定复制到
`fsdp_turbo/models/deepseek/deepseek_v41/`：

- `inference/model.py`
- `inference/engram.py`
- `inference/vision.py`
- `inference/image_processor.py`

源码对应 revision `dba1be0a40aa45a94ad051997016db3960a90277`，运行示例时不再
动态下载或加载模型 Python 文件。模型结构优先读取 `model.config_path`，未设置时读取
`model.model_name_or_path/config.json`；tokenizer 从 `model.tokenizer_name_or_path` 读取。

`model_args.py` 中的参考架构字段从上述官方 `inference/model.py` 拆分而来。
该固定版本的[上游许可证](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/blob/dba1be0a40aa45a94ad051997016db3960a90277/LICENSE)
为 MIT，版权声明为 `Copyright (c) 2023 DeepSeek`；文件头保留上游版权及完整 MIT 许可文本。
FSDPTurbo 新增的训练配置和后端选择等修改遵循本仓库的 Apache-2.0 许可证。

语言模型适配代码按职责拆分在同一模型目录内：

| 文件 | 职责 |
|---|---|
| `model_args.py` | `ModelArgs` 模型结构参数 |
| `layers.py` | 基础层、词表输出头、MoE 和 MHC 解码层 |
| `engram/engram.py` | Engram 残差模块、哈希布局和 n-gram 哈希状态 |
| `engram/host_offload_engram.py` | `HostOffloadEngram`（ElasticBuffer）与 `TorchHostOffloadEngram`（PyTorch）存储后端 |
| `engram/engram_optimizer.py` | 稠密与稀疏优化器编排、活跃行 Adam、调度器及 checkpoint 工具 |
| `runtime.py` | 跨层注意力缓存 |
| `utils.py` | 模型内共用的序列边界、RoPE 频率拼接和临时 dtype 工具 |
| `compressor.py` | KV 压缩投影与池化 |
| `indexer.py` | 稀疏索引与候选块选择 |
| `attention.py` | 滑动窗口和压缩稀疏注意力 |
| `dspark.py` | DSpark 推测解码组件与采样 |
| `model.py` | Transformer 装配、前向及原有类和函数的兼容导出 |

组件导入统一使用 `from fsdp_turbo.models.deepseek.deepseek_v41.model import ...`。
拆分不改变参数名称与 checkpoint 路径；各组件共用 `runtime.py` 的跨层注意力缓存。`attention_mask`、`sfa_layout` 和 `cu_seqlens` 通过前向参数显式传递，不再依赖全局上下文。

`fsdp_turbo.models.deepseek.deepseek_v41` 已移除参考实现自身的 inference tensor parallel 分支及
对应的 `world_size`、`rank` 全局状态，通过 FSDPTurbo `ops/` 语义层分发可反向传播的 attention/mHC 算子（含 CPU 兜底和
NPU 实现），并提供图文 causal-LM loss 接口。模型专用 processor 按官方协议生成
`images` 和 `token_types`，视觉塔与语言模型可联合反向。训练并行由 FSDPTurbo 统一
管理：共享专家 SwiGLU 使用 TP，打包后的路由专家使用 EP，其余模块使用 FSDP2。

```bash
cd examples/deepseek_v41
bash run.sh
```

训练head的计算精度由YAML中的`model.head_compute_dtype`控制。<term>Atlas A3训练系列产品</term>、<term>Ascend 950PR&950DT系列产品</term>和
TND示例均设为`bf16`，使用BF16 head + FP32 CE；未配置该字段时框架默认`fp32`：

```yaml
model:
  head_compute_dtype: "bf16"
```

`head_compute_dtype` 只控制词表投影的矩阵乘法精度，不改变参数存储或优化器配置。
logits 转为 FP32 后计算交叉熵；BF16 模式返回的 logits 为 BF16。
BF16 投影存在舍入差异，启用后应对比 loss 曲线、梯度范数及训练吞吐。

在昇腾 NPU 上还可以设置 `head_compute_dtype: "hf32"`：输入和 head 权重在投影时转为
FP32，head 前向及反向矩阵乘临时启用
`torch_npu.npu.matmul.cube_math_type = torch_npu.npu.CubeMathType.USE_HF32`，
计算完成或发生异常后恢复原设置。HF32 是矩阵乘计算模式，返回的 logits 和交叉熵仍为
FP32，参数存储和优化器配置不变。该模式要求 NPU 及支持上述接口的 `torch_npu`，
在 CPU/CUDA 或接口缺失时明确报错。HF32 同样存在精度差异，需要在目标设备上验证训练表现。
接口语义参见[昇腾文档](https://www.hiascend.com/document/detail/zh/Pytorch/latest/apiref/customapi/docs/zh/custom_APIs/torch_npu-npu/torch_npu-npu-matmul-cubeMathType.md)。

模型结构参数优先从 `model.config_path` 指定的 JSON 文件读取；未设置时读取
`model.model_name_or_path/config.json`。选中的文件不存在时直接报错，不回退到仓库内置配置。
`config_path` 是文件路径，`model_name_or_path` 是目录路径；相对路径按进程工作目录解析。
默认不读取官方发布的 FP8/FP4 权重，模型参数以 BF16 随机初始化；启用
`model.load_pretrained_weights` 时则从已反量化的 BF16 HuggingFace safetensors 初始化。

```yaml
model:
  model_name_or_path: /path/to/DeepSeek-V4.1-Flash
  config_path: /path/to/custom_model_config.json  # 可省略，优先于模型目录中的 config.json
```

TND 示例配置使用 `data.dataset_path` 指向 packed JSONL 数据集；每条记录的
`documents` 包含一个或多个已预处理文档。准备好 `messages + images` 格式的
JSONL后，用本目录的`examples/deepseek_v41/data_process/pack_deepseek_v41_tnd.py`打包。图像路径应为绝对路径，或相对于
运行时工作目录可解析。

```json
{"messages":[{"role":"user","content":"描述这张图片"},{"role":"assistant","content":"图片内容是……"}],"images":["/path/to/image.jpg"]}
```

## 使用虚构图文数据测试

`generate_mock_data_for_vlmodel.py` 改编自 MindSpeed-MM 的同名脚本，可生成固定图片尺寸、
图片数量和文本长度的重复样本，用于验证训练链路与测量吞吐。它使用本模型的 tokenizer、
对话模板和图片网格规则，统计图片展开后的序列长度。

在仓库根目录执行（先安装 FSDPTurbo 依赖）：

```bash
python examples/deepseek_v41/data_process/pack_deepseek_v41_tnd.py \
  --tokenizer_path /path/to/DeepSeek-V4.1-Flash \
  --model_name_or_path /path/to/DeepSeek-V4.1-Flash \
  --pic_width 512 --pic_height 512 --num_pics 2 \
  --text_length 1024 \
  --num_samples 512 --save_dir ./data/mocked_v41
```

默认输出 JSONL 和一张供所有样本复用的随机 JPEG。每条样本的 `images` 都引用该图片的
绝对路径，因此训练进程需要能访问生成目录；多机运行时应将其放在共享存储上。生成器会输出
实际文本 token 数和图文展开后的总 token 数。`--text_length` 是 user 与 assistant
重复文本合计的 token 下限；生成器沿用 MindSpeed-MM 的重复次数公式，并按实际分词结果
补足长度。生成器不限制图文展开后的总长度；超出训练 YAML 的 `data.max_seq_length` 时，
数据加载器会截断文本并保留完整图片。若图片和必要的对话标记本身
超过训练长度，数据加载器会报错。可用 `--output_format json` 输出数组格式。

将生成器输出的 JSONL 绝对路径填入 `data.dataset_path`，保持 `data.is_multimodal: true`，
再运行 `bash examples/deepseek_v41/run.sh`。该数据由重复文本和随机图片组成，仅用于
功能与性能测试。

训练时，`data.max_seq_length` 同时控制纯文本 tokenizer 的截断长度和图文样本在图片
展开后的长度。图文样本超长时，DeepSeek-V4.1 processor 按 prompt/response 长度分配
预算，截去超出的文本；图片 token 区间会完整保留，并同步更新图片在序列中的位置。
若图片和必要的对话标记本身已超过预算，数据处理会报错，需要减少图片数量或尺寸，
或增大 `max_seq_length`。

## 数据格式转换

如果使用数据格式为原生的llava格式，不是上述中json格式，如原llava_instruct.json格式为：

```json
[
  {
    "id": "000",
    "image": "000.jpg",
    "conversations": [
      {
        "from": "human",
        "value":"描述这张图片"
      },
      {
        "from":"gpt",
        "value":"图片内容是……"
      }
    ]
  },
]
```

可以使用下面的脚本进行转换

```bash
bash data_process/convert_llava_for_fsdp_turbo.sh
```

## TND与BSND训练

以`config.yaml`为模板创建本地TND配置副本，例如`config_tnd.local.yaml`，设置
`data.sfa_layout: TND`、`data.batch_size: 1`，并按设备选择顶层`ops.sparse_flash_mla`后端。
`data.sfa_layout: TND`将同一记录里的文档拼接到token维，向SparseFlashMla传递逐文档的
`actual_seq_len`，并隔离注意力、位置编码及loss。现有`config.yaml`保留用于非打包数据。
对packed数据显式设置`BSND`时，同一数据集按batch维填充，便于比较。
TND CP支持融合lightning indexer及其query分块，关闭融合indexer时使用整段FP32索引计算；未安装TND runtime的普通多文档路径仍需关闭融合indexer。
fused compressor支持多文档TND，压缩分组和池化按文档独立进行。

TND attention仅支持`ops.sparse_flash_mla: ascendc`融合路径，不提供eager回退。CANN滑窗路径只接受未传入或全有效的`attention_mask`，含屏蔽token时抛出`NotImplementedError`。含padding的BSND应使用`eager`，mask须覆盖完整KV（含压缩KV）。

```bash
python examples/deepseek_v41/data_process/pack_deepseek_v41_tnd.py \
  --input /path/to/normalized.jsonl \
  --output /path/to/packed.jsonl \
  --tokenizer examples/deepseekv4/tokenizer \
  --model-name-or-path /path/to/DeepSeek-V4.1-Flash \
  --max-seq-length 1024

# After preparing config_tnd.local.yaml, override the packed dataset path at launch.
CONFIG_FILE=config_tnd.local.yaml bash examples/deepseek_v41/run.sh \
  --dataset-path /path/to/packed.jsonl
```

使用同一packed数据集比较TND/BSND时，请另建本地BSND配置副本，显式设
`data.sfa_layout: BSND`并选择相同的`ops.sparse_flash_mla`后端；不要改动原有
`config.yaml`。若比较loss或梯度，两份临时配置还应都关闭`fixed_router`，
并保持种子和其余训练参数一致：当前固定路由按展平后的token序号分配专家，
BSND的padding会改变序号。在<term>Atlas A2训练系列产品</term>/<term>Atlas A3训练系列产品</term>上使用没有压缩KV的
SparseFlashMla路径时，设置`FSDP_TURBO_CMP_MASK_MODE_WITHOUT_KV=3`；<term>Ascend 950PR&950DT系列产品</term>
使用默认值。

## 当前支持范围

| 能力 | 状态 |
|---|---|
| BF16 图文 causal-LM 训练 | 支持 |
| FSDP2 | 支持 |
| 共享专家 SwiGLU tensor parallel | 支持 |
| 路由专家 expert parallel | 支持 |
| Padding attention mask | 支持 |
| Packed TND/BSND SparseFlashMla 训练 | 支持；需配套 CANN 算子包 |
| 官方 FP8/FP4 checkpoint 加载 | 暂不支持 |
| V4.1 attention tensor parallel | 暂不支持 |
| V4.1 BSND KV-AllGather CP | 支持非打包文本、图文及右侧padding，可配合Block重计算和[Chunk Loss](#chunk-loss) |
| CSA2 跨层压缩状态与稀疏索引结构 | 支持构造与结构验证 |
| CANN Compressor/CompressorGrad 融合压缩算子 | 可选；设置 `ops.compressor: ascendc` |
| Lightning Indexer 融合算子 | 可选；支持<term>Atlas A3训练系列产品</term>（Ascend 910_93）、Ascend 910B/910C和Ascend950DT |
| SparseLightningIndexerKLLossGrad 融合算子 | `model.indexer_loss_coeff` 默认为 `0.0`，设为正值时启用辅助梯度。`model.use_fused_lightning_indexer_loss` 默认为 `false`，使用 PyTorch；设为 `true` 时优先使用融合 SLIG，缺少算子或输入形状不受支持时回退到 PyTorch。 |
| LightningIndexerKLLoss 融合算子 | 设置 `model.track_indexer_kl_loss: true` 且 `model.indexer_loss_coeff > 0`，在日志步记录 `Indexer KL`。`model.use_fused_indexer_kl_loss` 控制 KL 标量计算：默认 `true`，优先使用融合算子，不支持时回退；设为 `false` 时使用输入设备上的 PyTorch 实现。指标按有效 query 取平均、跨层求和并乘以 `indexer_loss_coeff`，不参与梯度计算。 |
| MhcPreSinkhornPremix/MhcPost融合算子 | 顶层`ops.mhc_pre_sinkhorn_premix`和`ops.mhc_post`设为`ascendc`；设为`eager`使用PyTorch实现 |
| TileKernels sqrtsoftplus router | 设置顶层`ops.sqrtsoftplus_router: tilekernels`，支持归一化sqrtsoftplus路由且topk>1；显式`eager`保留PyTorch路径，省略配置自动选择。详见[TileKernels](../../docs/zh/features/tilekernels.md#sqrtsoftplus-router) |
| TileKernels MhcPost | Ascend 950PR&950DT系列产品可选；设置顶层`ops.mhc_post: tilekernels`，仅替换post |
| Engram Gate后端 | `ops.engram_gate`取`eager`（默认）、`pypto`或`tilekernels`；TileKernels在Ascend 950PR&950DT系列产品上保留查表与WKV、仅替换gate |
| Clipped SwiGLU 前反向融合 | 可选；设置 `model.use_fused_clipped_swiglu: true`，模型的 `swiglu_limit` 必须大于 0 |
| Inplace-RoPE Triton算子 | 可选；设置 `ops.inplace_rope: triton` |
| DeepGEMM attention输出投影 | 可选；设置顶层`ops.einsum: deepgemm`，仅优化BF16 NPU的`wo_a` |
| 视觉 FlashAttentionScore/Grad 融合算子 | 可选；设置 `ops.vision_flash_attention: ascendc`；仅支持 BF16 |
| CSA2 activation recompute | BSND CP和TND支持Block重计算，跨层状态显式传递 |
| Engram BF16 训练、哈希表常驻行切分 | 支持（CPU 两进程已验证） |
| Engram Host BF16 + ActiveRowAdam FP32 moments | 已接入可选后端；ElasticBuffer 需要配套 CANN 算子包 |
| DSpark 训练 | 暂不支持 |

未支持的路径在适配器或配置中会显式拒绝/关闭，避免把旧 V4 的实现误用于 V4.1。

融合索引开关开启后会读取当前NPU型号并自动选择实现：<term>Atlas A3训练系列产品</term>（Ascend 910_93）、
Ascend 910B/910C使用`LightningIndexerV2/SparseLightningIndexer`，Ascend950DT
使用`QuantLightningIndexer/QuantSparseLightningIndexer`。<term>Atlas A3训练系列产品</term>/910B/910C路径要求
安装提供 candidate source/consumer 算子的 `cann_ops_transformer` 或
`cann_ops_transformer_custom`；Ascend950DT 路径需要 Python 3.11、`cannbotdsl`、
`cannbot_arena_net_ops` 和配套 `cann_ops_transformer`，AOT profile 固定
`index_topk=512`，并支持64/128的PA page size。关闭融合索引器时使用PyTorch实现。当前融合路径仅接入训练/整段prefill，尚未接入逐token
decode 的累计序列元数据。

mHC通过顶层`ops`分别选择pre/post后端。`mhc_pre_sinkhorn_premix: ascendc`融合每个Attention/FFN前的projection、Sinkhorn和premix，`mhc_post: ascendc`融合子层输出后的残差混合。训练反向由配套CANN算子处理，包括跨子层传递的`h_pre`梯度。
AscendC路径要求配套算子包包含premix前向、反向及post前向、反向算子，pre要求`hc_mult=4`、`hc_sinkhorn_iters=20`；可用隐藏维规格由安装的算子包决定。`MHCPre`、`MHCPost`保留独立模块边界，参数仍归属于Block。旧mHC开关已移除，完整配置见[多算子后端](../../docs/zh/features/op_backends.md)。

融合压缩开关开启后，压缩率大于 1 的 KV source 层调用训练版 CANN
`Compressor`，反向调用配套的 `CompressorGrad`；压缩率 1 仍保留普通线性投影。
当前模型没有 compressor positional bias，因此向算子传入零 `ape`。该路径要求
`cann_ops_transformer` 与 CANN/torch-npu 版本配套；默认保持关闭，关闭时继续运行
原 FP32 投影、softmax pooling 实现。

BSND训练使用模型原生的KV-AllGather CP。以下示例同时开启分块loss。

```yaml
ops:
  sparse_flash_mla: ascendc
  mhc_pre_sinkhorn_premix: eager
  mhc_post: eager
distributed:
  kv_allgather_parallel_size: 2
```

TP、Ulysses和KCP均设为1，关闭`memory.chunk_batch`。示例Trainer按CP大小和各层压缩比向右补齐序列，补齐后长度须在`data.max_seq_length`以内。各rank传入完整、未移位的`labels`。

SparseFlashMla通过顶层`ops.sparse_flash_mla: ascendc`选择CANN实现；设为`eager`仅支持BSND的PyTorch参考实现。允许开启`model.use_fused_clipped_swiglu`和`ops.vision_flash_attention: ascendc`；Compressor通过顶层`ops.compressor: ascendc`选择CANN实现。mHC通过顶层`ops.mhc_pre_sinkhorn_premix: ascendc`和`ops.mhc_post: ascendc`选择AscendC实现。

Atlas A3训练系列产品和Atlas A2训练系列产品配置`ops.lightning_indexer_v2`及`ops.sparse_lightning_indexer`；Ascend 950PR&950DT系列产品配置`ops.quant_lightning_indexer_v2`及`ops.quant_sparse_lightning_indexer`。每组必须成对配置，未配置时使用非量化eager参考实现。

QLI/QSLI的AscendC实现从`cann_ops_transformer`顶层加载打包算子及metadata入口，使用MXFP4量化模式`quant_mode=5`。依赖包或TorchNPU MXFP4量化能力缺失时，接口跳过该后端的注册；调用时缺少算子或metadata入口则由算子注册表回退到可用后端。

按Block开启重计算时，显式传入跨层KV和索引状态，并完整重放CP/EP通信。

```yaml
memory:
  recompute: true
  recompute_plan:
    apply_modules:
      - model.layers.{*}
    flatten_inputs: true
    early_stop: false
```

图文数据设置 `data.is_multimodal: true` 并使用现有 processor。完整视觉融合后再切分
语言序列，允许图片跨分片，保留 MoE 图像路由，Engram 历史排除图片和 padding。
支持混合纯文本及整批无图；视觉编码仍在各 CP rank 重复执行，不承诺视觉显存随 CP 缩减。

Clipped SwiGLU 融合开关开启后，`swiglu_limit > 0` 的共享专家和路由专家
调用 CANN `ClippedSwiglu`，反向调用配套的 `ClippedSwigluGrad`，融合裁剪与激活计算。
该路径要求 `cann_ops_nn` 同时提供前反向接口及配套 CANN 内核。使用 EP 时，
内置 `all2all`、`allgather`、`chunkmoe`、`mc2`、`domino` 及
`custom_native_eager_forward` 已接入该开关。配置层不限制 dispatcher，
也不要求 `use_fused_ops` 或 `use_swiglu` 为 `true`；其他自定义或 callable dispatcher
需自行接入融合激活。开关开启且 limit 为正时，已接入路径显式选择 clipped SwiGLU。
`custom_native_eager_forward` 保持 FP32 激活、在 down projection 前乘路由权重；内置路径沿用 grouped GEMM
的激活 dtype，在 down projection 后的 combine 阶段乘路由权重。
开关不改变各路径的 dtype、权重乘入位置或参数布局。默认保持关闭，关闭时继续使用原裁剪与
SwiGLU 实现；`swiglu_limit <= 0` 时保留各 dispatcher 的原激活路径。
MC2 遇到任一源 rank 无输入时，所有 rank 统一回退通用 AllToAll。当前融合路径仅支持 eager
autograd 一阶梯度，不包含 TorchAir 图模式或高阶梯度。

DeepGEMM输出投影通过训练YAML的顶层`ops`配置开启：

```yaml
ops:
  einsum: deepgemm
```

`einsum: eager`使用原`torch.einsum`；`einsum: deepgemm`仅替换BF16 NPU的
`wo_a`前向和一阶反向，`wo_b`保持原实现。需要环境中已有兼容的DeepGEMM Ascend；
显式选择但未安装`deep_gemm`时，在rank 0告警一次，并回退到原`torch.einsum`，
前反向仍在输入原设备执行。依赖探测结果按进程缓存；首次调用及变长输入可能触发JIT编译。
已安装但依赖损坏、接口不兼容、JIT或设备执行失败仍报错，不会被回退掩盖。非BF16输入及
DeepGEMM当前不支持的einsum表达式直接使用eager实现。
该选项不能与当前原生KV-AllGather CP同时开启，配置初始化会拒绝该组合。

默认 8 卡拓扑为 `FSDP=4, TP=2, EP=4, expert DP=2`。注意力包含 attention
sink 与 indexed sparse-attention 的特殊头布局，因此当前保持复制，不能直接套用通用
Colwise/Rowwise 规则；`cp_plan` 也保持为空。

## Chunk Loss

非CP训练和原生BSND KV-AllGather CP均可在`memory`下开启分块损失，默认关闭。

```yaml
memory:
  chunk_loss: true
  chunk_loss_size: 512
```

`chunk_loss_size`是本卡每块的token数，须为正整数。有`labels`时，输出头分块计算词表投影和FP32交叉熵，返回`loss`和`logits=None`。没有`labels`时仍返回完整logits。投影支持FP32、BF16和HF32，HF32需要配套的Ascend环境。

BSND CP先在完整序列上移位标签，再切给各rank，保留跨卡边界的预测目标。CP组汇总各卡的loss之和，按全局有效目标数取平均，忽略padding和`-100`。packed-TND CP同样支持`memory.chunk_loss`：在完整打包流上移位并屏蔽文档边界，再按runtime切点分块计算，支持不等长shard和全忽略标签。padding标签须由上游数据处理设为`-100`。可同时启用Block级`memory.recompute`，须设置`flatten_inputs: true`、`early_stop: false`，且重计算范围不能包含head或根模块。

Recompute 与 activation swap 的 plan 可继续匹配 decoder 层，但不能覆盖
`model.head` 或根模块（包括匹配它们的通配符）。分块求导使用的 `torch.func`
不支持这些 wrapper 的 saved-tensor hooks；配置会提前拒绝该组合。

沿用主仓通用实现，跨块权重梯度按传入 head 权重的 dtype 累加。
BF16 head 投影配合 BF16 梯度累加时，该缓冲区占用为
FP32 的一半；logits 仍转换为 FP32 计算交叉熵，loss 也保持 FP32。
多分块低精度累加会引入舍入误差，需要在实际训练中对比 loss 曲线和梯度范数。
FP32/HF32 投影的权重及其梯度累加仍使用 FP32，不具备上述缓冲区减半收益。

## Engram 切分

官方发布配置中的 Engram 位于第 1、14 层（从 0 开始）。每个位置查询
`(4 - 1) × 8 = 24` 个哈希桶，每个桶向量宽 256。两张表分别有
384,006,168 和 384,016,682 行，权重分别约 98.306B 和 98.308B 参数。
Engram 不再保留参考实现的 FP8 `ParallelEngramEmbedding` 路径。存储后端直接决定
表实现；当前支持 PyTorch Host offload 和 CANN `ElasticBuffer` 两种实现。
哈希表沿 EP 域切行，TP/EDP 副本共享相同行分片；小型 `wkv`、`q_weight`、
`k_weight` 仍由所属 Block 的 FSDP 管理。FSDPTurbo 自动把表参数加入 FSDP
的忽略集合，不需要修改 `fsdp_plan`，也不要给表配置通用 TP。

当前训练配置在第 1 层放置一张 384,006,168 行的发布规模 Engram 表；其 BF16
纯权重约为 183.11 GiB，实际运行必须结合切分后的梯度和优化器状态评估容量。

Host Engram 始终先在 meta 上创建表，无需在构造模型时传入 mesh。
其他参数和运行时 buffer 先在 CPU 创建。
`prepare_deepseek_v41_model_for_fsdp` 将普通参数转换为统一 dtype 的 meta 参数，
只搬运 buffer 并保留其值和 dtype，不把完整模型参数搬到设备。
随后 `FSDPTurbo` 根据 EP/FSDP mesh 分片参数并分配本地 Engram 权重，
未加载已有权重时，`initialize_deepseek_v41_model` 统一物化各 rank 的本地参数 shard 并随机初始化；
加载已有权重时，先调用 `initialize_deepseek_v41_model(..., initialize_weights=False)` 只物化本地参数，再调用 `from_pretrained`。
初始化逻辑在 `adapter.py` 中按职责分为三层：

- `_materialize_parameters` 只为尚未物化的本地参数 shard 分配存储，保留共享参数别名和所有 buffer。
- `_init_weights` 只初始化当前模块的直属参数，集中维护 DeepSeek 的 embedding、head、视觉投影、mHC 和按层深度缩放的专家初始化规则；
  专家 `gate_up_proj` 按全局行偏移仅缩放本地 shard 中的 up 部分，无需重新分片。
  视觉投影和归一化类型每个模块只判断一次；完整参数路径仅在 gate/shared-expert 后缀匹配时构造。
- 公共入口 `initialize_deepseek_v41_model` 先物化；`initialize_weights=True` 时再按父模块先于子模块的原有顺序调用 `_init_weights`，
  保持固定种子、固定并行拓扑下的随机采样顺序。Host Engram 仍由自身的 hook 分配和初始化。

初始化采用“先切分、后物化”的流程，不采用整模型 `to_empty()`，并保留 DeepSeek 专用的权重初始化规则。
`_materialize_parameters` 和 `_init_weights` 为内部实现，使用方仍调用原有公共入口。

`device` 仅用于物化 meta 参数；已物化的参数不重新分配，共享参数保持同一对象。
加载已有权重时设置 `initialize_weights=False`，只分配存储，不随机初始化或覆盖已有值，
避免 HF checkpoint 复制到 meta 参数成为 no-op。
CPU Offload 开启时，本地参数 shard 在 CPU 物化；buffer 仍在计算设备上。
示例的 `build_model` 已采用此流程：

```python
model = build_deepseek_v41_model(
    tokenizer=tokenizer,
)
model = prepare_deepseek_v41_model_for_fsdp(
    model, device=device, parameter_dtype=torch.bfloat16,
)
model = FSDPTurbo(config, model)
initialize_deepseek_v41_model(
    model.model,
    device=torch.device("cpu") if config.distributed.fsdp_plan.cpu_offload else device,
    initialize_weights=not config.model.load_pretrained_weights,
)
if config.model.load_pretrained_weights:
    model.model.from_pretrained(config.model.model_name_or_path)
```

不要在切分前对 meta 表调用普通 `model.to()` 或整模型 `to_empty()`；请使用上面的
prepare 和 initialize 函数。优化器应在本地参数物化、初始化或加载后创建。
prepare 会丢弃已有参数值，不适用于已经加载权重的模型；RoPE、哈希常量和已物化的
Host Engram 表不会被 initialize 清空。模型构造入口不接收 mesh，
切分统一由 FSDPTurbo 管理。延后初始化按全局种子、层号和行起点派生随机种子，
在固定拓扑、相同初始种子下可复现；
不保证与先初始化完整表再切分的随机值逐元素一致。

加载已反量化为 BF16 的 HuggingFace safetensors 权重时，必须先应用并行并物化本地参数：

```yaml
model:
  model_name_or_path: /path/to/DeepSeek-V4.1-Flash-BF16
  config_path: examples/deepseek_v41/model_config/config_full_bf16.json
  load_pretrained_weights: true
  pretrained_strict: true
  pretrained_engram_rows_per_chunk: 65536
```

`config_path` 是相对进程工作目录或绝对路径。加载完整官方权重必须使用
`config_full_bf16.json`；它保留发布模型的完整语言/视觉拓扑，同时
关闭当前训练不支持的 MTP/DSpark，并将参数类型设为 BF16。原始 `config.json`
保留发布模型的 FP8/FP4 推理设置，不能直接用于当前 BF16 训练入口。
`model_config/config_8p*.json` 和 `model_config/config_16p_A5.json` 会改变
compressor/indexer source 拓扑，
只用于随机初始化的裁剪模型。

```python
model = FSDPTurbo(config, model)
initialize_deepseek_v41_model(
    model.model,
    device=torch.device("cpu") if config.distributed.fsdp_plan.cpu_offload else device,
    initialize_weights=False,
)
model.model.from_pretrained(
    config.model.model_name_or_path,
    strict=config.model.pretrained_strict,
    engram_rows_per_chunk=config.model.pretrained_engram_rows_per_chunk,
)
```

加载器通过 DCP 直接读取当前 rank 所需的 FSDP/TP/EP shard，并逐层合并 HF 的
`w1/w3/w2` 专家权重到本仓的 `gate_up_proj/down_proj`。Engram 表按 EP 行范围和
固定行块流式读入 Host 权重，不会在单个 rank 上构造完整表。权重目录需包含
`model.safetensors.index.json`（或单个/多个无索引 safetensors 文件）；当前入口
只接受已反量化权重，不在加载阶段处理 FP8 scale。残留的 `.scale` 以及训练模型
明确禁用的 `mtp.*` 权重会被忽略；`strict: true` 要求其余权重结构与当前仓内模型
JSON 完全一致。训练入口仅在 `model.load_pretrained_weights: true` 时加载 HF
初始权重；该开关不影响 DCP 断点恢复。当前 HF 初始加载要求
`distributed.expert_fully_shard_parallel_size: 1`；EP 和普通 FSDP 可正常切分。

训练适配器在 Block 内执行 Engram，确保投影参数已被 FSDP materialize。
图像和 padding 会截断 n-gram，并屏蔽对应位置的 Engram 注入。没有 tokenizer、
压缩词表不匹配或哈希桶超出表大小时构造会失败。
目前验证覆盖 CPU/Gloo 查询、稀疏梯度、优化器、梯度范数及小模型图文反向；
尚未验证 GPU/NPU 多机性能或发布尺寸。

## Engram Host offload

Engram 只暴露存储后端配置。默认使用不依赖额外 CANN 扩展的 PyTorch Host offload：

```yaml
model:
  engram_storage_backend: host_offload
```

使用 CANN `ElasticBuffer` 加速 Host offload 时改为：

```yaml
model:
  engram_storage_backend: elastic_buffer
```

训练、数据生成和 TND 打包应使用同一份模型结构 JSON。训练 YAML 设置 `model.config_path`，
数据生成脚本使用 `--config_path`，打包脚本使用 `--config-path`；未设置时分别从其
`model_name_or_path` / `--model_name_or_path` / `--model-name-or-path` 目录读取 `config.json`。

两个 Host 后端都会根据模型的 batch、序列长度和 N-gram 列数自动计算每 rank 的最大 token
容量，并固定使用 pinned host memory。物理行数向上对齐到 2048，以便沿 EP 等分；补齐行
不参与 hash。表的权威 BF16 分片和两个 FP32 Adam moment 位于 CPU，FSDP 仅管理 gate 参数；
ActiveRowAdam 与普通优化器使用相同的学习率和调度参数，其更新公式与 SparseAdam 一致。
稀疏梯度在归并、累积、裁剪和优化器更新期间保持 FP32。优化器仅通过
`index_select`/`index_copy_` 读写本步活跃行，最后将更新后的权重行转回 BF16，避免原生
SparseAdam 在 BF16 权重与 FP32 moments 组合下触发随整表大小增长的混合精度稀疏加。
两个 moment 仍是与 EP-local 完整表分片同形状的稠密张量；当前单表配置在 8 个
EP rank 同机时，BF16 权重与 FP32 moments 合计约 915.55 GiB。

两个 Host 后端均要求 `EP > 1`。`host_offload` 使用 PyTorch `all_to_all_single` 与显式
CPU/NPU 搬运，不依赖 `cann_ops_transformer`，当前仅面向 eager 正确性路径；
`elastic_buffer` 要求安装提供 `cann_ops_transformer.ElasticBuffer` 训练接口的 CANN 算子包。
算子包不支持直接注册 Host storage 时，eager 会在每次 forward 重新提交；
`torch.compile` 会显式拒绝该路径，避免产生表未更新的静默错误。Host 表不参与 TP，
可以与当前仅切分 shared expert 的 TP plan 共存；当前仍不支持对 Engram 模块本身应用 TP、
PP或跨EP degree checkpoint转换；BSND KV-AllGather CP已支持，其他CP组合仍不支持。

token 压缩、特殊 token 处理和 hash multiplier 已与发布参考实现保持同一 ABI。压缩词表
不是 99,092 时会直接失败，不再通过告警后静默改写配置。

### CP长序列分块

`enable_long_sequence_chunking`默认为`false`。设为`true`后，CP注意力、共享专家和融合MHC按`long_sequence_chunking_plan`的设置分块。BSND融合索引器独立启用；TND融合索引器的query分块见下文。
`long_sequence_chunking_plan`接受以下覆盖值：

| 参数 | 默认值 | 含义 |
| --- | ---: | --- |
| index_query_tile | 256 | 总开关开启且大于0时启用TND融合indexer分块，按压缩比对齐；0或总开关关闭表示整段计算 |
| attention_query_tile | 256 | CP注意力每块的本卡query数，0表示整段计算 |
| shared_expert_chunk_size | 2048 | CP共享专家每块的本卡token数，0关闭 |
| mhc_pre_sequence_tile_size | 2048 | 融合MHC premix每块的序列长度，0关闭 |

TND量化indexer通过顶层`ops.quant_lightning_indexer_v2`及`ops.quant_sparse_lightning_indexer`成对配置，并同时设置`enable_long_sequence_chunking: true`和`long_sequence_chunking_plan.index_query_tile > 0`才启用query分块。TND非量化原生indexer使用整段调用。ChunkMoE、Block重计算和分块loss使用各自的配置。

## 上下文并行布局说明

DeepSeek-V4.1支持两种上下文并行，二者互斥，由输入布局决定：

| 布局 | 激活方式 | 切分方式 | 适用场景 |
|---|---|---|---|
| `BSND` | `kv_allgather_parallel_size > 1` 且模型支持`set_context_parallel_group` | 补齐到`cp_size × 压缩比LCM`后按序列等分 | 定长/右填充批次、图文批次 |
| `TND` | `data.sfa_layout: "TND"`（`kv_allgather_parallel_size >= 1`，=1即零切分参照臂） | 逐文档按压缩比LCM对齐后切分，不为等长shard额外补齐，允许一个文档跨rank | 变长打包文本、打包图文批次 |

两种布局的训练配置分别见[TND长序列CP配置](#tnd长序列cp配置)与[BSND长序列CP配置](#bsnd长序列cp配置)；TND的packed（打包）训练配置见[packed-TND CP配置](#packed-tnd-cp配置)。

## TND长序列CP配置

1M模型结构可参考`model_config/config_16P_A5_1mseq.json`。在选用的模型JSON中设置`enable_long_sequence_chunking: true`和`long_sequence_chunking_plan`，在本地训练YAML中设置`data.sfa_layout: TND`、`data.batch_size: 1`，并按实际卡数配置KV-AllGather CP、EP及专家FSDP。数据可使用含`documents`数组的packed JSONL，或通过`data.pack_online: true`从未打包记录生成，详见[在线打包](../../docs/zh/features/online_packing.md)。输出头chunk loss、融合indexer query分块、attention分块及整层recompute可以同时开启；recompute需要`flatten_inputs: true`、`early_stop: false`。fused compressor已支持多文档TND，可按设备和算子环境启用。

未配置indexer算子组时使用非量化FP32参考实现，按整段计算，不受`index_query_tile`控制。attention分块、chunk loss和整层recompute仍可独立使用。

## packed-TND CP配置

packed-TND的关键约束与行为：

1. 每个rank只持有打包流的一段，但会按文档组装它读到的KV前缀（`full_prefix`整段，或`halo_prefix`只取窗口仍可达的尾部行）。
2. `actual_seq_len`为逐文档累计结束位置，须严格递增且末值等于打包长度；每篇文档长度和CP切点均须按生效压缩比LCM对齐。
3. `data.batch_size`必须为1，`ulysses_parallel_size`与`kcp_parallel_size`必须为1。
4. 输入为`[1, total_tokens]`，每篇文档仅支持右侧padding。上游须将padding等无效标签设为`-100`；各rank保留完整、未移位的labels，loss移位后屏蔽文档边界，再按全局有效目标数归一化。
5. 图文（image批次）在packed-TND下由`TNDVisionTransformer`按本rank的切点取图像的本地交集写入，图像跨度可以跨rank；`images`与`token_types`必须成对出现。
6. 支持按Block开启`memory.recompute`：设置`flatten_inputs: true`、`early_stop: false`，并匹配`model.layers.{*}`或具体层。跨层KV与索引状态作为显式输入输出传递，每层复制文档状态容器并保留张量的梯度连接，避免重放读到后续源层覆盖的状态；反向默认重新计算indexer，可通过模型开关复用索引结果。
7. 支持`memory.chunk_loss`：先对完整labels移位并屏蔽文档边界，按runtime切点取本地目标，通过`local_shift_labels`传给`cp_chunk_lm_loss`，并通过`num_items_in_batch`传入全局有效目标数；与BSND共用输出头分块计算、CP归约和梯度补偿。支持不等长shard及全忽略标签。上游数据处理须将padding标签设为`-100`，runtime保留完整labels。
8. TND量化indexer分块要求在顶层`ops`中成对配置`quant_lightning_indexer_v2`与`quant_sparse_lightning_indexer`，同时设置`enable_long_sequence_chunking: true`且`index_query_tile > 0`，query块按压缩比对齐。`index_query_tile`默认256，设为0或关闭总开关时整段调用；TND非量化原生indexer和非量化eager均使用整段调用，不受`index_query_tile`控制。
9. `attention_query_tile`按文档段分块重算Q投影、稀疏注意力和输出投影，query块按压缩比对齐。`halo_prefix`仅保留本地raw KV及滑窗所需halo，压缩KV保留所需文档前缀；`full_prefix`保留完整流交换。
10. 融合压缩算子（`ops.compressor: ascendc`）可在多文档packed-TND下开启：`Compressor`逐文档调用算子，压缩分组与池化不跨文档边界。

```yaml
data:
  sfa_layout: "TND"
  batch_size: 1
distributed:
  kv_allgather_parallel_size: 8
  ulysses_parallel_size: 1
  cp_plan:
    tnd_exchange_style: "full_prefix"
memory:
  recompute: true
  recompute_plan:
    apply_modules:
      - model.layers.{*}
    flatten_inputs: true
    early_stop: false
```

packed-TND的runtime由 `tnd.py` 统一装配：CP阶段调用 `install_tnd_context_parallel(model, group, cp_plan)`，把runtime挂到模型后返回同一个模型；trainer只需调用 `split_tnd_batch(model, batch)` 取本rank的切分，非packed-TND批次返回`None`。runtime的查找、布局判断和分段逻辑都留在`tnd.py`，trainer不感知模型包装层级。

## BSND长序列CP配置

训练时，非packing的`BSND`批次通过`distributed.kv_allgather_parallel_size > 1`启用KV AllGather。Ulysses、KCP和TP均设为1，关闭`memory.chunk_batch`。外部训练框架可在FSDP分片前调用`model.configure_context_parallel(cp_group=..., ulysses_group=None)`。

纯文本按序列连续等分，图文批次在图文融合后切分。支持右侧padding，全局长度须能被`CP大小 × 各生效压缩比的最小公倍数`整除，且不超过`max_seq_len`。计算loss时，各rank传入完整、未移位的`labels`。打包输入见上文[packed-TND CP配置](#packed-tnd-cp配置)一节。

| 配置 | 作用 |
|---|---|
| `enable_long_sequence_chunking`、`long_sequence_chunking_plan` | `enable_long_sequence_chunking`默认为`false`，控制attention、共享专家和mHC分块。`attention_query_tile`控制本卡Q投影、注意力和输出投影的分块重算，`shared_expert_chunk_size`控制共享专家，`mhc_pre_sequence_tile_size`控制融合mHC premix。三项均可设为`0`单独关闭。索引器分块仅支持TND融合路径，需同时设置`enable_long_sequence_chunking: true`和`long_sequence_chunking_plan.index_query_tile > 0`才启用；BSND融合路径由算子内部处理，非融合索引器保留整段计算。 |
| `memory.chunk_loss`、`memory.chunk_loss_size` | 按本卡token分块计算词表投影和交叉熵。先在完整序列上移位标签，再切给各rank，保留跨卡的下一个token目标，按全局有效目标数归一化。 |

本示例从`model.config_path`指向的模型JSON读取长序列分块参数，FSDPTraining则可在YAML的`model`段配置。做整层重计算时，在`recompute_plan`中指定`model.layers.{*}`或具体层，设置`flatten_inputs: true`、`early_stop: false`，以便重放跨层KV和CP/EP通信。[分块参数定义](../../fsdp_turbo/models/deepseek/deepseek_v41/model_args.py)

<term>Ascend 950PR&950DT系列产品</term>的BSND CP还可开启`ops.compressor: ascendc`、`model.use_fused_clipped_swiglu: true`和`ops.vision_flash_attention: ascendc`。mHC通过顶层`ops.mhc_pre_sinkhorn_premix: ascendc`和`ops.mhc_post: ascendc`选择Ascend C实现。
