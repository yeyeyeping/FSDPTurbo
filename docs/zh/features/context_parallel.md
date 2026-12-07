# 上下文并行

FSDPTurbo支持Ulysses、KV AllGather等上下文并行（Context Parallelism，CP），将序列维切分到多个设备，支持超长序列训练。Kimi K3还支持KCP与Hybrid P2P；对带有线性注意力（KDA）层的混合模型（如GLM-5.3-Flash），KDA层可走KCP，两类注意力共用同一个CP域。

## 配置方法

在`distributed`段配置上下文并行度与函数替换：

```yaml
distributed:
  ulysses_parallel_size: 2
  cp_plan:
    ulysses_function_patches:
      - target_functions:
          - transformers.models.qwen3_5.modeling_qwen3_5.eager_attention_forward
        type: full_attention
      - target_functions:
          - transformers.models.qwen3_5.modeling_qwen3_5.Qwen3_5GatedDeltaNet.forward
        type: gated_delta_net
    loss_function_patches:
      - target_functions:
          - transformers.loss.loss_utils.ForCausalLMLoss
        type: causal_lm_loss
    qsa_cp_query_chunk_size: null
    qsa_sparse_gather: false
```

## 参数说明

### `distributed`一级参数

| 参数 | 类型 | 默认值 | 说明 |
|---|---|---|---|
| `ulysses_parallel_size` | `int` | `1` | Ulysses上下文并行度 |
| `kcp_parallel_size` | `int` | `1` | KCP状态并行度；大于1时KDA层走KCP，MLA/DSA层在支持矩阵吸收的模型上走KV-AllGather与矩阵吸收，否则回退Ulysses。与`ulysses_parallel_size`描述同一个CP域，但二者互斥，不能同时大于1 |
| `kv_allgather_parallel_size` | `int` | `1` | KV AllGather上下文并行度 |
| `kda_p2p_parallel_size` | `int` | `1` | Hybrid P2P的KDA P2P并行度（K） |

### `distributed.cp_plan`参数

| 参数 | 类型 | 默认值 | 说明 |
|---|---|---|---|
| `kda_backend` | `str` | `"kcp"` | Kimi K3的KDA后端，取值`kcp`或`hybrid_p2p` |
| `mla_backend` | `str`或`None` | `None`（校验后归一化为`"ulysses"`） | Hybrid P2P的MLA后端，取值`ulysses`或`kv_allgather`；`kv_allgather`仅Hybrid P2P可用 |
| `ulysses_function_patches` | `list[mapping]`或`None` | `None` | 注意力函数替换列表：`target_functions`指定被替换函数（全限定名），`type`指定替换类型（`full_attention`、`gated_delta_net`等，也支持Callable自定义注意力）。显式设为`[]`表示模型自管理Ulysses forward（如GLM-5.3-Flash，无需替换）；模型已内置Ulysses forward时同样显式设为`[]`，其他模型在`ulysses_parallel_size > 1`时须配置对应替换，未设置该键时配置校验报错 |
| `kcp_function_patches` | `list[mapping]`或`None` | `None` | KCP场景的替换列表，`type`额外支持`kda`（状态并行KDA forward）。显式设为`[]`表示模型自管理KCP forward；未设置该键且`kcp_parallel_size > 1`时配置校验报错 |
| `kv_allgather_function_patches` | `list[mapping]` | `[]` | KV AllGather场景的函数替换 |
| `kv_allgather_native` | `bool` | `false` | 声明模型原生实现KV-AllGather（如GLM-5.2），无需配置`kv_allgather_function_patches` |
| `loss_function_patches` | `list[mapping]` | `[]` | 损失函数替换（如`causal_lm_loss`），保证CP切分后loss正确同步 |
| `qsa_cp_query_chunk_size` | `int`或`None` | `None` | Qwen3.8 QSA在CP下的query分块大小；`None`使用模型默认值128 |
| `qsa_sparse_gather` | `bool`或`None` | `None` | Qwen3.8是否只收集QSA选中的KV；长序列建议设为`true` |
| `tnd_exchange_style` | `str` | `"full_prefix"` | 仅packed-TND生效，取值`full_prefix`或`halo_prefix`：`full_prefix`交换每个文档的完整KV前缀，`halo_prefix`只交换本地窗口仍能读到的尾部行，通信量更小 |

## 配合module_patches

Ulysses CP通常需要替换模型主干的forward（以改变注意力调用与序列切分方式）：

```yaml
module_patches:
  - target: transformers.models.qwen3_5.modeling_qwen3_5.Qwen3_5Model.forward
    replacement: fsdp_turbo.models.qwen.qwen3_5_moe.qwen3_5.qwen3_5_model_forward
```

FSDPTurbo已为部分主流模型提供替换实现（见`fsdp_turbo/models/`）。

## KCP与Ulysses的关系

二者描述同一个CP域，序列仍沿一条轴切分，由不同类型的层各自选择分解方式；互斥，同时大于1时配置校验报错。

- **MLA/DSA走KCP**：KV-AllGather + 矩阵吸收。序列保持连续分片，每层只all-gather压缩KV latent（`kv_lora_rank`），把`W_UK`/`W_UV`折进query后只对本rank的因果前缀做一次稀疏注意力，query与输出不通信；要求`dsa_implementation: "sfa"`，dense路径无法吸收，回退Ulysses。
- **KDA走KCP**：每rank保留全部head与本地分片，短卷积halo与delta-rule递推状态由kernel跨rank传递，不做head/sequence交换。
- **仅Ulysses**：两类层都走head/sequence all-to-all，KDA每rank持有完整序列；AscendC融合反向上限为1024个64-token chunk（约64k token），超出回退Triton反向。

混合模型（如GLM-5.3-Flash）只需设置`kcp_parallel_size`，MLA与KDA在同一CP组上各走各的分解，无需额外patch；forward已内置于模型类时，把`ulysses_function_patches`与`kcp_function_patches`显式设为`[]`。

KV-AllGather路径的额外约束：每个rank的本地序列长度须为`index_kpool`（默认16）的整数倍，切分前把融合序列pad到`cp_size * index_kpool`，标签由`cp_compute_lm_loss`对齐；`data.batch_size`必须为1，不支持cache、左侧padding与`chunk_batch`；连续分片下rank越大因果前缀越长，indexer评分量最坏约为平均值的2倍。

## KDA配置

KDA的Ulysses、KCP和Hybrid P2P三种模式通过`kda_backend`与并行度组合选择：

| 模式 | `kda_backend` | `ulysses_parallel_size`（U） | `kcp_parallel_size` | `kda_p2p_parallel_size`（K） |
|---|---|---|---|---|
| Ulysses | `kcp` | >1 | 1 | 1 |
| KCP | `kcp` | 1 | >1 | 1 |
| Hybrid P2P | `hybrid_p2p` | ≥1 | 1 | ≥1 |

KCP下序列按顺序切分。KDA层先在本地归并状态摘要，再经AllGather与前缀计算得到各分片初始状态，无需收集完整Q/K/V；MLA层复用Ulysses all-to-all，仅通信组换成KCP组。对支持矩阵吸收的MLA/DSA模型（如GLM-5.3-Flash），MLA/DSA改为KV-AllGather加矩阵吸收，见[KCP与Ulysses的关系](#kcp与ulysses的关系)一节。

Hybrid P2P在U组切分head，在K组通过P2P归并状态，完整CP大小为`P=U*K`，K=`kda_p2p_parallel_size`。
U=1退化为P2P，K=1退化为Ulysses，U=K=1无跨进程CP通信。

Hybrid P2P配置示例（完整设置`cp_plan`，其余配置按需保留）：

```yaml
model:
  attn_implementation: eager
distributed:
  ulysses_parallel_size: 2
  kcp_parallel_size: 1
  kda_p2p_parallel_size: 4
  cp_plan:
    kda_backend: hybrid_p2p
    mla_backend: ulysses
    ulysses_function_patches: []
    kcp_function_patches: []
    kv_allgather_function_patches: []
    loss_function_patches: []
module_patches: []
```

KDA专用P2P状态通信位于`distributed/context_parallel/kda_hybrid/p2p.py`；顶层`hybrid_cp.py`提供公共运行时与绑定，`kcp/`保留一维KCP实现。

Hybrid P2P无需函数替换，patch列表设为`[]`。`mla_backend: ulysses`使用顺序切分，
`kv_allgather`使用首尾切分；MLA均在完整P域通信，后者无需开启独立KV-AllGather并行轴。Ring暂不支持。

Hybrid P2P使用限制：

- Hybrid P2P的`kcp_parallel_size`保持1；Ulysses/KCP的`kda_p2p_parallel_size`保持1。
- U、K须为2的幂（含1），进程数须能被P整除，并满足其余FSDP/EP并行度约束。
- KDA head数须能被U整除；MLA使用Ulysses时，其query head数须能被P整除。
- `data.batch_size=1`、`tensor_parallel_size=1`、`kv_allgather_parallel_size=1`；不支持chunk batch、chunk loss、packed输入和cache；仅支持一个连续有效token区间的padding。
- NPU需匹配的`fla_npu`分阶段接口，Q/K/V为BF16、head_dim=128、chunk_size=64；模型的`gate_lower_bound`须在`[-5,0)`，不得修改已训练模型门控来绕过限制。

## CP Loss同步机制

CP将序列切分到多个rank，每个rank只持有部分序列片段。为保证loss计算正确：

1. **全局标签移位**：loss计算前需在完整序列上执行标签移位`shifted_labels[..., :-1] = labels[..., 1:]`，再将移位后的标签切分到各CP rank，以保留跨rank边界的训练样本。
2. **Loss函数替换**：通过`loss_function_patches`将原生损失函数（如`ForCausalLMLoss`）替换为CP感知版本，避免重复进行序列内移位。模型已内置CP loss时无需配置替换。
3. **跨rank同步**：CP组内的loss已在forward中完成同步，无需额外的all-reduce。

CP loss兼容不传递额外参数的旧版模型，以及Transformers 5.17起Qwen3.5向loss传递`**kwargs`的调用方式。模块加载时读取`torch.nn.functional.cross_entropy`的函数签名，仅转发其明确支持关键字传参的参数，并排除CP已传入的`input`、`target`、`ignore_index`、`reduction`。`use_cache`等模型前向参数不会传入交叉熵；保留`weight`、`label_smoothing`及旧式`size_average`、`reduce`参数的原有行为，`reduction`参数仍由CP指定。

若提供`shift_labels`，它必须是完整序列上已移位的标签，loss直接pad并切分，不再移位；未提供时沿用完整`labels`的全局移位流程。`num_items_in_batch`支持Tensor或整数，表示全局归一化计数；未提供时沿用CP组内有效token计数。

## KV AllGather下的Engram边界token

DeepSeek-V4.1的KV AllGather CP将序列切成连续等长分片，Q保持本地、KV全局可见。开启Engram时，n-gram哈希需要回看当前位置左侧最多`max_ngram_size - 1`个token。为避免分片边界处的n-gram被截断，每个CP rank不再all-gather完整序列，而是通过一次变长all-to-all：

1. rank r把本分片尾部`max_ngram_size - 1`个token发给rank r+1。
2. rank 0没有左邻居，其halo用Engram pad token填充——与`NgramHashState`在n-gram回看越过序列起点时的替换值完全一致。
3. 各rank在`[halo | 本地分片]`上计算哈希，再切回本地行。

## Ulysses × KV-AllGather组合

原生实现KV-AllGather的模型可与Ulysses组合。三种模式共用一套配置：

| 模式 | 配置 | 说明 |
|---|---|---|
| 仅Ulysses | `kv_allgather_parallel_size: 1`，`ulysses_parallel_size: U` | 现有路径；每rank持有连续序列分片，Q做head/seq all-to-all |
| 仅KV-AllGather | `kv_allgather_parallel_size: K`，`ulysses_parallel_size: 1` | 扁平kvallgather；每rank持有两段macro chunk，只gather KV |
| 组合 | `kv_allgather_parallel_size: K`，`ulysses_parallel_size: U` | 先Ulysses all-to-all，再跨K轴gather KV |

组合模式示例（8机64卡、512k、CP=32）：

```yaml
distributed:
  fully_shard_parallel_size: 64
  kv_allgather_parallel_size: 16
  ulysses_parallel_size: 2
  expert_parallel_size: 32
  cp_plan:
    kv_allgather_native: true
    ulysses_function_patches: []
    kv_allgather_function_patches: []
```

### 平衡嵌套切分

记`S`为全局序列长度，`K=kv_allgather_parallel_size`，`U=ulysses_parallel_size`：

```text
s = S / (2K)      # macro chunk长度
m = s / U         # micro chunk长度（每rank两段）
约束：S % (2*K*U) == 0
```

rank`(k,u)`本地持有macro`k`和`2K-1-k`的第`u`个micro chunk：

```text
[ k*s + u*m : k*s + (u+1)*m ]
[ (2K-1-k)*s + u*m : (2K-1-k)*s + (u+1)*m ]
```

Ulysses阶段：Q在U组内做head/seq all-to-all；KV沿U组all-gather，得到两个连续macro块。KV-AllGather阶段：每个Ulysses组沿K轴all-gather，按`[0,2,...,2K-2,2K-1,...,1]`重排回全局顺序。随后每个macro块用自己的因果前缀做稀疏注意力和DSA top-k：

```text
macro c的查询范围: [c*s, (c+1)*s)
KV前缀:            [0, (c+1)*s)
query_offset = c*s
```

这样每个rank的注意力工作量与`k`无关（各rank相等），避免连续切分下最坏`2K-1`倍的负载不均。

### 约束与注意事项

- 仅支持causal、定长、无padding；`S % (2*K*U) == 0`。
- `data.batch_size`必须为1；`tensor_parallel_size`必须为1。
- 不能与KCP同时开启。
- `num_attention_heads % U == 0`。
- 需要`use_sparse_flash_attn: true`；KV-AllGather路径走MLA-absorbed的prefix-KV稀疏注意力。
- 原生实现无需`kv_allgather_function_patches`：GLM-5.2模型通过`cp_plan.kv_allgather_native: true`声明；其他模型实现`set_context_parallel_group(group)`即可（实现该方法时会注入CP group）。

GLM-5.2的组合模式示例与参考配置见[GLM-5.2示例](../../../examples/glm5_2/README.md)。

## 注意事项

- **序列长度对齐**：`max_seq_length`应能被CP度整除（`ulysses_parallel_size`与`kcp_parallel_size`中大于1的那个），避免序列切分时出现不等长片段。
- **DeepSeek-V4 compressor CP单轴限制**：使用`compressor_full_attention`或`compressor_full_attention_transposed`时，`kv_allgather_parallel_size`和`ulysses_parallel_size`仅允许一个大于1，另一个必须为1；双轴同时启用会在配置阶段报错。DeepSeek-V4 attention的mask/compressor/attention语义位于 `fsdp_turbo/models/deepseek/deepseek_v4/context_parallel.py`；CP通信侧通过 `fsdp_turbo/distributed/context_parallel/patch.py` 中的通用capability installer接入，通用CP attention wrapper不直接承载模型实现。若启用了该计划但模型中没有Transformers `DeepseekV4Attention`，初始化会显式报错。KCP暂不支持该DeepSeek-V4 compressor attention适配，配置阶段会拒绝该组合。
- **数据加载**：CP不改变数据加载方式，仍由各DP rank加载完整样本，序列切分在模型forward内完成。
- **Qwen3.8和Kimi K3的Chunk Loss均支持CP**：CP下可同时设置`memory.chunk_loss: true`，Kimi K3此时损失走`cp_chunk_lm_loss`分块路径，不物化`[local_seq, vocab]`全量logits（1M序列、CP=8、vocab≈160k时约200 GB/rank，分块后降至~2 GB）。模型forward自带CP chunk loss路径的模型（如GLM-5.3-Flash）无需额外开关，该能力由模型代码决定，详见[分块损失计算](./chunk_loss.md)。
- **与微批次切分互斥**：开启CP后不能同时配置`memory.chunk_batch`，启动时会显式报错拒绝该组合，详见[微批次切分](./chunk_batch.md)。
- **典型长序列配置**：对于32k+长序列训练，建议`ulysses_parallel_size=2~4`，配合重计算与FSDP2使用。
- **KCP**：`kcp_parallel_size>1`启用（与Ulysses互斥）；KDA跨rank传递递推状态，MLA/DSA在支持吸收的模型上走KV-AllGather（需`dsa_implementation: "sfa"`），dense等无法吸收时回退Ulysses，详见Kimi K3配置参考。

## 模型配置参考

- Kimi K3的KDA三种模式（Ulysses/KCP/Hybrid P2P）配置与训练示例：[Kimi K3示例](../../../examples/kimi_k3/README.md)
- Qwen3.8的CP配置说明：[Qwen3.8示例](../../../examples/qwen3_8/README.md)
- DeepSeek-V4.1的BSND长序列训练与packed-TND上下文并行配置：[DeepSeek-V4.1示例](../../../examples/deepseek_v41/README.md)
