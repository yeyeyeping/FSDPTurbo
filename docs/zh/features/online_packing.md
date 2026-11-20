# 在线打包

在线打包（online packing）在训练启动时把多条多模态样本合并成一个packed记录，供packed-TND
上下文并行直接消费。plan只在内存中构建，不写盘，进程重启后重新计算。

相关代码：

- `fsdp_turbo/training/dataset/packing.py`：`PackConfig`、`PackingError`、`build_pack_plan`；
- `fsdp_turbo/training/dataset/online_pack.py`：`OnlinePackDataset`；
- `fsdp_turbo/training/dataloader.py`：`build_dataloader`与
  `_pack_fingerprint_context`；
- `fsdp_turbo/models/deepseek/deepseek_v41/processor.py`：`measure_document`。

## 与Megatron / MindSpeed的对应

| Megatron / MindSpeed | FSDPTurbo | 含义 |
|---|---|---|
| `--pack` | `data.pack_online: true` | 把多条样本拼成一条，库级实现开关 |
| `--neat-pack` | `data.sfa_layout: "TND"` | 文档间不互相注意，由TND collate从`documents`计算`actual_seq_len` |

Turbo不新增`neat_packing` / `reset_attention_mask`：文档边界已经由
`data.sfa_layout`表达，packed-TND路径直接读取每个文档的长度。

## 配置项

| 配置项 | 默认值 | 说明 |
|---|---|---|
| `data.pack_online` | `false` | 启动期构建pack plan，不落盘；对应Megatron `--pack` |
| `data.max_documents_per_pack` | `0` | 单个pack最多包含的文档数；`0`表示不限 |
| `data.pack_oversized_policy` | `"error"` | 单文档超过`data.max_seq_length`时的策略：`error`报错，`skip`跳过该文档，`truncate`截断到`max_seq_length`（按`lcm`向下取整） |

约束（`FSDPTurboConfig.__post_init__`的`validate_data_config`中校验）：

- `data.pack_online: true`要求`data.is_multimodal: true`且
  `data.sfa_layout: "TND"`；
- `data.max_documents_per_pack`必须是非负整数；
- `data.pack_oversized_policy`只能是`error`、`skip`或`truncate`。

## 启动期行为

`build_dataloader`在构建完数据集与collate之后、创建sampler之前，用
`OnlinePackDataset`包装数据集：

1. 对每条渲染后的记录调用一次 `processor.measure_document(text, images)`，
   得到未对齐的token数；
2. 长度按 `processor.model_args.compress_ratios` 的正数最小公倍数 `lcm`
   向上对齐，并按`data.max_seq_length`贪心分pack（不排序、不重排、不丢弃、
   不padding）；
3. 任一 pack 满足 `tokens // lcm < cp_size` 时直接抛出 `PackingError`，
   错误信息包含包序号、units、`min_units`、文档范围与token数；
4. `budget // lcm < cp_size` 同样在构造期报错；
5. 单文档超过 `data.max_seq_length` 时按 `data.pack_oversized_policy` 报错、
   跳过或截断；`truncate`下plan把该文档的长度夹到`max_seq_length`（按
   `lcm`向下取整），collate用同一个上限调`processor`的SFT预算
   （`infer_seqlen`，优先保留回答开头）切token，图片span不会被切开。

每个pack以`{"documents": [...], "sfa_layout": "TND"}`交给现有的TND
collator；单条记录在`data.pack_online: true`时照常渲染，不再要求输入本身
已经packed。

`OnlinePackDataset`还接受可选的`transform`：上层训练框架（如FSDPTraining）
的数据集仍是原始`messages`记录时，用它把每条记录渲染成collator期望的
`{"text", "images"}`。`transform`只在出包时逐条执行，不参与plan与指纹，
因此必须保持确定性；`fsdp_turbo`自身的`build_dataloader`喂的是已渲染行，
不传该参数。

### 指纹

`OnlinePackDataset`构造期把以下五个字段哈希进plan指纹：

| 字段 | 取值 |
|---|---|
| `data_hash` | 本地文件：`sha256("{path}\|{st_size}\|{st_mtime_ns}\|{len(dataset)}")`；远端数据集：`sha256("{path}\|{config}\|{split}\|{len(dataset)}")`。能检测文件替换与截断，不检测同size同mtime的内容改写 |
| `tokenizer_id` | `"{tokenizer类名}:{tokenizer.name_or_path}"` |
| `transformers_version` | `transformers.__version__` |
| `model_fields` | `processor.model_args`中影响长度的字段：`image_token_id`、`vision_n_layers`、`vision_patch_size`、`vision_downsample_ratio`、`vision_min_pixels`、`vision_max_wh_ratio`、`vision_max_n_token`、`compress_ratios`、`max_seq_len`；缺失字段跳过 |
| `cp_size` | 构建plan时的上下文并行度（`distributed.kv_allgather_parallel_size`） |

## 限制

- 启动时全量扫描数据集并逐条测长，数据量大时启动耗时随记录数线性增长；
  重启后重新计算，没有sidecar缓存。
- `data.pack_online`只支持多模态数据（`data.is_multimodal: true`）与
  `data.sfa_layout: "TND"`；packed-TND本身还要求`data.batch_size: 1`。
- `truncate`只保证长度一致：截断后的文本会改变训练分布，是否保留回答尾部
  由`processor`的SFT预算决定；图片span本身超过预算时仍会报错。
- 输入必须是逐条记录：开启`data.pack_online`时，已含`documents`列的
  packed记录会被拒绝。
- plan之后不得再对数据集做filter/select，否则构造期会因源长度变化报错。
- `DistributedSampler`默认`drop_last=False`，pack数不能被数据并行度整除时会重复尾部pack。
- `BaseTrainer`恢复时比对plan指纹：checkpoint保存构建时的`OnlinePackDataset.fingerprint`，
  恢复时与当前plan不符（数据、tokenizer、模型长度字段或CP度数变化）会直接报错拒绝恢复；
  自建训练循环的调用方必须自行保存并校验该指纹。
- `build_dataloader`的`cp_size`默认为1：绕过`BaseTrainer`直接调用时（CP度数>1）会按1建plan，
  短包检查失效；须经`BaseTrainer`（自动传`distributed.kv_allgather_parallel_size`）或显式传参。
- hub数据集的`data_hash`只含path/config/split/记录数，不含revision：远端仓库强推（revision前移）
  不会被指纹检测到；本地文件则不含内容哈希，同size同mtime的内容改写同样不检测。
- URL图片（http/https）在测长阶段会被完整下载一次（不解码像素），collate再读一次：
  数据集用URL图片时启动耗时与带宽按图片数量线性叠加。

## 使用示例

使用示例如下：

```yaml
data:
  dataset_path: /path/to/train.jsonl
  is_multimodal: true
  sfa_layout: "TND"
  batch_size: 1
  max_seq_length: 4096
  pack_online: true
  max_documents_per_pack: 0
  pack_oversized_policy: "error"

distributed:
  kv_allgather_parallel_size: 4
```
