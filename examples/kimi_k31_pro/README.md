<!--
Copyright 2026 Huawei Technologies Co., Ltd.

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

    http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
-->

# Kimi K3.1 Pro训练示例

本目录提供Kimi K3.1 Pro多模态MoE模型的训练示例。

## 结构适配

Kimi K3.1 Pro的DSA结构位于`fsdp_turbo/models/kimi/kimi_k31_pro/dsa.py`，训练入口与配置分别见[train.py](train.py)和[config.yaml](config.yaml)。实现后端、辅助损失聚合方式与验证边界见[设备适配](#设备适配)。

## 准备模型与数据

按[安装指南](../../docs/zh/training/install_guide.md)安装FSDPTurbo及设备依赖，并安装与当前KDA接口匹配的`fla_npu`及相关加速算子依赖。融合KDA接口的版本与限制见[设备适配](#设备适配)。

在`config.yaml`中修改`model.model_name_or_path`、`model.tokenizer_name_or_path`和`data.dataset_path`。模型目录需要完整的Kimi K3.1 Pro结构配置、已转换的BF16 safetensors权重、tokenizer及图像处理器文件。入口不负责将MXFP4权重转换为BF16；会移除源配置残留的`quantization_config`，因此只能使用已转换的权重。Tokenizer启用了`trust_remote_code=True`，模型文件应来自可信来源。

数据沿用Kimi-K3示例的图文会话格式：JSON/JSONL中的`messages`保存对话，`images`保存图片路径列表。当前入口用于含图片的图文样本，不包含参考配置的视频处理流水线；请预先筛选图像占位符完整、编码后不超过8192 token的样本，避免普通token截断破坏图文对应关系。

## 启动训练

建议使用[FSDPTraining](https://gitcode.com/Ascend/FSDPTraining)拉起训练，以接入混合精度等更多训练特性。相关适配见[PR](https://gitcode.com/Ascend/FSDPTraining/pull/62)；启动方式与配置请参考该PR。

本示例也提供独立启动脚本，从仓库根目录执行：

```bash
bash examples/kimi_k31_pro/run.sh
```

脚本默认加载`/usr/local/Ascend`下的CANN与ATB环境，通过`torchrun`启动16个进程，并将日志写入本示例的`logs/`目录。可按Kimi-K3的启动方式覆盖配置或裁剪语言模型层数：

```bash
CONFIG_FILE=/path/to/config.yaml NUM_HIDDEN_LAYERS=4 bash examples/kimi_k31_pro/run.sh
```

改变卡数时，需要同步调整YAML中的FSDP、EP及专家数据并行度；本示例要求所有CP维度为1。`model.skip_weight_load=true`仅用于性能调试，会在分片后将参数置零，loss无训练精度意义；该模式建议同时设置`distributed.ep_plan.fixed_router=true`。

## 配置映射

| 配置项 | 本示例设置 |
| --- | --- |
| 并行策略 | FSDP=16、EP=8、专家数据并行=2、CP=1 |
| 数据规模 | 单卡batch=1、梯度累积=1、序列长度8192、加载进程8 |
| 精度 | 参数BF16、FSDP梯度归约FP32 |
| 优化器 | AdamW，学习率`1e-5`，weight decay=0，不裁剪梯度 |
| 学习率计划 | 10000步，前10%线性预热，随后余弦衰减至0 |
| 保存间隔 | 10000步 |
| KDA与DSA | `ops.chunk_kda=ascendc`；将`model.dsa_implementation`传入模型的`dsa_config` |
| MoE | 分组专家矩阵乘法与`custom_ep_forward_fused`分发 |
| 显存优化 | 非重入整层重计算、MoE路由算子回放、本地激活交换 |

模型专属选项保留在YAML的`model`段，由入口传给结构配置；不新增框架字段。入口注册DSA辅助损失的重计算上下文，并由训练adapter聚合非空KL。在<term>Atlas A3训练系列产品</term>上不计算Indexer KL，训练使用主任务CE。

## 设备适配

示例目录为`examples/kimi_k31_pro`，模型结构目录为`fsdp_turbo/models/kimi/kimi_k31_pro/`，训练接口为`KimiK31ProTrainingModel`。模型注册入口为`register_kimi_k31_pro`，注册类型为`kimi_k31_pro`；使用旧模块路径、类名或注册类型的调用方需要同步更新。视觉注意力通过`flash_attention_forward`根据query张量的设备分发，模型侧不重复传入`device_type`。

DSA通过`ops/`语义接口调用稀疏注意力。SFA的`ascendc`实现统一通过TorchNPU的`npu_sparse_flash_attention`和`npu_sparse_flash_attention_grad`执行前向与反向，BSND、TND及softmax统计量路径均不再调用`cann_ops_transformer`的SFA/SFAG接口。缺少任一TorchNPU接口时明确报错；需要通用参考实现时配置`ops.sparse_flash_attention=eager`。BSND统计量归一化为`[B,S,H]`，TND统计量为`[T,H]`，TND索引为文档内局部下标。`npu_sparse_flash_attention_grad`要求候选槽位数为1024至8192之间的1024的整数倍，本例的`index_topk=2048`满足该约束。

Indexer KL仍仅在<term>Ascend 950PR&950DT系列产品</term>训练且梯度开启时计算；其他情况下`indexer_loss`为`None`。训练adapter只聚合有效KL，无KL时仅返回主任务损失，并在每次前向结束时清空辅助损失引用。

KDA通过`ops.chunk_kda`选择实现后端。`ascendc`后端按机型选择路径：<term>Ascend 950PR&950DT系列产品</term>使用优化反向接口，beta sigmoid及其梯度在外部处理；<term>Atlas A2训练系列产品</term>和<term>Atlas A3训练系列产品</term>根据`fla_npu`接口能力选择新版融合路径或旧版兼容路径。`skip_kda_recompute=true`保留中间结果，设为`false`时在反向重建，以计算换取显存。
