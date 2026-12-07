# Qwen3.8-Flash-Next 训练示例

## 上下文并行（CP）

运行本示例前必须安装线性注意力依赖：

```bash
pip install fla-core==0.5.2 flash-linear-attention==0.5.2
```

Qwen3.8的CP实现在`fsdp_turbo/models/qwen/modeling_qwen4_exp.py`中，
在多模态融合后切分序列，并覆盖QSA全注意力与GatedDeltaNet线性注意力。
`train.py`会将`cp_plan`中的QSA参数传入模型文本配置。

当`kv_allgather_parallel_size > 1`时，Qwen专用的
`qsa`与`gated_delta_net` forward已内置KV-AllGather，
无需配置通用`kv_allgather_function_patches`。`ulysses_parallel_size`可以设为
`1`，此时仍可单独使用KV-AllGather。
