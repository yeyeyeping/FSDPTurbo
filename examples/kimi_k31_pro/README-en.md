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

# Kimi K3.1 Pro Training Example

This directory provides a training example for the Kimi K3.1 Pro multimodal MoE model.

## Structure Adaptation

The DSA structure of Kimi K3.1 Pro is located at `fsdp_turbo/models/kimi/kimi_k31_pro/dsa.py`. The training entry and configuration are provided in [train.py](train.py) and [config.yaml](config.yaml), respectively. The implementation backend, auxiliary loss aggregation method, and validation boundary are described in [Device Adaptation](#device-adaptation).

## Preparing the Model and Data

Install FSDPTurbo and device dependencies according to the [Installation Guide](../../docs/en/training/install_guide.md), and install `fla_npu` and related acceleration operator dependencies that match the current KDA interface. The version and limitations of the fused KDA interface are described in [Device Adaptation](#device-adaptation).

Modify `model.model_name_or_path`, `model.tokenizer_name_or_path`, and `data.dataset_path` in `config.yaml`. The model directory requires the complete Kimi K3.1 Pro structure configuration, converted BF16 safetensors weights, tokenizer, and image processor files. The entry does not convert MXFP4 weights to BF16; it removes the residual `quantization_config` from the source configuration, so only converted weights can be used. The tokenizer enables `trust_remote_code=True`, so model files should come from a trusted source.

The data follows the image-text conversation format of the Kimi-K3 example: `messages` in JSON/JSONL stores the conversation, and `images` stores the list of image paths. The current entry is used for image-text samples containing images and does not include the video processing pipeline from the reference configuration. Pre-filter samples with complete image placeholders and no more than 8192 tokens after encoding to avoid ordinary token truncation breaking the image-text correspondence.

## Starting Training

It is recommended to use [FSDPTraining](https://gitcode.com/Ascend/FSDPTraining) to launch training, which provides access to more training features such as mixed precision. The related adaptation is available at [PR](https://gitcode.com/Ascend/FSDPTraining/pull/62); refer to that PR for the startup method and configuration.

This example also provides a standalone startup script, executed from the repository root directory:

```bash
bash examples/kimi_k31_pro/run.sh
```

The script loads the CANN and ATB environments under `/usr/local/Ascend` by default, starts 16 processes via `torchrun`, and writes logs to the `logs/` directory of this example. The configuration can be overridden or the language model layers can be pruned using the Kimi-K3 startup method:

```bash
CONFIG_FILE=/path/to/config.yaml NUM_HIDDEN_LAYERS=4 bash examples/kimi_k31_pro/run.sh
```

When changing the number of cards, the FSDP, EP, and expert data parallelism in the YAML need to be adjusted accordingly; this example requires all CP dimensions to be 1. `model.skip_weight_load=true` is used only for performance debugging and sets parameters to zero after sharding, so the loss has no training precision significance; in this mode, it is recommended to also set `distributed.ep_plan.fixed_router=true`.

## Configuration Mapping

| Configuration Item | Setting in This Example |
| --- | --- |
| Parallelism strategy | FSDP=16, EP=8, expert data parallelism=2, CP=1 |
| Data scale | per-card batch=1, gradient accumulation=1, sequence length 8192, loading processes 8 |
| Precision | parameters BF16, FSDP gradient reduction FP32 |
| Optimizer | AdamW, learning rate `1e-5`, weight decay=0, no gradient clipping |
| Learning rate schedule | 10000 steps, first 10% linear warmup, then cosine decay to 0 |
| Save interval | 10000 steps |
| KDA and DSA | `ops.chunk_kda=ascendc`; pass `model.dsa_implementation` into the model's `dsa_config` |
| MoE | grouped expert matrix multiplication and `custom_ep_forward_fused` distribution |
| Device memory optimization | non-reentrant full-layer recomputation, MoE routing operator replay, local activation swapping |

Model-specific options are retained in the `model` section of the YAML and passed by the entry to the structure configuration; no new framework fields are added. The entry registers the recomputation context for the DSA auxiliary loss, and the training adapter aggregates non-null KL. On <term>Atlas A3 training products</term>, the Indexer KL is not computed, and training uses the main task CE.

## Device Adaptation

The example directory is `examples/kimi_k31_pro`, the model structure directory is `fsdp_turbo/models/kimi/kimi_k31_pro/`, and the training interface is `KimiK31ProTrainingModel`. The model registration entry is `register_kimi_k31_pro`, with the registration type `kimi_k31_pro`; callers using the old module path, class name, or registration type need to update accordingly. Visual attention is dispatched via `flash_attention_forward` based on the device of the query tensor, and the model side does not pass `device_type` redundantly.

DSA calls sparse attention through the `ops/` semantic interface. The `ascendc` implementation of SFA uniformly executes forward and backward through TorchNPU's `npu_sparse_flash_attention` and `npu_sparse_flash_attention_grad`; the BSND, TND, and softmax statistics paths no longer call the SFA/SFAG interfaces of `cann_ops_transformer`. An explicit error is reported when any TorchNPU interface is missing; configure `ops.sparse_flash_attention=eager` when a general reference implementation is required. BSND statistics are normalized to `[B,S,H]`, TND statistics to `[T,H]`, and TND indices are local subscripts within the document. `npu_sparse_flash_attention_grad` requires the number of candidate slots to be an integer multiple of 1024 between 1024 and 8192; the `index_topk=2048` in this example satisfies this constraint.

The Indexer KL is still computed only on <term>Ascend 950PR&950DT products</term> during training with gradients enabled; in other cases, `indexer_loss` is `None`. The training adapter aggregates only valid KL, returns only the main task loss when there is no KL, and clears the auxiliary loss reference at the end of each forward pass.

KDA selects the implementation backend through `ops.chunk_kda`. The `ascendc` backend selects the path according to the device model: <term>Ascend 950PR&950DT products</term> use the optimized backward interface, with beta sigmoid and its gradient processed externally; <term>Atlas A2 training products</term> and <term>Atlas A3 training products</term> select the new fused path or the legacy compatibility path according to the `fla_npu` interface capability. `skip_kda_recompute=true` retains intermediate results; when set to `false`, they are reconstructed during backward, trading computation for device memory.
