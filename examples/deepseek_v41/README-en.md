# DeepSeek-V4.1-Flash FSDP Training Example

This directory is independently adapted for `deepseek-ai/DeepSeek-V4.1-Flash`
(`model_type=deepseek_v41`) and does not modify or overwrite the legacy
DeepSeek-V4-Flash example in `examples/deepseekv4`.

The official model repository currently publishes only the `inference/model.py` reference implementation and does not publish a trainable
Transformers `deepseek_v41` modeling module. The required reference source code has been pinned and copied to
`fsdp_turbo/models/deepseek/deepseek_v41/`:

- `inference/model.py`
- `inference/engram.py`
- `inference/vision.py`
- `inference/image_processor.py`

The source code corresponds to revision `dba1be0a40aa45a94ad051997016db3960a90277`. When running the example, model Python files are no longer
downloaded or loaded dynamically. The model structure is read from `model.config_path` first, and from
`model.model_name_or_path/config.json` when not set; the tokenizer is read from `model.tokenizer_name_or_path`.

The reference architecture fields in `model_args.py` are split from the official `inference/model.py` above.
The [upstream license](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/blob/dba1be0a40aa45a94ad051997016db3960a90277/LICENSE) of this pinned version
is MIT, with the copyright notice `Copyright (c) 2023 DeepSeek`; the file header retains the upstream copyright and the full MIT license text.
The training configuration and backend selection modifications added by FSDPTurbo follow the Apache-2.0 license of this repository.

The language model adaptation code is split by responsibility within the same model directory:

| File | Responsibility |
|---|---|
| `model_args.py` | `ModelArgs` model structure parameters |
| `layers.py` | Base layers, vocabulary output head, MoE and MHC decoding layers |
| `engram/engram.py` | Engram residual module, hash layout and n-gram hash state |
| `engram/host_offload_engram.py` | `HostOffloadEngram` (ElasticBuffer) and `TorchHostOffloadEngram` (PyTorch) storage backends |
| `engram/engram_optimizer.py` | Dense and sparse optimizer orchestration, active-row Adam, scheduler and checkpoint utilities |
| `runtime.py` | Cross-layer attention cache |
| `utils.py` | Sequence boundary, RoPE frequency concatenation and temporary dtype utilities shared within the model |
| `compressor.py` | KV compression projection and pooling |
| `indexer.py` | Sparse index and candidate block selection |
| `attention.py` | Sliding window and compressed sparse attention |
| `dspark.py` | DSpark speculative decoding components and sampling |
| `model.py` | Transformer assembly, forward pass and compatibility exports of the original classes and functions |

Component imports uniformly use `from fsdp_turbo.models.deepseek.deepseek_v41.model import ...`.
The split does not change parameter names or checkpoint paths; all components share the cross-layer attention cache in `runtime.py`. `attention_mask`, `sfa_layout` and `cu_seqlens` are explicitly passed through forward parameters and no longer depend on global context.

`fsdp_turbo.models.deepseek.deepseek_v41` has removed the inference tensor parallel branch of the reference implementation itself and
the corresponding `world_size` and `rank` global state. It dispatches backpropagatable attention/mHC operators (including CPU fallback and
NPU implementation) through the FSDPTurbo `ops/` semantic layer, and provides an image-text causal-LM loss interface. The model-specific processor generates
`images` and `token_types` according to the official protocol, and the vision tower and language model can be jointly backpropagated. Training parallelism is uniformly
managed by FSDPTurbo: the shared expert SwiGLU uses TP, the packed routed experts use EP, and the remaining modules use FSDP2.

```bash
cd examples/deepseek_v41
bash run.sh
```

The computation precision of the training head is controlled by `model.head_compute_dtype` in YAML. <term>Atlas A3 training products</term>, <term>Ascend 950PR&950DT products</term> and
the TND example all set it to `bf16`, using a BF16 head + FP32 CE; when this field is not configured, the framework defaults to `fp32`:

```yaml
model:
  head_compute_dtype: "bf16"
```

`head_compute_dtype` only controls the matrix multiplication precision of the vocabulary projection and does not change parameter storage or optimizer configuration.
The logits are converted to FP32 before computing cross-entropy; the logits returned in BF16 mode are BF16.
BF16 projection has rounding differences. After enabling it, the loss curve, gradient norm and training throughput should be compared.

On Ascend NPU, `head_compute_dtype: "hf32"` can also be set: the input and head weights are converted to
FP32 during projection, and the head forward and backward matrix multiplications temporarily enable
`torch_npu.npu.matmul.cube_math_type = torch_npu.npu.CubeMathType.USE_HF32`,
restoring the original setting after computation completes or an exception occurs. HF32 is a matrix multiplication computation mode; the returned logits and cross-entropy remain
FP32, and parameter storage and optimizer configuration are unchanged. This mode requires an NPU and a `torch_npu` that supports the above interface,
and reports an explicit error on CPU/CUDA or when the interface is missing. HF32 also has precision differences, and training performance must be validated on the target device.
For interface semantics, see the [Ascend Documentation](https://www.hiascend.com/en-sg/document/detail/en/Pytorch/latest/apiref/customapi/docs/en/custom_APIs/torch_npu-npu/torch_npu-npu-matmul-cubeMathType.md).

Model structure parameters are read first from the JSON file specified by `model.config_path`; when not set, they are read from
`model.model_name_or_path/config.json`. If the selected file does not exist, an error is reported directly without falling back to the built-in configuration in the repository.
`config_path` is a file path, and `model_name_or_path` is a directory path; relative paths are resolved against the process working directory.
By default, the officially released FP8/FP4 weights are not read, and model parameters are randomly initialized in BF16; when
`model.load_pretrained_weights` is enabled, they are initialized from dequantized BF16 Hugging Face safetensors.

```yaml
model:
  model_name_or_path: /path/to/DeepSeek-V4.1-Flash
  config_path: /path/to/custom_model_config.json  # Optional, takes priority over config.json in the model directory
```

The TND example configuration uses `data.dataset_path` to point to a packed JSONL dataset; the
`documents` of each record contain one or more preprocessed documents. After preparing JSONL in the `messages + images` format,
use `data_process/pack_deepseek_v41_tnd.py` in this directory to pack it. Image paths should be absolute paths, or resolvable relative to
the runtime working directory.

```json
{"messages":[{"role":"user","content":"describe this image"},{"role":"assistant","content":"image content is……"}],"images":["/path/to/image.jpg"]}
```

## Testing with Fictional Image-Text Data

`generate_mock_data_for_vlmodel.py` is adapted from the script of the same name in MindSpeed-MM. It can generate duplicate samples with a fixed image size,
number of images and text length, and is used to validate the training pipeline and measure throughput. It uses the tokenizer,
conversation template and image grid rules of this model to count the sequence length after image expansion.

Execute in the repository root directory (install FSDPTurbo dependencies first):

```bash
python examples/deepseek_v41/generate_mock_data_for_vlmodel.py \
  --tokenizer_path /path/to/DeepSeek-V4.1-Flash \
  --model_name_or_path /path/to/DeepSeek-V4.1-Flash \
  --pic_width 512 --pic_height 512 --num_pics 2 \
  --text_length 1024 \
  --num_samples 512 --save_dir ./data/mocked_v41
```

By default, it outputs JSONL and a random JPEG reused by all samples. The `images` of each sample references the
absolute path of that image, so the training process needs to be able to access the generation directory; in multi-node runs, it should be placed on shared storage. The generator outputs
the actual number of text tokens and the total number of tokens after image-text expansion. `--text_length` is the lower bound of tokens for the combined
user and assistant repeated text; the generator continues to use the repetition count formula of MindSpeed-MM and pads the length
according to the actual tokenization result. The generator does not limit the total length after image-text expansion; when it exceeds `data.max_seq_length` in the training YAML,
the data loader truncates the text and retains the complete image. If the image and the necessary conversation markers themselves
exceed the training length, the data loader reports an error. `--output_format json` can be used to output the array format.

Fill the absolute path of the JSONL output by the generator into `data.dataset_path`, keep `data.is_multimodal: true`,
and then run `bash examples/deepseek_v41/run.sh`. This data consists of repeated text and random images and is used only for
functional and performance testing.

During training, `data.max_seq_length` controls both the truncation length of the plain-text tokenizer and the length of image-text samples after image
expansion. When an image-text sample is too long, the DeepSeek-V4.1 processor allocates the budget by prompt/response length
and truncates the excess text; the image token intervals are retained completely, and the positions of images in the sequence are updated synchronously.
If the image and the necessary conversation markers themselves already exceed the budget, data processing reports an error, and the number or size of images should be reduced,
or `max_seq_length` should be increased.

## Data Format Conversion

If the data format used is the native LLaVA format rather than the JSON format above, for example, the original `llava_instruct.json` format is:

```json
[
  {
    "id": "000",
    "image": "000.jpg",
    "conversations": [
      {
        "from": "human",
        "value":"describe this image"
      },
      {
        "from":"gpt",
        "value":"image content is……"
      }
    ]
  },
]
```

The following script can be used for conversion

```bash
bash convert_llava_for_fsdp_turbo.sh
```

## TND and BSND Training

Use `config.yaml` as a template to create a local TND configuration copy, for example `config_tnd.local.yaml`, set
`data.sfa_layout: TND`, `data.batch_size: 1`, and select the top-level `ops.sparse_flash_mla` backend according to the device.
`data.sfa_layout: TND` concatenates the documents in the same record along the token dimension, passes the per-document
`actual_seq_len` to SparseFlashMla, and isolates attention, positional encoding and loss. The existing `config.yaml` is retained for non-packed data.
When `BSND` is explicitly set for packed data, the same dataset is padded along the batch dimension for easier comparison.
TND CP supports the fused lightning indexer and its query chunking; when the fused indexer is disabled, the entire segment uses FP32 index computation; the ordinary multi-document path without the TND runtime installed still requires disabling the fused indexer.
The fused compressor supports multi-document TND, and compression grouping and pooling are performed independently per document.

TND attention only supports the `ops.sparse_flash_mla: ascendc` fusion path and does not provide an eager fallback. The CANN sliding window path only accepts an `attention_mask` that is not passed or is fully valid, and raises `NotImplementedError` when masked tokens are present. BSND with padding should use `eager`, and the mask must cover the complete KV (including compressed KV).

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

When using the same packed dataset to compare TND/BSND, create a separate local BSND configuration copy, explicitly set
`data.sfa_layout: BSND` and select the same `ops.sparse_flash_mla` backend; do not modify the original
`config.yaml`. If comparing loss or gradients, both temporary configurations should also disable `fixed_router`
and keep the seed and remaining training parameters consistent: the current fixed routing assigns experts by the flattened token index,
and BSND padding changes the index. On <term>Atlas A2 training products</term>/<term>Atlas A3 training products</term>, when using the SparseFlashMla path without compressed KV,
set `FSDP_TURBO_CMP_MASK_MODE_WITHOUT_KV=3`; <term>Ascend 950PR&950DT products</term>
use the default value.

## Currently Supported Scope

| Capability | Status |
|---|---|
| BF16 image-text causal-LM training | Supported |
| FSDP2 | Supported |
| Shared expert SwiGLU tensor parallel | Supported |
| Routed expert expert parallel | Supported |
| Padding attention mask | Supported |
| Packed TND/BSND SparseFlashMla training | Supported; requires supporting CANN operator package |
| Official FP8/FP4 checkpoint loading | Not yet supported |
| V4.1 attention tensor parallel | Not yet supported |
| V4.1 BSND KV-AllGather CP | Supports unpacked text, image-text, and right padding; can be combined with Block recomputation and [Chunk Loss](#chunk-loss) |
| CSA2 cross-layer compression state and sparse index structure | Supports construction and structure validation |
| CANN Compressor/CompressorGrad fusion compression operator | Optional; set `ops.compressor: ascendc` |
| Lightning Indexer fusion operator | Optional; supports <term>Atlas A3 training products</term> (Ascend 910_93), Ascend 910B/910C, and Ascend950DT |
| SparseLightningIndexerKLLossGrad fusion operator | `model.indexer_loss_coeff` defaults to `0.0`; when set to a positive value, the auxiliary gradient is enabled. `model.use_fused_lightning_indexer_loss` defaults to `false`, using PyTorch; when set to `true`, the fused SLIG is used with priority, falling back to PyTorch when the operator is missing or the input shape is unsupported. |
| LightningIndexerKLLoss fusion operator | Set `model.track_indexer_kl_loss: true` and `model.indexer_loss_coeff > 0` to record `Indexer KL` at logging steps. `model.use_fused_indexer_kl_loss` controls the KL scalar computation: defaults to `true`, using the fused operator with priority and falling back when unsupported; when set to `false`, the PyTorch implementation on the input device is used. The metric is averaged over valid queries, summed across layers, and multiplied by `indexer_loss_coeff`; it does not participate in gradient computation. |
| MhcPreSinkhornPremix/MhcPost fusion operator | Set top-level `ops.mhc_pre_sinkhorn_premix` and `ops.mhc_post` to `ascendc`; set to `eager` to use the PyTorch implementation |
| TileKernels sqrtsoftplus router | Set top-level `ops.sqrtsoftplus_router: tilekernels`, supporting normalized sqrtsoftplus routing with topk>1; explicit `eager` preserves the PyTorch path, and omitting the configuration selects automatically. See TileKernels |
| TileKernels MhcPost | Optional for Ascend 950PR&950DT products; set top-level `ops.mhc_post: tilekernels`, replacing only post |
| Engram Gate backend | `model.engram_gate_impl` takes `eager` (default), `pypto`, or `tilekernels`; TileKernels preserves the lookup table and WKV on Ascend 950PR&950DT products, replacing only the gate |
| Clipped SwiGLU forward and backward fusion | Optional; set `model.use_fused_clipped_swiglu: true`, and the model's `swiglu_limit` must be greater than 0 |
| Inplace-RoPE Triton operator | Optional; set `ops.inplace_rope: triton` |
| DeepGEMM attention output projection | Optional; set top-level `ops.einsum: deepgemm`, optimizing only `wo_a` for BF16 NPU |
| Vision FlashAttentionScore/Grad fusion operator | Optional; set `ops.vision_flash_attention: ascendc`; supports only BF16 |
| CSA2 activation recompute | BSND CP and TND support Block recomputation, with cross-layer state explicitly passed |
| Engram BF16 training, hash table resident row splitting | Supported (validated on CPU with two processes) |
| Engram Host BF16 + ActiveRowAdam FP32 moments | Optional backend integrated; ElasticBuffer requires supporting CANN operator package |
| DSpark training | Not yet supported |

Unsupported paths are explicitly rejected/disabled in the adapter or configuration to avoid misusing the old V4 implementation for V4.1.

After the fusion index switch is enabled, the current NPU model is read and the implementation is selected automatically: <term>Atlas A3 training products</term> (Ascend 910_93), Ascend 910B/910C use `LightningIndexerV2/SparseLightningIndexer`, and Ascend950DT uses `QuantLightningIndexer/QuantSparseLightningIndexer`. The <term>Atlas A3 training products</term>/910B/910C path requires the installation to provide `cann_ops_transformer` or `cann_ops_transformer_custom` with candidate source/consumer operators; the Ascend950DT path requires Python 3.11, `cannbotdsl`, `cannbot_arena_net_ops`, and the supporting `cann_ops_transformer`, with the AOT profile fixed at `index_topk=512` and supporting 64/128 PA page sizes. When the fusion indexer is disabled, the PyTorch implementation is used. The current fusion path is only integrated into training/entire-segment prefill, and has not yet been integrated into the accumulated sequence metadata of per-token decode.

mHC selects the pre/post backend separately through top-level `ops`. `mhc_pre_sinkhorn_premix: ascendc` fuses the projection, Sinkhorn, and premix before each Attention/FFN, and `mhc_post: ascendc` fuses the residual mixing after sublayer outputs. The training backward is handled by the supporting CANN operators, including the `h_pre` gradient passed across sublayers. The AscendC path requires the supporting operator package to include premix forward/backward and post forward/backward operators, with pre requiring `hc_mult=4` and `hc_sinkhorn_iters=20`; the available hidden dimension specifications are determined by the installed operator package. `MHCPre` and `MHCPost` retain independent module boundaries, and parameters still belong to the Block. The old mHC switch has been removed; see Multi-operator backends for the complete configuration.

After the fusion compression switch is enabled, KV source layers with a compression ratio greater than 1 call the training-version CANN `Compressor`, and the backward calls the supporting `CompressorGrad`; a compression ratio of 1 still retains the ordinary linear projection. The current model has no compressor positional bias, so a zero `ape` is passed to the operator. This path requires `cann_ops_transformer` to match the CANN/torch-npu version; it remains disabled by default, and when disabled, the original FP32 projection and softmax pooling implementation continues to run.

BSND training uses the model's native KV-AllGather CP. The following example enables chunk loss simultaneously.

```yaml
ops:
  sparse_flash_mla: ascendc
  mhc_pre_sinkhorn_premix: eager
  mhc_post: eager
distributed:
  kv_allgather_parallel_size: 2
```

TP, Ulysses, and KCP are all set to 1, and `memory.chunk_batch` is disabled. The example Trainer pads the sequence to the right according to the CP size and the compression ratio of each layer, and the padded length must be within `data.max_seq_length`. Each rank passes the complete, unshifted `labels`.

SparseFlashMla selects the CANN implementation through top-level `ops.sparse_flash_mla: ascendc`; setting it to `eager` supports only the BSND PyTorch reference implementation. Enabling `model.use_fused_lightning_indexer`, `model.use_fused_clipped_swiglu`, and `ops.vision_flash_attention: ascendc` is allowed; Compressor selects the CANN implementation through top-level `ops.compressor: ascendc`. mHC selects the AscendC implementation through top-level `ops.mhc_pre_sinkhorn_premix: ascendc` and `ops.mhc_post: ascendc`.

When recomputation is enabled per Block, the cross-layer KV and index states are explicitly passed, and the CP/EP communication is fully replayed.

```yaml
memory:
  recompute: true
  recompute_plan:
    apply_modules:
      - model.layers.{*}
    flatten_inputs: true
    early_stop: false
```

For image-text data, set `data.is_multimodal: true` and use the existing processor. The language sequence is split only after the complete vision fusion, allowing images to span shards, preserving MoE image routing, and excluding images and padding from the Engram history. Mixed pure text and whole batches without images are supported; vision encoding is still executed redundantly on each CP rank, and no reduction of vision device memory with CP is promised.

After the Clipped SwiGLU fusion switch is enabled, shared experts and routed experts with `swiglu_limit > 0` call the CANN `ClippedSwiglu`, and the backward calls the supporting `ClippedSwigluGrad`, fusing clipping and activation computation. This path requires `cann_ops_nn` to provide both forward and backward interfaces and the supporting CANN kernels. When EP is used, the built-in `all2all`, `allgather`, `chunkmoe`, `mc2`, `domino`, and `custom_native_eager_forward` are integrated with this switch. The configuration layer does not restrict the dispatcher, nor does it require `use_fused_ops` or `use_swiglu` to be `true`; other custom or callable dispatchers need to integrate the fused activation themselves. When the switch is enabled and the limit is positive, the integrated paths explicitly select clipped SwiGLU. `custom_native_eager_forward` keeps FP32 activation and multiplies the routing weight before the down projection; the built-in paths continue to use the grouped GEMM activation dtype and multiply the routing weight in the combine stage after the down projection. The switch does not change the dtype, the weight multiplication position, or the parameter layout of each path. It remains disabled by default, and when disabled, the original clipping and SwiGLU implementation continues to be used; when `swiglu_limit <= 0`, the original activation path of each dispatcher is preserved. When MC2 encounters any source rank with no input, all ranks uniformly fall back to the general AllToAll. The current fusion path supports only eager autograd first-order gradients, and does not include TorchAir graph mode or higher-order gradients.

The DeepGEMM output projection is enabled through the top-level `ops` configuration in the training YAML:

```yaml
ops:
  einsum: deepgemm
```

`einsum: eager` uses the original `torch.einsum`; `einsum: deepgemm` replaces only the `wo_a` forward and first-order backward for BF16 NPU, while `wo_b` keeps the original implementation. A compatible DeepGEMM Ascend must already exist in the environment; when explicitly selected but `deep_gemm` is not installed, a warning is issued once on rank 0 and it falls back to the original `torch.einsum`, with forward and backward still executed on the original input device. The dependency detection result is cached per process; the first call and variable-length inputs may trigger JIT compilation. If installed but the dependency is broken, the interface is incompatible, or JIT or device execution fails, an error is still raised and is not masked by the fallback. Non-BF16 inputs and einsum expressions not currently supported by DeepGEMM directly use the eager implementation. This option cannot be enabled simultaneously with the current native KV-AllGather CP; the configuration initialization will reject this combination.

The default 8-card topology is `FSDP=4, TP=2, EP=4, expert DP=2`. Attention contains the special head layout of attention sink and indexed sparse-attention, so it is currently kept duplicated and cannot directly apply the general Colwise/Rowwise rules; `cp_plan` is also kept empty.

## Chunk Loss

Both non-CP training and native BSND KV-AllGather CP can enable chunk loss under `memory`, disabled by default.

```yaml
memory:
  chunk_loss: true
  chunk_loss_size: 512
```

`chunk_loss_size` is the number of tokens per chunk on this card and must be a positive integer. When `labels` are present, the output head computes the vocabulary projection and FP32 cross-entropy chunk by chunk, returning `loss` and `logits=None`. When `labels` are absent, the complete logits are still returned. The projection supports FP32, BF16, and HF32; HF32 requires a supporting Ascend environment.

BSND CP first shifts the labels on the complete sequence, then splits them to each rank, preserving the prediction targets across card boundaries. The CP group sums the losses of all cards, averages by the global number of valid targets, and ignores padding and `-100`. Packed-TND CP also supports `memory.chunk_loss`: it shifts and masks document boundaries on the complete packed stream, then computes chunk by chunk according to the runtime split points, supporting unequal-length shards and fully ignored labels. Padding labels must be set to `-100` by the upstream data processing. Block-level `memory.recompute` can be enabled simultaneously, requiring `flatten_inputs: true` and `early_stop: false`, and the recomputation scope cannot include the head or the root module.

The plans for recompute and activation swap can continue to match decoder layers, but cannot cover `model.head` or the root module (including wildcards that match them). The `torch.func` used for chunked differentiation does not support the saved-tensor hooks of these wrappers; the configuration rejects this combination in advance.

The general implementation from the main repository is used, and cross-chunk weight gradients are accumulated in the dtype of the passed head weights. When BF16 head projection is combined with BF16 gradient accumulation, the buffer usage is half that of FP32; logits are still converted to FP32 to compute cross-entropy, and the loss also remains FP32. Multi-chunk low-precision accumulation introduces rounding errors, which should be compared against the loss curve and gradient norm in actual training. FP32/HF32 projection weights and their gradient accumulation still use FP32, and do not have the above buffer halving benefit.

## Engram Splitting

In the official release configuration, Engram is located at layers 1 and 14 (0-indexed). Each position queries `(4 - 1) × 8 = 24` hash buckets, with each bucket vector 256 wide. The two tables have 384,006,168 and 384,016,682 rows respectively, with approximately 98.306B and 98.308B parameters respectively. Engram no longer retains the FP8 `ParallelEngramEmbedding` path from the reference implementation. The storage backend directly determines the table implementation; two implementations are currently supported: PyTorch Host offload and CANN `ElasticBuffer`. The hash table is split by rows along the EP domain, with TP/EDP copies sharing the same row shard; the small `wkv`, `q_weight`, and `k_weight` are still managed by the FSDP of their owning Block. FSDPTurbo automatically adds the table parameters to the FSDP ignore set, so there is no need to modify `fsdp_plan`, nor to configure general TP for the table.

The current training configuration places a release-scale Engram table with 384,006,168 rows at layer 1; its BF16 pure weights are approximately 183.11 GiB, and actual execution must evaluate capacity in combination with the split gradients and optimizer state.

Host Engram always creates the table on meta first, with no need to pass a mesh when constructing the model. Other parameters and runtime buffers are created on CPU first. `prepare_deepseek_v41_model_for_fsdp` converts ordinary parameters to meta parameters of a unified dtype, only moves buffers while retaining their values and dtype, and does not move the full model parameters to the device. Subsequently, `FSDPTurbo` shards parameters according to the EP/FSDP mesh and allocates local Engram weights. When existing weights are not loaded, `initialize_deepseek_v41_model` uniformly materializes the local parameter shards of each rank and performs random initialization; when loading existing weights, `initialize_deepseek_v41_model(..., initialize_weights=False)` is called first to materialize only local parameters, and then `from_pretrained` is called. The initialization logic is divided into three layers by responsibility in `adapter.py`:

- `_materialize_parameters` only allocates storage for local parameter shards that have not yet been materialized, retaining shared parameter aliases and all buffers.
- `_init_weights` only initializes the direct parameters of the current module, centrally maintaining DeepSeek's initialization rules for embedding, head, vision projection, mHC, and experts scaled by layer depth;
  The expert `gate_up_proj` scales only the up portion of the local shard by global row offset, with no need to re-shard. The vision projection and normalization types are determined only once per module; the full parameter path is constructed only when the gate/shared-expert suffix matches.
- The public entry `initialize_deepseek_v41_model` first materializes; when `initialize_weights=True`, it then calls `_init_weights` in the original order of parent modules before child modules,
  maintaining the random sampling order under a fixed seed and fixed parallel topology. Host Engram is still allocated and initialized by its own hook.

Initialization adopts a "split first, then materialize" flow, does not use entire-model `to_empty()`, and retains DeepSeek-specific weight initialization rules. `_materialize_parameters` and `_init_weights` are internal implementations; users still call the original public entry.

`device` is only used to materialize meta parameters; already materialized parameters are not reallocated, and shared parameters remain the same object. When loading existing weights, set `initialize_weights=False` to only allocate storage without random initialization or overwriting existing values, avoiding HF checkpoint copying to meta parameters becoming a no-op. When CPU Offload is enabled, local parameter shards are materialized on CPU; buffers remain on the compute device. The example's `build_model` already adopts this flow:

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

Do not call ordinary `model.to()` or entire-model `to_empty()` on the meta table before splitting; use the prepare and initialize functions above. The optimizer should be created after local parameters are materialized, initialized, or loaded. prepare discards existing parameter values and is not applicable to models that have already loaded weights; RoPE, hash constants, and already materialized Host Engram tables are not cleared by initialize. The model construction entry does not accept a mesh; splitting is uniformly managed by FSDPTurbo. Deferred initialization derives random seeds by global seed, layer number, and row start, and is reproducible under a fixed topology and the same initial seed; it does not guarantee element-wise consistency with the random values of initializing the full table first and then splitting.

When loading Hugging Face safetensors weights that have been dequantized to BF16, parallelism must be applied first and local parameters materialized:

```yaml
model:
  model_name_or_path: /path/to/DeepSeek-V4.1-Flash-BF16
  config_path: examples/deepseek_v41/model_config/config_full_bf16.json
  load_pretrained_weights: true
  pretrained_strict: true
  pretrained_engram_rows_per_chunk: 65536
```

`config_path` is relative to the process working directory or an absolute path. Loading full official weights must use `config_full_bf16.json`; it retains the full language/vision topology of the released model, while disabling MTP/DSpark that are not supported by the current training, and sets the parameter type to BF16. The original `config.json` retains the FP8/FP4 inference settings of the released model and cannot be directly used for the current BF16 training entry. `model_config/config_8p*.json` and `model_config/config_16p_A5.json` change the compressor/indexer source topology and are only used for randomly initialized cropped models.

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

The loader directly reads the FSDP/TP/EP shards required by the current rank through DCP, and merges HF's `w1/w3/w2` expert weights into this repository's `gate_up_proj/down_proj` layer by layer. The Engram table is streamed into Host weights by EP row range and fixed row blocks, and a complete table is not constructed on a single rank. The weight directory must contain `model.safetensors.index.json` (or a single/multiple safetensors files without an index); the current entry only accepts dequantized weights and does not process FP8 scale during the loading phase. Residual `.scale` and `mtp.*` weights that are explicitly disabled by the training model are ignored; `strict: true` requires the remaining weight structure to be exactly consistent with the model JSON in this repository. The training entry loads HF initial weights only when `model.load_pretrained_weights: true`; this switch does not affect DCP checkpoint recovery. The current HF initial loading requires `distributed.expert_fully_shard_parallel_size: 1`; EP and ordinary FSDP can be split normally.

The training adapter executes Engram within the Block, ensuring that projection parameters have been materialized by FSDP. Images and padding truncate n-grams and mask Engram injection at the corresponding positions. Construction fails when there is no tokenizer, the compression vocabulary does not match, or hash buckets exceed the table size. Current validation covers CPU/Gloo queries, sparse gradients, optimizer, gradient norm, and small-model image-text backward; multi-node GPU/NPU performance or release size has not yet been validated.

## Engram Host Offload

Engram only exposes the storage backend configuration. By default, PyTorch Host offload is used, which does not depend on additional CANN extensions:

```yaml
model:
  engram_storage_backend: host_offload
```

To use CANN `ElasticBuffer` to accelerate Host offload, change to:

```yaml
model:
  engram_storage_backend: elastic_buffer
```

Training, data generation, and TND packaging should use the same model structure JSON. The training YAML sets `model.config_path`, the data generation script uses `--config_path`, and the packaging script uses `--config-path`; when not set, they read `config.json` from their respective `model_name_or_path` / `--model_name_or_path` / `--model-name-or-path` directories.

Both Host backends automatically compute the maximum token capacity per rank based on the model's batch, sequence length, and N-gram column count, and always use pinned host memory. The physical row count is aligned upward to 2048 for equal division along EP; padding rows do not participate in hashing. The authoritative BF16 shard of the table and the two FP32 Adam moments reside on CPU, and FSDP only manages the gate parameters; ActiveRowAdam uses the same learning rate and scheduling parameters as the ordinary optimizer, and its update formula is consistent with SparseAdam. Sparse gradients remain FP32 during merging, accumulation, clipping, and optimizer updates. The optimizer reads and writes only the active rows of the current step through `index_select`/`index_copy_`, and finally converts the updated weight rows back to BF16, avoiding the mixed-precision sparse addition that native SparseAdam triggers under the combination of BF16 weights and FP32 moments, which grows with the full table size. The two moments are still dense tensors of the same shape as the EP-local full table shard; in the current single-table configuration with 8 EP ranks on the same node, the BF16 weights and FP32 moments total approximately 915.55 GiB.

Both Host backends require `EP > 1`. `host_offload` uses PyTorch `all_to_all_single` with explicit CPU/NPU transfers, does not depend on `cann_ops_transformer`, and currently targets only the eager correctness path; `elastic_buffer` requires installing a CANN operator package that provides the `cann_ops_transformer.ElasticBuffer` training interface. When the operator package does not support directly registering Host storage, eager resubmits on every forward; `torch.compile` will explicitly reject this path to avoid silent errors where the table is not updated. The Host table does not participate in TP and can coexist with the current TP plan that only splits the shared expert; applying TP, PP, or cross-EP degree checkpoint conversion to the Engram module itself is still not supported; BSND KV-AllGather CP is supported, while other CP combinations are still not supported.

Token compression, special token processing, and hash multiplier have been kept at the same ABI as the released reference implementation. When the compression vocabulary is not 99,092, it fails directly instead of silently rewriting the configuration after a warning.

### CP Long-Sequence Chunking

`enable_long_sequence_chunking` defaults to `false`. When set to `true`, CP attention, shared experts, and fused MHC are chunked according to the settings of `long_sequence_chunking_plan`. The BSND fused indexer is enabled independently; the query chunking of the TND fused indexer is described below. `long_sequence_chunking_plan` accepts the following override values:

| Parameter | Default | Meaning |
| --- | ---: | --- |
| index_query_tile | 256 | Enables TND fused indexer chunking when the master switch is enabled and the value is greater than 0, aligned by compression ratio; 0 or master switch off means computing the entire segment |
| attention_query_tile | 256 | The number of local queries per chunk in CP attention, 0 means computing the entire segment |
| shared_expert_chunk_size | 2048 | The number of local tokens per chunk in CP shared experts, 0 disables |
| mhc_pre_sequence_tile_size | 2048 | The sequence length per chunk in fused MHC premix, 0 disables |

The TND fused indexer requires `model.use_fused_lightning_indexer: true`, and chunking is enabled only when `enable_long_sequence_chunking: true` and `long_sequence_chunking_plan.index_query_tile > 0` are set simultaneously; `enable_stream_indexer` is not needed. Old configurations must delete `enable_stream_indexer`. The non-fused indexer does not use the query chunking configuration. ChunkMoE, Block recomputation, and chunked loss use their respective configurations.

## TND Long-Sequence CP Configuration

For the 1M model structure, refer to `model_config/config_16P_A5_1mseq.json`. Set `enable_long_sequence_chunking: true` and `long_sequence_chunking_plan` in the selected model JSON, set `data.sfa_layout: TND` and `data.batch_size: 1` in the local training YAML, and configure KV-AllGather CP, EP, and expert FSDP according to the actual number of cards. The data can use packed JSONL containing a `documents` array, or be generated from unpacked records through `data.pack_online: true`; see online packing for details. Output head chunk loss, fused indexer query chunking, attention chunking, and full-layer recomputation can be enabled simultaneously; recomputation requires `flatten_inputs: true` and `early_stop: false`. The fused compressor already supports multi-document TND and can be enabled according to the device and operator environment.
