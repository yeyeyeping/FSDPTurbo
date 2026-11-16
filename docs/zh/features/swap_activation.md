# 激活值交换

激活值交换（Swap Activation）在计算过程中异步将激活值卸载到CPU内存，反向时再回传，以PCIe带宽换取设备显存。

## 功能原理

FSDPTurbo提供`TensorSwapManager`管理激活值的异步搬运。对指定模块应用交换后，其forward被包装：

1. 前向计算完成后，激活值通过`SwapTensor`异步从device卸载到卸载后端：默认是 host（pinned CPU 内存），也可配置为远端 DRAM 内存池。
2. 反向计算需要该激活值时，异步从卸载后端回传到device。
3. 通过多流异步执行，使数据搬运与计算重叠，降低显存峰值。

## 配置方法

在`config.yaml`的`memory`段开启，模块匹配规则与重计算（recompute_plan）一致：

```yaml
memory:
  swap_activation: true
  swap_backend: "bigmemory"   # local(default) / bigmemory（远端 DRAM 池）
  swap_activation_plan:
    apply_modules:
      - model.layers.{*}
```

| 参数 | 说明 |
|---|---|
| `swap_activation` | 激活值交换总开关 |
| `swap_backend` | 卸载后端：`local`（默认，pinned CPU 内存）或 `bigmemory`（远端 DRAM 池，需同时配置顶层的 `dram_pool`） |
| `swap_activation_plan.apply_modules` | 应用交换的模块列表，支持`model.layers.{*}`层级通配符。开启交换时该列表不能为空，否则启动报错 |

配置后由`FSDPTurbo`初始化流程自动应用，无需额外代码。选择`bigmemory`时，`dram_pool`的连接参数、`region.activation`容量与异步搬运细节见[远端内存池（Memfabric）卸载](./memfabric_remote_pool.md)。

## 远端卸载后端（bigmemory）

`swap_backend: "bigmemory"` 时，激活值不再落到 pinned host，而是直接 D2G 到远端 DRAM 池的持久块，反向时 G2D 回传，路径上**没有 Host 中转**：

- 每个 swap key 在首次使用时从 `region.activation` 子窗口申请一个远端块，之后跨迭代复用；块容量固定，若后续 batch 使激活 shape 变大，会显式报错（窗口不会静默超卖）。
- 非连续/带偏移的视图（如 CP 切分）在异步模式下先拷入连续 staging，回传时把 staging 交给 autograd，避免对原视图做 G2D。
- 搬运在专用 `d2h_stream` / `h2d_stream` 上异步执行（`dram_pool.async_copy=true`，默认），与前后向计算重叠；源张量会保留到 stream 排空，端点（HBM MR）在排空后再释放。
- D2H 端点在本轮激活排空后释放，H2D 端点在反向结束（layer 0）统一释放；激活值与优化器使用各自独立的 store 和方向表，端点在两者之间不会互相误释放。
- 每 rank 的激活子窗口容量为 `region.activation.size // LOCAL_WORLD_SIZE` 后再向下 2M 对齐；窗口耗尽会报错并提示增大该值。

## 交换重计算边界输入

通过`memory.recompute_plan.swap_inputs`交换`recompute_plan.apply_modules`指定的checkpoint边界输入。配置示例见 [激活重计算](./recompute.md)。

## 适用场景

- 长序列训练（激活显存占比高）
- 大batch size场景
- 显存紧张、需进一步压缩激活显存的场景

## 注意事项

- 交换会引入PCIe/网络数据搬运开销，需确保计算与搬运能有效重叠，否则可能降低吞吐。
- 建议仅对激活显存占用大的模块（如decoder层）开启。
- 可与重计算、CPU Offload等其他内存优化手段组合使用。
- 使用`bigmemory`后端时，远端块跨迭代持久占用窗口：申请量约为“参与交换的 key 数 × 单 key 最大激活”，需据此配置`dram_pool.region.activation.size`；同时需开启`dram_pool.enabled=true`，且 `dram_pool.async_copy=true` 仅支持`data_op_type=DEVICE_RDMA`。
- 本地与远端后端不要在同一进程内混用：`swap_backend`是进程级选择，所有交换 context 共用同一个后端。
