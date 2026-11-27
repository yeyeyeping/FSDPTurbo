# 激活值交换

激活值交换（Swap Activation）在计算过程中异步将激活值卸载到CPU内存，反向时再回传，以PCIe带宽换取设备显存。

## 功能原理

FSDPTurbo提供`TensorSwapManager`管理激活值的异步搬运。对指定模块应用交换后，其forward被包装：

1. 前向计算完成后，激活值通过`SwapTensor`异步从Device卸载到卸载后端：默认是Host（pinned CPU内存），也可配置为远端DRAM内存池。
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
| `swap_activation_plan.impl` | `legacy`使用上述`TensorSwapManager`，默认值为`legacy`；`stash`通过autograd保存张量的钩子接入共享交换缓存 |
| `swap_plan.eviction_policy` | 共享缓存的驱逐策略：`fifo`（默认）、`belady`或`size_order`；`size_order`优先换出较大的payload，相同大小按保存顺序选择 |

配置后由`FSDPTurbo`初始化流程自动应用，无需额外代码。选择`bigmemory`时，`dram_pool`的连接参数、`region.activation`容量与异步搬运细节见[远端内存池（Memfabric）卸载](./memfabric_remote_pool.md)。

## 远端卸载后端（bigmemory）

`swap_backend: "bigmemory"` 时，激活值不再落到pinned host，而是直接D2G到远端DRAM池的持久块，反向时G2D回传，路径上没有Host中转**：**

下文统一用D2G/G2D表示设备与远端DRAM池之间的搬运；实现中的流沿用D2H/H2D命名（如`d2h_stream` / `h2d_stream`），端点按D2G/G2D方向描述。

- 每个swap key在首次使用时从 `region.activation` 子窗口申请一个远端块，之后跨迭代复用；块容量固定，若后续batch使激活shape变大，会显式报错（窗口不会静默超卖）。
- 非连续/带偏移的视图（如CP切分）在异步模式下先拷入连续staging，回传时把staging交给autograd，避免对原视图做G2D。
- 搬运在专用D2G/G2D流（`d2h_stream` / `h2d_stream`）上异步执行（`dram_pool.async_copy=true`，默认），与前后向计算重叠；源张量会保留到stream排空，端点（HBM MR）在排空后再释放。
- D2G端点在本轮激活排空后释放，G2D端点在反向结束（layer 0）统一释放；激活值与优化器使用各自独立的store和方向表，端点在两者之间不会互相误释放。
- 每rank的激活子窗口容量为 `region.activation.size // LOCAL_WORLD_SIZE` 后再向下2MB对齐；窗口耗尽会报错并提示增大该值。

## Stash激活交换

`stash`模式仅支持`memory.swap_backend: local`，与`bigmemory`组合会在配置初始化时报错；远端激活卸载请使用`legacy`模式。

`stash`模式与重计算输入交换、算子重放复用同一个`SwapManager`和缓存，资源及驱逐策略统一由`memory.swap_plan`配置，模块范围由`swap_activation_plan.apply_modules`配置。资源配置在初始化时统一校验。

所有满足交换条件的张量均进入缓存，不按大小跳过`put/pop`。使用`swap_plan.eviction_policy: size_order`时，缓存从当前可驱逐的句柄中选择payload字节数最大的一个，继续沿用现有的软阈值、容量限制和异步搬运流程；非连续张量按实际复制窗口计费，量化张量按量化后的payload计费。小张量仍参与容量管理，数量增多时也会被驱逐。该策略不会因张量跨步大小变化而增删保存序号；预取图仍依赖稳定的保存及首次读取顺序，动态控制流或去重关系变化仍可能降低预取效率。

`keep_rate`决定软阈值，为0时每次保存都会立即发起换出，大小优先策略难以产生差异；希望保留小张量时，可设置大于0的保留比例。例如：

```yaml
memory:
  swap_activation: true
  swap_backend: local
  swap_activation_plan:
    impl: stash
    apply_modules: ["model.layers.{*}"]
  swap_plan:
    capacity_mb: 1024
    keep_rate: 0.5
    eviction_policy: size_order
```

该策略同样作用于共享缓存中的重计算输入和算子重放payload。容量只覆盖缓存持有的payload，外部引用、量化元数据和已经恢复交给消费者的张量仍不构成模型总显存硬上限。

`SwapCache.put_shared()`按storage、设备、dtype、偏移、形状、步长、版本及共轭/负值标志去重，`restore_shared()`仅在首次读取时恢复张量，后续读取复用恢复结果并等待对应流上的就绪事件。不同ActStashHooks只要使用同一个缓存即可共享保存值。该接口仅用于未量化张量；重计算输入交换也通过ActStashHooks使用共享接口，算子重放继续使用原有的一次性`put/pop`接口。

去重索引使用弱引用，共享句柄由消费者持有，最后一个消费者释放后，恢复张量即可回收。恢复结果不计入缓存容量；ActStashHooks负责排除参数及不支持的张量，并通过反向节点的恢复预算限制已提交但尚未完成的消费者。保留计算图仍会保留恢复张量。

恢复预算使用公共工具`InflightQueue`，与FSDP通信限流共用队列实现。队列先查询完成事件，仅在预算不足时阻塞host等待较早消费者完成；`event.wait()`只约束设备流上的后续执行，不限制CPU继续分配内存和提交任务，因此不能直接代替此处的host同步。数据搬运及内存复用的流依赖仍使用设备侧事件等待。

H2D恢复张量的分配流由缓存掌握。ActStashHooks按反向节点和消费流登记共享句柄，在节点的post-hook中为各消费流记录完成事件，通过`SwapCache.finish_shared_consumer()`让分配流等待该事件，再释放对应引用，避免此路径依赖`record_stream`延迟回收。数据就绪事件仍用于保证各消费者读取前H2D已完成；消费完成事件则保护之后的内存复用，不逐节点阻塞CPU。生命周期跟踪不依赖容量限制，即使容量不设上限也仍然执行。异常导致post-hook未运行时，节点状态回收会在原消费流记录事件并建立相同的释放依赖。

直接返回原storage时，保存流不一定是分配流，因此保留`record_stream`保护。没有活跃反向节点的直接读取也保留该保护；其他使用方只有通过`restore_shared(register_consumer=...)`登记生命周期、在所有读取提交后报告完成事件，并保持共享句柄存活到同步依赖建立后，才能使用H2D事件管理路径。该路径可能减少内存复用的不确定性，但同步位置也会影响计算与搬运重叠，显存和吞吐收益需在目标设备上验证。

`BaseTrainer`在每次优化器更新并清空梯度后调用`FSDPTurbo.on_step_end()`，结束共享缓存的当前迭代。自定义训练循环也须在全部反向计算完成后调用一次该方法；缓存清理会失效共享句柄，保留的计算图不能跨越这个清理边界。

## 交换重计算边界输入

通过`memory.recompute_plan.swap_inputs`交换`recompute_plan.apply_modules`指定的checkpoint边界输入。配置示例见 [激活重计算](./recompute.md)。

## 适用场景

- 长序列训练（激活显存占比高）
- 大batch size场景
- 显存紧张、需进一步压缩激活显存的场景

## 注意事项

- 使用`stash`时，在所有保存张量的autograd消费者结束前，不得原地修改源张量或共享其storage的视图；即使D2H搬运已经完成，缓存仍可能返回源storage。
- 交换会引入PCIe/网络数据搬运开销，需确保计算与搬运能有效重叠，否则可能降低吞吐。
- 建议仅对激活显存占用大的模块（如decoder层）开启。
- 可与重计算、CPU Offload等其他内存优化手段组合使用。
- 使用`bigmemory`后端时，远端块跨迭代持久占用窗口：申请量约为“参与交换的key数 × 单key最大激活”，需据此配置`dram_pool.region.activation.size`；同时需开启`dram_pool.enabled=true`，且 `dram_pool.async_copy=true` 仅支持`data_op_type=DEVICE_RDMA`。
- 本地与远端后端不要在同一进程内混用：`swap_backend`是进程级选择，所有交换context共用同一个后端。
