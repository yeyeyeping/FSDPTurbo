# 远端内存池（Memfabric）卸载

## 背景与动机

大模型训练中，<strong>HBM（设备显存）是最宝贵的资源</strong>，往往成为能否训练超大模型的第一瓶颈。为此，FSDPTurbo提供了基于<strong>device -> host换入换出</strong>的内存卸载机制，把部分数据（如激活值、优化器状态）临时搬到Host侧，以数据搬运带宽换取显存容量，从而支撑超出单卡HBM的显存需求，该机制即[激活值交换](./swap_activation.md)与[优化器状态交换](./swap_optimizer.md)。

然而，仅使用<strong>本地DRAM（Host内存）</strong>在部分超大模型场景下依然不足：单节点物理DRAM容量有限，节点越大、模型越大，Host侧可卸载空间越紧张。

而集群中通常还部署着<strong>单独的纯DRAM内存池</strong>（独立于训练集群节点，而非训练节点自身的Host内存），这是一类容量丰富、正处于闲置的可利用资源。通过内存池中间件把这样的远端DRAM池接入卸载路径，就相当于<strong>扩展了本地DRAM池的容量</strong>，从而：

- 允许将数据（激活值）卸载到本地DRAM。
- 允许将优化器状态等卸载到远端DRAM。
- 在此基础上支撑超大规模模型的训练，并充分利用闲置的纯DRAM池资源。

本特性通过接入<strong>Memfabric（memfabric ralloc远端内存池SDK）</strong>，把这样一个<strong>独立的纯DRAM远端内存池</strong>接入到激活值与优化器状态的卸载路径中，为二者提供了“远端DRAM池”这一新后端，并且可以和本地DRAM池卸载共存，从而从某种意义上扩展了卸载容量。

## 特性设计

### 三个卸载分支

当前代码中主要有三个卸载分支：

| 分支 | 卸载对象 | 说明 |
|---|---|---|
| <strong>激活值卸载</strong> | 激活值 / hidden_state | [激活值交换](./swap_activation.md)，`memory.swap_activation` |
| <strong>优化器卸载</strong> | 优化器状态（exp_avg等） | [优化器状态交换](./swap_optimizer.md)，`optimizer_type: AdamWSwap` |
| <strong>`fsdp_plan.cpu_offload`</strong> | 参数 + 梯度 + 优化器状态 | FSDP2原生CPU Offload |

本次引入的Memfabric远端内存池适配了<strong>前两个分支（激活值、优化器）</strong>，为二者新增`backend`参数并保留扩展性。<strong>没有</strong>适配`fsdp_plan.cpu_offload`分支。

> [!NOTE]
> <strong>为什么未适配`fsdp_plan.cpu_offload`</strong>：该分支的参数/梯度/优化器状态在<strong>计算过程中几乎不使用HBM</strong>，其计算基本都在本地DRAM上完成。远端DRAM（Memfabric）提供的是D2G/G2D数据搬运能力，并不能承载本地CPU计算，因此该分支天然无法迁移到远端内存池，故保持其原有本地DRAM路径不变。

### 新旧分配模型对比

接入Memfabric前，激活值与优化器各自维护一个<strong>独立</strong>的卸载store：激活值用pool 0、优化器用pool 1，各自按需向远端扩展自己的窗口。这种“一业务一池、按需扩展”的模型会造成大量2MB对齐碎片，且内存申请分散、复用性差。

接入后重构为<strong>“共享单池 + 窗口切分”</strong>的内存分配模型：

- 每个训练rank只创建一个共享的ralloc内存池（`pool_id = 0`），所有业务复用同一个池句柄。
- 训练前一次性<strong>预留一整块per-rank连续窗口</strong>，容积为`total_alloc_size // LOCAL_WORLD_SIZE`。
- 各业务（activation / optimizer）再从该窗口内按region布局<strong>切出各自的子窗口</strong>，由`RemoteStore`提供底层窗口原语，再由高层后端暴露给业务。

### 强封装的分层接口

新版`memfabric_adapter`在底层`RemoteStore`之上增加了<strong>面向业务的高层后端</strong>，使特性代码不再直接接触任何远端内存细节：

- `ActivationBackend`：激活值远端卸载后端。
- `OptimizerStateBackend`：优化器状态远端卸载后端。
- 二者分别由`get_activation_backend()` / `get_optimizer_backend()`从共享窗口Owner切出对应region的`RemoteStore`后构造。

这些后端<strong>自行负责全部远端细节</strong>：持久块的按key惰性分配与复用、异步拷贝的提交与stream排序、HBM端点（MR）的注册/引用计数/释放、源张量storage的存活期。特性代码只负责决定<strong>何时搬运</strong>与<strong>何时可以安全回收</strong>，不再直接操作GVA、`RemoteBlock`、`RegToken`、stream或MR注册表。相应地，`RemoteStore` / `RemoteBlock` / `RegToken`已不再是适配层的对外接口，而是仅在适配层内部使用的实现细节。

### 内存申请流程与分配逻辑

本特性的核心设计是<strong>“先占位、再内部分配”</strong>的流程，即：<strong>训练早期先把整块remote窗口预留（占位）并固定GVA基址，之后再按业务从窗口内部顺序切分（bump分配）</strong>。这一设计保证GVA地址世界可见、且各rank布局隔离、无碎片。

1. <strong>单例窗口Owner预占位（trainer初始化期）</strong>

   在`trainer.setup()`中，<strong>模型加载/优化器构建之前</strong>，先创建单例窗口Owner（`init_window_owner`）：

   ```text
   dist.barrier()
   init_window_owner(dram_pool_cfg)   # reserve单次per-rank窗口
   dist.barrier()
   ```

   其中`DramWindowPool`完成“占位”：

   - 由`DramPoolConfig.region_offsets(local_world_size)`计算各业务子窗口在窗口内的偏移`(offset, per_rank_size)`。
   - per-rank窗口大小 = `total_alloc_size // local_world_size`（并对`max_dram_size`做容量校验）。
   - <strong>只调用一次底层`RallocPool.allocate(window_size)`</strong>预留整块窗口，拿到稳定GVA基址`window_base`；
   - `ralloc.initialize`是全局集体操作，故用`barrier`保证所有rank的窗口在任一rank继续构建前都被放置到位。

   这个“先占位”步骤放在<strong>模型/优化器构建之前</strong>，是因为GVA基址必须在世界范围内先固定下来、且全局可见，后续业务才能稳定地引用。

2. <strong>按region内部分配（业务构建期）</strong>

   各业务实际运行时，通过`get_region_store(name)`从共享窗口内“切子窗口”：

   - 激活值（`fsdp_turbo.py`）：调用`get_activation_backend()`，内部`owner.get_region_store("activation")`；
   - 优化器（`factories/__init__.py`）：调用`get_optimizer_backend()`，内部`owner.get_region_store("optimizer")`。

   `get_region_store`返回一个指向子窗口`(window_base + offset, per_rank_size)`的`RemoteStore`，该store<strong>不拥有</strong>共享池（`owns_pool=False`），仅共享池Owner负责统一释放；随后由`ActivationBackend` / `OptimizerStateBackend`包装为业务后端。

3. <strong>窗口内的bump分配（运行期）</strong>

   `RemoteStore`内部是<strong>窗口模式（windowed-only）</strong>的bump分配器：

   - 必须先`set_window(base, nbytes)`指向已预留的子窗口；
   - 每次`alloc_block(nbytes)`从`_window_cursor`处顺序切分，`gva = window_base + offset + cursor`，超限直接报错；
   - 子块<strong>不再逐块2MB对齐</strong>（对齐只在窗口级allocate时发生一次），因此<strong>零碎片</strong>、绝不浪费；
   - 数据始终按<strong>块（RemoteBlock）的GVA地址</strong>定位搬运，`offload_into` / `load_into` / `load_batch_into`直接做单步D2G/G2D，<strong>零Host中转</strong>。

   上述bump分配与块句柄由高层后端在调用`alloc_block`与搬运方法时透明使用，业务代码不再直接持有`RemoteBlock`。

### 搬运执行模型：同步与异步

底层`RemoteStore`支持两种搬运模式，由`dram_pool.async_copy`（默认`true`）选择：

| 模式 | 底层调用 | 语义 |
|---|---|---|
| 同步（`async_copy: false`） | `copy_data` / `copy_data_batch` | 调用线程内完成搬运，返回即数据就绪；`batch_copy`决定多块是否聚合为一次调用 |
| 异步（`async_copy: true`） | `device_copy_batch`，入队到专用stream | 返回仅代表入队，数据就绪由后端绑定的stream/event保证；多块始终聚合为一次调用 |

异步模式的约束：

- <strong>仅支持`data_op_type: DEVICE_RDMA`</strong>。创建池时会自动追加`DEVICE_SCHEDULE`标志，并要求非零HBM元数据窗口：`max_hbm_size = 0`时自动取1GiB。
- 激活值后端在`d2h_stream` / `h2d_stream`两条专用流上执行：D2H入队前`d2h_stream.wait_stream(current_stream)`，避免读到计算流尚未产出的数据；H2D由后端`wait_event` / `wait_stream`与反向计算排序。
- 优化器后端在`swap_to_host_stream` / `swap_to_device_stream`上执行：D2H前在计算流记录更新完成事件、host流`wait_event`排序；H2D与adamw计算通过块级事件做ping-pong重叠。
- 搬运端点（HBM侧MR）的注册必须比异步拷贝活得更久。因此异步路径<strong>始终注册端点</strong>，并在调用方确认stream排空后才释放；`register_buffers`只控制同步路径是否预注册。端点与流的生命周期全部由高层后端管理，业务无需感知。

### 端点注册与token生命周期

异步模式下，每次搬运都以“注册端点 → 入队拷贝 → 排空后释放端点”为一个生命周期，且同一个HBM地址可能被多个业务、多个批次同时引用：

- 每次注册生成一个`RegToken(addr, gva, nbytes, direction, seq)`，`seq`唯一标识同一`(addr, gva)`的重复注册；
- `RallocPool`维护池级引用计数表：同一地址首次注册时调用`ralloc.register`，后续只增加token。最后一个token释放时才调用`unregister`。
- 释放时校验token是否仍属于该地址，重复释放或跨store混用会直接报错，避免把仍在使用的端点提前注销。
- 方向切换（同一storage先作G2D目标、再作D2G源）不会重复注册，只把token迁移到新方向，由新方向的释放路径负责最终释放。

以上流程完全封装在`RemoteStore`内部，业务侧只需通过高层后端的`drain_offloads()` / `drain_loads()`在各自边界触发释放；激活值与优化器各自持有<strong>独立的store和方向表</strong>，因此一方排空/释放不会误伤另一方的注册。

### 多rank并行语义

- <strong>每进程一个共享池</strong>：每个训练进程只创建一个`pool_id = 0`的池句柄，所有业务复用；远端窗口由ralloc世界统一编址，GVA全局可见。
- <strong>每rank一个独立窗口</strong>：每个训练rank预留自己的per-rank窗口，跨进程互不冲突。
- <strong>设备绑定</strong>：窗口Owner默认绑定到本进程的NPU设备id（取`LOCAL_RANK`），保证每rank的ralloc会话锚定各自设备；可用`dram_pool.device_id`显式覆盖（`0`表示自动取`LOCAL_RANK`）。
- <strong>窗口容积</strong>：per-rank窗口 = `total_alloc_size // LOCAL_WORLD_SIZE`（底层`allocate`时再向上2MB对齐），且不超过单贡献者容量`max_dram_size`；各region的per-rank子窗口 = `region.size // LOCAL_WORLD_SIZE`后<strong>向下</strong>2MB对齐，按配置顺序累加偏移。
- <strong>全局集体初始化</strong>：`ralloc.initialize`为进程内全局操作，通过模块级单例与`refcount`保证只初始化/退出一次；`barrier`保证多rank窗口放置有序。

### 代码结构

新引入的Memfabric适配代码位于`fsdp_turbo/memory/memfabric_adapter/`，按职责分层：

| 文件 | 职责 |
|---|---|
| `config.py` | `DramPoolConfig` / `DramRegionConfig`配置结构，业务region（activation/optimizer）布局、容量校验与偏移计算；<strong>不依赖memfabric导入</strong>，可独立解析 |
| `__init__.py` | `RallocPool`：对memfabric ralloc SDK的底层封装（`initialize`/`create`/`extend_remote_mem`/同步与异步copy/`mr_acquire`/`mr_release`/释放），含2MB对齐、进程级环境refcount、池级MR引用计数；并统一导出高层后端与窗口Owner |
| `remote_store.py` | `RemoteStore` / `RemoteBlock` / `RegToken`：窗口模式下的bump分配、同步或异步搬运、端点token释放；<strong>适配层内部私有</strong>，业务代码不直接引用 |
| `window_owner.py` | `DramWindowPool` + 单例`init_window_owner` / `get_window_owner`：共享单池窗口的预留与按region切分 |
| `offload.py` | `ActivationBackend` / `OptimizerStateBackend`：业务级高层后端，封装持久块、异步流排序、端点生命周期与源张量存活；工厂函数`get_activation_backend()` / `get_optimizer_backend()`负责从窗口Owner切出对应region |

<strong>分层关系</strong>：`DramPoolConfig`（配置）→ `RallocPool`（SDK封装）→ `RemoteStore`（窗口与搬运原语，适配层内部）→ `ActivationBackend` / `OptimizerStateBackend`（业务后端）→ 激活值/优化器特性代码。`DramPoolConfig.make_pool()`负责把配置映射为底层`RallocPool`句柄；`get_*_backend()`负责把窗口Owner映射为业务后端。

### 激活值与优化器的远端卸载路径

- <strong>激活值（Swap Activation）</strong>

  - 每个swap key惰性申请一个远端块（由`ActivationBackend._block_for`缓存），块在后续迭代中<strong>持久复用</strong>，不在每轮forward重新分配；
  - 块容量在首次使用时确定：后续batch使张量变大时显式报错（激活shape不应在迭代间增长）；尾批变小时复用同一块的前缀视图。
  - `offload(key, tensor)`执行D2G：异步模式下非连续/带偏移视图（如CP切分）先拷入连续staging，staging保留到D2H排空；
  - `reload(key, tensor)` / `prefetch_reload(...)`执行G2D：异步模式下非连续视图回传到连续staging，并把staging作为autograd结果返回，避免向原视图做G2D；
  - `wait_loads_ready()`让计算流等待预取G2D落地；`drain_offloads()`在激活排空后释放D2H端点，`drain_loads()`在反向结束（layer 0）统一释放H2D端点，避免与优化器step复用同一地址时发生端点冲突。

- <strong>优化器状态（Swap Optimizer）</strong>

  - 构造期按`param × state key`各申请一个持久远端块；初始零状态用一次聚合D2G写入，异步时源张量在排空后再释放。
  - `offload_states(pairs)`按块/预取子批聚合D2G，更新后同样按块用一次聚合D2G写回；
  - `load_states(pairs)`先恢复device storage，再用一次聚合G2D批量回装；
  - 异步D2H的源张量最多保留一个块的时间（下一块提交D2H前先`drain_offloads()`排空上一块）；块尾可通过`release_offload_sources()`提前释放storage、把端点释放延后，再由`drain_loads()`在安全后统一回收。
  - backward预取与本地路径共用同一套分块/子批事件调度，只是搬运目标从pinned host换成远端块；
  - 半驻留参数与0-numel分片不申请远端块。

- <strong>容量规划</strong>

  `region.activation.size` / `region.optimizer.size`需覆盖各自同时存活的远端块峰值：激活值约为“参与交换的key数 × 单key最大激活”，优化器约为“参与交换的state总字节数”。窗口耗尽时会报错并提示增大对应region，不会静默覆盖。

### 后端可扩展性

激活值与优化器两个卸载分支均以`backend`参数注入卸载后端：

- <strong>激活值</strong>：`TensorSwapManager` / `SwapTensor`中`backend=None`走原有本地pin_memory路径；`backend`为非空的高层后端（`ActivationBackend`）时，`async_d2h` / `async_h2d`直接调用后端的`offload` / `reload`，特性代码不再持有块句柄或管理端点。
- <strong>优化器</strong>：`SwapOptimizerOperate`中`backend=None`保持原有本地pin_memory；非空（`OptimizerStateBackend`）时state直接落远端块，并经由`offload_states` / `load_states`做聚合批量搬运。

`backend`参数化意味着将来新增卸载对象时，只需实现一个对应的后端类（自行管理持久块、流与端点生命周期），并在特性代码中调用它的高层方法，即可复用远端内存池，无需改动`RemoteStore` / `RallocPool`等底层适配。异步后端要求业务通过`set_streams()`把D2H/H2D流绑定到后端，并在合适的边界调用`drain_offloads()` / `drain_loads()` / `release_offload_sources()`。注意两个后端的`set_streams`参数顺序不同：`ActivationBackend.set_streams(d2h_stream, h2d_stream)`，`OptimizerStateBackend.set_streams(h2d_stream, d2h_stream)`。

## 配置方法

### 前置条件

- 已安装`memfabric_hybrid`（未安装时启用bigmemory会抛出`ImportError`）。
- Memfabric`server`与`contributor`（DRAM提供方daemon进程）已启动，`store_url` / `world_size` / `rpc_port_base`与训练配置一致。
- `data_op_type`与硬件匹配；异步模式需`DEVICE_RDMA`，并通过`nic`指定设备网卡端口。

### 配置示例

在`config.yaml`中新增`dram_pool`段，并在对应业务上开启bigmemory后端：

```yaml
dram_pool:
  enabled: true
  backend: "bigmemory"  # supported backends: bigmemory(memfabric)
  store_url: "tcp://127.0.0.1:8587" # ip:port must be consistent with the server
  world_size: 6 # Total world members (training(4) + contributor(2)); must match contributor --world
  data_op_type: "DEVICE_RDMA"  # DEVICE_RDMA(Atlas A2训练系列产品), HOST_URMA(Ascend 950PR&950DT系列产品)
  nic: "tcp://127.0.0.1:10005" # ip auto fetch, port must be consistent with the server
  max_dram_size: 214748364800  # DRAM pool size for one contributor (200GB, configurable) && single_rank_max_window
  max_hbm_size: 0  # HBM metadata window (2MB aligned); 0 auto-selects 1GiB for async DEVICE_RDMA
  total_alloc_size: 429496729600 # DRAM pool size for sum of training ranks (400GB, configurable)
  # Per-business layout inside each rank's reserved window. Absolute semantics,
  # sub-windows laid out in this order (offset accumulates). sum(region.size)
  # must be <= total_alloc_size.
  region: # Support type: activation, optimizer
    activation:
      size: 107374182400   # 100GB aggregate for the activation business
    optimizer:
      size: 322122547200   # 300GB aggregate for the optimizer business
  enable_56bits_gva: false  # false(Atlas A2训练系列产品, Atlas A3训练系列产品), true(Ascend 950PR&950DT系列产品)
  register_buffers: true  # 仅同步路径：搬运前是否预注册；异步路径始终注册
  batch_copy: true  # 同步路径多块聚合；异步路径始终批量搬运
  async_copy: true  # 异步device_copy_batch；当前仅DEVICE_RDMA可用

memory:
  swap_activation: true
  swap_backend: "bigmemory"      # 激活值卸载后端
  swap_activation_plan:
    apply_modules:
      - model.layers.{*}

optimizer:
  optimizer_type: "AdamWSwap"
  backend: "bigmemory"           # 优化器状态卸载后端
  lr: 3.0e-4
```

| 参数 | 说明 |
|---|---|
| `dram_pool.enabled` | 远端内存池总开关 |
| `dram_pool.backend` | `bigmemory`（远端ralloc）；`local`表示不使用远端池，需与`enabled=false`搭配 |
| `dram_pool.store_url` | 控制面config store地址，与Memfabric`server`及`contributor`一致 |
| `dram_pool.world_size` | 全world成员数（training + contributor），须与contributor `--world`一致；窗口容量上限，成员经dynamic world动态加入/退出 |
| `dram_pool.device_id` | 池绑定的逻辑设备号，`0`（默认）表示自动取本进程`LOCAL_RANK` |
| `dram_pool.max_dram_size` | 单个contributor提供的DRAM容量（也是单rank可预留的最大窗口），必须大于等于per-rank窗口 |
| `dram_pool.max_hbm_size` | HBM元数据窗口大小，单位字节，需2MB对齐；默认`0`表示不使用；`async_copy=true`且`data_op_type=DEVICE_RDMA`时该值会自动取1GiB |
| `dram_pool.total_alloc_size` | 所有训练rank的DRAM池总量，各rank均分为`total_alloc_size // LOCAL_WORLD_SIZE` |
| `dram_pool.region.*` | 按业务切分子窗口，key仅为`activation` / `optimizer`，`size`为世界总量；per-rank子窗口按`size // LOCAL_WORLD_SIZE`向下2MB对齐 |
| `dram_pool.data_op_type` | 数据操作类型：`HOST_RDMA` / `HOST_TCP` / `HOST_URMA` / `HOST_SHM` / `SDMA` / `DEVICE_RDMA` |
| `dram_pool.nic` | `DEVICE_RDMA`需要的设备NIC端口，`tcp://<ip>:<port>` |
| `dram_pool.enable_56bits_gva` | 大地址空间开关（总地址空间`>32TB`时置`true`）；`HOST_URMA`必须为`true` |
| `dram_pool.register_buffers` | 同步路径：搬运前是否调用ralloc register预注册本地buffer；异步路径始终注册端点 |
| `dram_pool.batch_copy` | 同步路径：多块是否用`copy_data_batch`聚合（vs逐个copy）；异步路径始终用`device_copy_batch` |
| `dram_pool.async_copy` | 是否使用异步`device_copy_batch`（默认`true`）；仅在`data_op_type=DEVICE_RDMA`时可用 |
| `memory.swap_backend` | 激活值卸载后端，`bigmemory`或`local` |
| `optimizer.backend` | 优化器状态卸载后端，`bigmemory`或`local` |

### 配置约束

- `dram_pool.enabled=true`时必须设`backend='bigmemory'`，且必须有一个业务开启bigmemory卸载；反之，池未开启时任何业务都不得请求`bigmemory`后端（否则报错）。
- `max_dram_size` / `total_alloc_size` / `max_hbm_size` / 各`region.*.size`必须<strong>2MB对齐</strong>。
- `sum(region.*.size)`必须`<= total_alloc_size`；小于时会告警，差额部分的窗口不会被业务使用。
- per-rank窗口`total_alloc_size // LOCAL_WORLD_SIZE`必须`<= max_dram_size`。
- `region`的key仅支持`activation`与`optimizer`。
- <strong>`DEVICE_RDMA`需配置`nic`</strong>；`HOST_URMA`需`enable_56bits_gva=true`。
- <strong>`async_copy=true`仅支持`data_op_type=DEVICE_RDMA`</strong>；此时`max_hbm_size=0`会自动补1GiB，并在建池时追加`DEVICE_SCHEDULE`。其它`data_op_type`请显式设`async_copy=false`。
- 必须保证Memfabric`server`/`contributor`侧的`store_url`、`world_size`、`data_op_type`、`nic`、`rpc_port_base`等与本配置一致。

## 适用场景

- 单节点本地DRAM容量不足以支撑超大模型卸载需求的场景，借助独立的纯DRAM远端内存池扩展卸载容量。
- 训练规模极大、显存（HBM）严重受限、需要同时卸载激活值与优化器状态的场景。
- 需要充分利用闲置的纯DRAM内存池资源，追求更高训练规模上限的场景。

## 注意事项

- 远端搬运（D2G/G2D）相比本地`pin_memory`引入额外的网络/内存带宽开销，需确保与计算有效重叠，否则可能降低吞吐。优先保持`async_copy=true`，让搬运与计算/反向重叠。
- 异步路径下，源张量必须活到对应stream排空；后端已通过“保留源张量 + `record_stream` + 延迟释放端点”保证安全，自定义接入时不要提前`resize_`/释放源storage。
- 远端块是<strong>持久块</strong>：激活值按swap key、优化器按`param × state key`复用，窗口在训练期间不会被归还。窗口耗尽会显式报错，需增大对应`region.*.size`或减少参与交换的模块/参数。
- `region.*.size`是<strong>世界总量</strong>，不是单rank容量；单rank实际可用子窗口是它除以`LOCAL_WORLD_SIZE`后再向下2MB对齐。
- 每rank窗口的容积受单个contributor`max_dram_size`约束，per-rank预留量不能超过它。
- 需保证Memfabric`server`/`contributor`侧的`store_url`、`world_size`、`data_op_type`、`rpc_port_base`等与本配置一致，否则`ralloc.initialize`/申请可能失败。
- 未开启bigmemory的业务分支（`backend`保持`local`）自动回退到原有本地`pin_memory`卸载路径，行为保持不变。
- 同一进程内所有业务共享一个池：不要单独关闭某个业务的store来释放池，池由`DramWindowPool`统一释放。
