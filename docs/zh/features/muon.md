# 分布式Muon优化器

Muon对二维矩阵的动量做Newton–Schulz（下文简称NS）正交化，再用得到的方向更新参数。FSDP却将矩阵和动量分散到多个rank：动量可以就地更新，NS需要的完整逻辑矩阵则必须临时重组。本文沿着一次更新的路径，说明矩阵由谁计算、数据如何往返，以及MuonSwap和HSDP分别省掉什么。

## 从参数到计算单元

普通矩阵通常以整张二维权重为计算单元；Attention的一张权重也可能拆成多个head分别做NS；融合的Expert权重则按单个Expert的二维矩阵处理。一维参数以及指定留在AdamW的权重不经过NS。

**例子**：一张含4个head的权重，如果每个head是2×4，它的NS输入是四张2×4矩阵，而不是拼在一起的一张8×4矩阵。判断是否需要通信，看的也是**每个计算单元**是否完整，而不只是整个参数是否被切分。

有专家并行（EP）时，专家参数和非专家参数分别由expert与non-expert优化器处理；它们使用不同的分片组和通信组，一步中先完成expert，再执行non-expert。下面的示例以EP=2为背景；没有EP时，只需沿相应参数的分片组理解同一流程。

## 按计算单元重组，而不是复制整张矩阵

### 行切的普通矩阵

每个rank先用本地梯度更新自己那段动量，生成有效梯度。为整张矩阵选择一个计算rank（owner）后，各rank只把对应行发送给它；owner拼成完整矩阵并做NS，再把更新方向按原行范围发回。参数仍由各rank在本地更新，完整的动量始终无需聚到owner。多张矩阵发往同一对端的行带会打包发送；计算任务在组内按预估NS工作量分配。

**例子**：6×4矩阵`W`被3个FSDP rank各存2行；假设选rank 1计算。rank 0、2送来各自的2×4有效梯度，rank 1加上本地2行，得到6×4的NS输入；输出再拆成三个2×4行带，各rank只更新自己的2行。

```mermaid
flowchart LR
  subgraph S[原FSDP布局]
    R0[rank 0 · 行0–1]
    R1[rank 1 · 行2–3]
    R2[rank 2 · 行4–5]
  end
  R0 -->|有效梯度行带| O[rank 1 · 拼成6×4]
  R1 --> O
  R2 -->|有效梯度行带| O
  O --> N[NS · 完整矩阵]
  N -->|更新行带0–1| U0[rank 0 · 更新本地参数]
  N -->|更新行带2–3| U1[rank 1 · 更新本地参数]
  N -->|更新行带4–5| U2[rank 2 · 更新本地参数]
```

图中两组箭头分别是gather和scatter的数据方向，实际通信可走P2P或AllToAll；它们只是交换布局，不会让所有rank都执行同一次NS。

### Head：边界对齐时留在本地

Attention参数按head切分时，关键是分片边界有没有穿过head。完整head留在当前rank，同形head可以合成batch做NS；被切开的head则把片段送到选定owner，重组后计算，再按原片段返回。这里的“本地”指一个完整的head，而不是整个Attention参数都在本地。

**例子**：四个2×4的head分配到两个rank。如果rank 0有head 0、1，rank 1有head 2、3，各自可直接批量计算；如果每个head的两行分别落在rank 0和rank 1，就必须逐head拼齐，不能把半个head当矩阵做NS。

```mermaid
flowchart LR
  A[边界对齐 · 每个rank有完整head] --> B[本地同形head组成batch] --> C[逐head做NS]
  D[边界穿过head · 每个rank只有片段] --> E[按head发给计算rank] --> F[拼齐 → NS → 片段返回]
```

### Expert：EP决定归属，行切决定是否通信

EP先分配Expert，expert优化器只在本地所属的Expert范围内工作，不跨EP拉取另一半。若eFSDP继续切开每个Expert的行，计算单元仍不完整：同形矩阵组成一队，在eFSDP组内按轮次轮流分派给各rank，做行带gather、NS、scatter。与non-expert的Row wave一样，一轮里每个rank组装的字节不超过`muon_p2p_wave_bytes`（单张矩阵超预算时自成一轮）；同一轮对每个peer只打包收发一次，owner把本轮所有矩阵拼成一个batch做NS。不同形状（例如`gate_up`与`down`）分开排队。若单个Expert已完整落在本地，就直接本地计算。

**例子**：EP=2，某个EP分组在本地负责5张同形Expert矩阵，eFSDP组有2个rank。第1、2轮各分给两个rank一张，第3轮只有一个rank计算，另一个空闲；每张矩阵只从该EP分组的eFSDP行片段中拼齐。

```mermaid
flowchart LR
  E[本EP分组 · 5张同形矩阵] --> Q[按形状排队]
  Q --> A[轮1 · rank 0: E0 / rank 1: E1]
  Q --> B[轮2 · rank 0: E2 / rank 1: E3]
  Q --> C[轮3 · rank 0: E4 / rank 1: 空闲]
  A --> P[每张矩阵: 行带gather → NS → scatter]
  B --> P
  C --> P
```

## MuonSwap：只让正在使用的状态占用设备内存

不启用Swap时，动量分片常驻设备；MuonSwap则将长期副本留在锁页CPU内存，按wave（一次参与处理的一组计算单元）搬到设备。Swap负责状态驻留与异步传输，Muon的动量公式、计算单元和NS路由不变。AdamW参数组有自己的状态与执行路径，不与Muon动量混为同一份缓冲。

**例子**：假设行切矩阵P、Q在同一个wave首次使用，且两段本地动量被规划进同一个flat状态组。CPU上只申请一块连续缓冲区：P的动量占前一段，Q的动量占后一段；两段是不同的状态值，不会混算。

1. **提前搬入**：wave到来前，一次H2D将整组动量（包括P和Q）搬到设备。此时只是拷贝，尚未更新动量，也没有生成有效梯度。
2. **准备wave**：使用本步P、Q各自的本地梯度，分别更新两段动量，并把各自的有效梯度写到独立的工作缓冲区。如果此刻还没轮到Q做NS，它的有效梯度仍留在设备上，供本步后续使用；无需为Q再做一次动量H2D。
3. **计算与写回并行**：动量更新后即可异步D2H整组状态；P、Q的有效梯度则分别按行带发往计算rank做NS，更新方向返回原rank后再更新参数。NS不再读取动量，D2H无需等NS完成。拷贝完成后才能释放设备侧的动量缓冲区；本步的有效梯度保留到最后一次使用。

到**下一个训练step**，梯度已经变化，仍需从CPU上的长期动量副本重新H2D，并生成新的有效梯度；不能复用上一步的结果。同一wave也可能包含多个flat状态组，届时每组分别搬运，并不是该wave的所有动量必然共用一块缓冲区。

```mermaid
flowchart LR
  C[锁页CPU · P、Q各占一段] -->|整组预取H2D| D[设备 · flat动量状态]
  D --> M[分别更新P、Q的动量]
  M -->|生成各自的有效梯度| G[独立的工作缓冲区]
  G --> N[按行带重组 / NS / 更新参数]
  M -->|整组异步D2H| C
```

图中D2H从动量更新处分叉：它不必等NS和参数更新结束。传输与计算使用不同的流，仅在状态真正被读取或缓冲需要复用时等待相应事件。

## Wave流水：用当前计算覆盖相邻通信

一个通信wave经历“准备有效梯度 → gather → NS → scatter → 本地更新”。流水不是让同一张矩阵跳过依赖，而是错开**不同wave** 的阶段：本波gather就绪后，先发下一波gather，再算本波NS；本波算NS的同时，上一波scatter可以返回。一次最多有一个gather在途。

**例子**：通信波C0、C1、C2连续执行。等C0的gather完成，发C1的gather并计算C0的NS；处理C1时可同时等待C0的scatter返回；最后等C2的scatter完成，才能写回它的原分片。MuonSwap还能提前一波H2D，动量产生有效梯度后尽早D2H。

流水能否覆盖通信，还取决于host下发是否跟得上设备。卡数增大时每卡NS量按1/W下降，而每个rank仍持有波内每个头、每个Expert的一段行。若逐段切片拷贝，host开销约与头/Expert总数成正比，不随卡数下降。因此Head、Expert wave只放同一列宽的矩阵，规划时为每波生成设备上的行索引：本地拼一次、`index_select`打包发送、`index_copy_`组batch与拆包，写回按“每个参数在本波触及的连续区域”各一项。每步host开销只与波内参数数和peer数有关。Row wave每参数只有一个矩阵，仍沿用按段收发（可直接别名动量工作区发送）。

同一head桶混有本地计算和跨rank交换时，所有head都各自完整的参数单独按本地预算分波。只要一个head跨rank，该参数就整体留在交换队列，保持波内索引区域连续。以Qwen3-30B-A3B的FSDP8布局为例，Q可形成独立本地波，K/V仍需交换；若Q只形成一个本地块，且未启用HSDP去重，现有调度会将它安排在首个gather发出后执行，不额外拆分Q来覆盖末尾scatter。

**图1：MuonSwap非专家参数的流水调度示意图**

![MuonSwap非专家参数的状态搬运、通信与计算流水](../figures/muon/muon_pipeline.png)

图1中每列是一个逻辑执行窗口，横向不按实际耗时比例绘制。预热时，C0的gather与本地L0的NS可以重叠；计算C0时先发C1的gather，再用NS C0覆盖通信；计算C1时，通信流先处理C0的scatter，再处理C2的gather，计算流在确认C0的scatter完成后更新其原分片。最后本地L1覆盖C2的scatter等待。蓝色的H2D只是提前搬运动量，只有准备对应wave时才更新动量并生成有效梯度；D2H可在动量更新后提交，不必等NS完成。

下面的时序图进一步标出必须等待的事件；它只展示通信wave，省略了上图的本地L0、L1。

```mermaid
sequenceDiagram
  participant S as 状态传输
  participant K as 计算
  participant P as 通信
  S->>K: H2D(C0)
  K->>P: 有效梯度C0，发gather(C0)
  S->>K: 提前H2D(C1)
  K->>K: 准备C1的有效梯度
  P-->>K: gather(C0) 完成
  K->>P: 发gather(C1)
  K->>K: NS(C0)
  S->>S: D2H(C0) 可并行
  K->>P: 发scatter(C0)
  P-->>K: gather(C1) 完成
  K->>K: 准备C2的有效梯度
  K->>P: 发gather(C2)
  K->>K: NS(C1)
  P-->>K: scatter(C0) 完成，更新原分片
```

non-expert优化器还可以把无需重组的本地wave放在第一波gather的等待窗口，以及最后一波scatter的等待窗口；expert优化器的形状轮次没有这类前后本地wave，首轮gather和末轮scatter仍需等待。两个子优化器各跑自己的流水，不跨优化器重叠。

## NS：在完整逻辑矩阵上选计算路径

NS在重组完成的矩阵（或完整的本地矩阵）上运行，计算时使用bf16；高矩阵先转置成“行数不大于列数”，结束后转回。若宽高比不超过1.5，直接按矩形迭代；更宽时改在短边Gram矩阵上迭代。

矩形路径的一轮可写成：

$$
G=XX^{\mathsf T},\qquad B=bG+cG^2,\qquad X_{t+1}=aX+BX.
$$

**例子**：`X`为8×8时，`G`也是8×8，直接逐轮更新`X`；`X`为4×16时，先构造4×4的Gram矩阵`R = XXᵀ`，在短边跟踪多项式并积累变换`Q`，最后用`QX`得到4×16输出。Gram路径每两步从当前`X`重算一次`R`，避免低精度误差持续累积。宽高比阈值由实现选择，Gram不是把不同矩阵混算。

```mermaid
flowchart LR
  X[完整的逻辑矩阵X] --> T[必要时转置 · 短边在行]
  T -->|8×8 · 宽高比不超过1.5| R[矩形NS · 每轮更新X]
  T -->|4×16 · 宽高比大于1.5| G[Gram NS · 在4×4上迭代]
  G --> Q[累积Q · 最后计算QX]
  R --> O[恢复原始形状]
  Q --> O
```

带已有矩阵线性组合的乘优先使用融合乘加算子。该算子位于`fsdp_turbo/ops/fused_matmul/`，对外接口为`fused_matmul`：`ascendc`实现在<term>Ascend 950PR&950DT系列产品</term>上调用`cann_ops_nn`，其他设备或算子不可用时由注册表回退到`eager`实现的常规矩阵乘与加法；也可用`ops.fused_matmul`固定实现后端。它优化的是同一条NS数据流，不改变各rank所负责的矩阵。

## HSDP：每张参数只由一个replica更新

HSDP在shard维切分参数，在replica维复制相同的分片。如果每个replica都执行优化器，同一参数的动量、重组和NS就重复了。这里按参数选择一个owner replica：只有它保存该参数的动量并完成更新；等本参数的最后一波计算和写回结束后，它把**更新后的本地参数分片**广播给其他replica的对应shard。广播不是完整矩阵，也不是动量。

**例子**：4个rank组成2个shard × 2个replica。参数`W`的行0–1在rank 0和2上相同，行2–3在rank 1和3上相同。若`W`的owner是replica 0，则rank 0、1协同完成`W`的NS并分别更新本地行；随后rank 0 → 2、rank 1 → 3各广播自己的新行。下一步两套replica的`W`一致。另一张参数可以选replica 1做owner，以分摊工作。

```mermaid
flowchart LR
  subgraph O[owner replica 0 · 计算W]
    A[rank 0 · 行0–1] --> N[重组 → NS → 切回]
    B[rank 1 · 行2–3] --> N
    N --> A1[rank 0 · 更新行0–1]
    N --> B1[rank 1 · 更新行2–3]
  end
  subgraph R[replica 1 · 不重复计算W]
    C[rank 2 · 接收行0–1]
    D[rank 3 · 接收行2–3]
  end
  A1 -->|广播参数分片| C
  B1 -->|广播参数分片| D
```

expert与non-expert各自在自己的replica维上选择owner；前者按Expert参数分配，后者按其行切或head参数的计算任务分配。无论由哪个replica计算，下一轮使用参数之前都要等对应分片广播完成。

## 实现结构与新参数类型接入

上文的流程由三部分承担。参数描述：每个参数由一个`ParamSpec`静态描述（名字、所属PyTorch参数组、布局、HSDP replica owner），`MuonParamGroup`及其子类把参数拆成`ParamUnit`（一次NS的输入矩阵），并提供本类型的NS计算与写回。规划与执行：`MuonPlanner`决定每个`ParamUnit`由哪个rank计算、放进哪一波，产出`MuonPlan`；`MuonExecution`负责动量准备、整波收发、提交计算、写回与HSDP广播。动量驻留：常驻或Swap的状态管理器按计划生命周期打平动量。`Muon.step()`只获取计划并交给`MuonExecution`执行；同一优化器实例内的`CommManager`（P2P/AllToAll收发与HSDP广播）和动量状态管理器由所有参数类型共享。

```mermaid
flowchart LR
  S[Muon.step] --> P[MuonPlanner.get_plan]
  P -->|describe → ParamUnit| G[MuonParamGroup子类]
  P --> L[MuonPlan · 有序Wave与广播slot]
  L --> E[MuonExecution.execute]
  E -->|compute · apply| G
  E -->|gather · scatter| X[ExchangeWave]
  X --> C[CommManager]
  E --> W[动量状态管理器]
  E -->|按slot顺序推进广播| C
```

`fsdp_turbo/optimizer/muon/`下各模块只负责一件事：

| 模块 | 职责 |
| --- | --- |
| `muon.py` | 优化器入口：默认选择哪些参数走Muon、按参数类型切分PyTorch参数组、组装下列模块、状态驻留与checkpoint |
| `param_group/` | 参数描述与参数类型：`base.py`定义`ParamSpec`、`ParamUnit`、`NSOptions`与`MuonParamGroup`基类，`dense.py`、`head.py`、`expert.py`为内置类型，`registry.py`负责注册与匹配 |
| `plan/` | 规划与执行：`planner.py`做组内计算owner（LPT）、切波、排序与字节预算并定义`MuonPlan`，`hsdp.py`确定HSDP replica组与replica owner，`exchange.py`定义`Wave`（波的静态布局）与整波搬运，`execution.py`按计划推进流水与广播 |
| `state/` | 动量驻留：`base.py`为按生命周期打平的动量布局与公共逻辑，`resident.py`为常驻，`swap.py`为Swap |
| `comm.py` | 集合通信原语与进程组工具 |
| `algorithm.py` | 纯数学：NS、RMS缩放、动量与参数更新，不感知参数类型；融合矩阵乘经`fsdp_turbo.ops.fused_matmul`调用 |

内置三种类型：`DenseParamGroup`以整张二维权重为一个矩阵，`HeadParamGroup`按注意力头切分并逐头做RMS缩放，`ExpertParamGroup`按本地Expert切分。三种“分组”各有边界：

| 对象 | 归属与生命周期 |
| --- | --- |
| PyTorch`optimizer.param_groups` | 保存用户和学习率调度器设置的超参数。写回时按参数所属的组读取最新的`lr`、`weight_decay`、`matched_adamw_rms`，因此同一波内的参数可以使用不同学习率。 |
| `MuonParamGroup` | 跨训练步持有采用同一Muon规则的参数的`ParamSpec`，成员可来自多个PyTorch参数组。成员或影响规划的选项变化时重建。 |
| `Wave` | 一次计划中的一个批次，只绑定一个参数类型组，并带有本rank的静态收发布局。一个参数类型组可产生多波，同一参数也可跨多波；动量只在首次使用的波更新，有效梯度保留到最后一次写回，HSDP广播在最后一次写回后才就绪。 |

计划按活跃参数集合与执行组缓存：某步出现或缺失梯度、组成员变化、或`momentum`、`nesterov`、`ns_steps`及类型声明的规划选项变化时重新规划；只调整`lr`、`weight_decay`、`matched_adamw_rms`时复用计划。已有动量和HSDP参数归属不受重新规划影响。

### 接入新参数类型

继承`MuonParamGroup`，实现下列方法后用`register_muon_param_group`注册，即可进入通用流水，无需修改`MuonPlanner`或`MuonExecution`：

- `discover(model, params, **model_options)`（可选）：在`Muon.prepare_param_groups`中、优化器构造之前，从模型里找出本类型的参数，返回`{id(param): 布局}`，布局可为`None`。内置的Expert不需要布局（返回`None`），Head返回`(num_heads, head_dim)`；默认返回空，即只靠`match`识别。第一个发现某参数的类型认领它，`prepare_param_groups`按类型切分参数组（同一原始组内按匹配顺序排列，Expert每个参数单独成组），认领结果`{id(param): (类型, 布局)}`经`discovered_by_parameter`传给`Muon`。
- `match(spec, options)`（可选）：构建时识别参数。`spec`是参数的`ParamSpec`，`spec.claimed_by`是发现它的类型、`spec.layout`是对应布局；`options`是参数所在的PyTorch参数组。默认实现为`spec.claimed_by is cls`，即认领自己发现的参数；Dense改写为所有二维矩阵。注册顺序越晚越先尝试，内置类型依次为Expert、Head、Dense。直接构造`Muon`时，Expert与Head参数需在`discovered_by_parameter`中给出，如`{id(w): (HeadParamGroup, (num_heads, head_dim))}`，否则二维参数按Dense处理、三维参数报错。
- `describe(specs)`：按成员顺序返回每个有梯度成员的`ParamUnit`列表。`ParamUnit`给出源参数、规范化矩阵中的行区间与写回区域、NS迭代次数，以及分片所在的进程组（`process_group`，可由`shard_of(spec)`得到）。`owner`留空时由规划器决定：无进程组的单元留在本地，整块落在一个rank上的单元留在该rank，其余按LPT分配。
- `compute(matrices, steps, options)`：对`[count, rows, cols]`的同形矩阵正交化并缩放；`steps`是该批的NS迭代次数（取自参数组的`ns_steps`），`options`是优化器构造时确定的`NSOptions`（`hybrid_ns`与Gram NS设置）。返回同形张量；未开启`indexed_exchange`时也可返回逐矩阵的列表。
- `effective_lr(param, options)`：用参数组的实时系数计算有效学习率；解耦权重衰减由基类`apply()`在每个写回区域上各执行一次。

动量准备、整波收发由`MuonExecution`统一完成，参数类型无需关心。类属性声明规划策略：`PLAN_OPTIONS`列出触发重建的参数组选项，`indexed_exchange`让同一列宽的波按设备行索引搬运，`split_local_params`把全部本地的参数单独分到本地波，`hsdp_small_scatter_tail`表示HSDP下是否允许“本地波在前、最小本地波收尾”的排序。

下例把带`row_block`选项的二维权重按固定行块正交化：

```python
from fsdp_turbo.optimizer.muon import MuonParamGroup, ParamUnit, register_muon_param_group
from fsdp_turbo.optimizer.muon.algorithm import zeropower_via_newtonschulz5_batched


@register_muon_param_group
class RowBlockParamGroup(MuonParamGroup):
    PLAN_OPTIONS = (*MuonParamGroup.PLAN_OPTIONS, "row_block")
    indexed_exchange = True

    @classmethod
    def match(cls, spec, options):
        return bool(options.get("row_block")) and spec.param.ndim == 2

    def describe(self, specs):
        units = []
        for spec in specs:
            group, _ = self.shard_of(spec)
            rows, cols = spec.param.shape
            block, steps = self.options(spec.param_id)["row_block"], self.options(spec.param_id)["ns_steps"]
            units.extend(
                ParamUnit(spec.param_id, block, cols, rows, steps, row0=row0, process_group=group)
                for row0 in range(0, rows, block)
            )
        return units

    def compute(self, matrices, steps, options):
        return zeropower_via_newtonschulz5_batched(
            matrices, steps, options.hybrid_ns, options.gram_ns, options.gram_reset_steps
        )

    def effective_lr(self, param, options):
        return options["lr"]
```

示例假定行数能被`row_block`整除、梯度按行切分或完整落在本地。注册只影响之后构造的优化器，已有优化器在整个生命周期内沿用构造时的类型列表；需要在创建`Muon`前完成注册，并在参数组中设置对应选项（如`row_block`）。与AdamW组合及EP/non-EP分域仍由`create_optimizer`完成。

## 配置方法

在训练配置的`optimizer.optimizers`下按名字列出优化器。每个条目的`type`选择实现，其余键原样作为该优化器构造函数的参数；顶层`lr`、`weight_decay`是各条目未设置时的默认值。参数归属在构造任何优化器之前一次性确定：

1. `routes`显式指定的参数交给对应条目；
2. 其余参数中，Muon能处理的矩阵与Expert权重交给第一个Muon条目（embedding、输出词表、一维参数和`ignore_params`命中的参数除外）；
3. 剩下的参数交给第一个非Muon条目。

随后按EP/non-EP域、再按条目顺序依次构造子优化器，组合为`MultiOptimizer`。Head/Expert布局自动识别，无需单独开关。

```yaml
optimizer:
  lr: 0.02
  weight_decay: 0.1
  optimizers:
    muon:
      type: Muon
      momentum: 0.95
      nesterov: true
      matched_adamw_rms: 0.2
      ns_steps: 5
      comm: p2p
      swap: true
      ignore_params: ["embed_tokens", "lm_head"]
    adamw:
      type: AdamW
      betas: [0.9, 0.95]
      eps: 1.0e-8
      swap: true
```

配置在加载时就按构造函数签名校验：未知参数名直接报错并给出条目名；YAML读成字符串的数字（例如`1e-8`）按参数默认值的类型转换。没有`optimizers`时沿用原有的`optimizer_type`（如`AdamW`、`AdamWSwap`）构建方式，二者不能同时设置。

### 用户自定义优化器

在`optimizers`中增加条目，`type`可以是`torch.optim`中的名称（如`SGD`）、`OptimizerFactory`注册名，或可导入的构造函数路径；再用`routes`把参数交给它。例如将LayerNorm交给自定义算法：

```yaml
optimizer:
  optimizers:
    muon: {type: Muon}
    adamw: {type: AdamW}
    norms:
      type: my_project.optimizers.create_norm_optimizer
      lr: 1.0e-3
      custom_config:
        gain: 0.25
        momentum: 0.9
  routes:
    - optimizer: norms
      patterns: ["*.input_layernorm.weight", "*.post_attention_layernorm.weight"]
```

`type`指向的构造函数可以写成下面这样（`my_project/optimizers.py`）：

```python
import torch


class ScaledMomentum(torch.optim.Optimizer):
    """velocity = momentum * velocity + gain * grad; param -= lr * velocity."""

    def __init__(self, params, *, lr: float, gain: float, momentum: float) -> None:
        super().__init__(params, {"lr": lr, "gain": gain, "momentum": momentum})

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        for group in self.param_groups:
            for param in group["params"]:
                if param.grad is None:
                    continue
                velocity = self.state[param].setdefault("velocity", torch.zeros_like(param))
                velocity.mul_(group["momentum"]).add_(param.grad, alpha=group["gain"])
                param.add_(velocity, alpha=-group["lr"])
        return loss


def create_norm_optimizer(param_groups, *, lr: float = 1e-3, custom_config: dict | None = None) -> ScaledMomentum:
    # Only options named in this signature are accepted from the YAML entry.
    options = {"gain": 1.0, "momentum": 0.9, **(custom_config or {})}
    return ScaledMomentum(param_groups, lr=lr, **options)
```

构造函数接收参数组和该条目的选项；只有签名里有`lr` / `weight_decay`时才注入顶层默认值，也只有接受`weight_decay`的优化器才会拿到decay / no-decay分组。每个子优化器拿到选项的独立副本。选项校验写在构造函数里即可。

`names`精确匹配最终模型参数全名，`patterns`按大小写敏感的完整名称glob匹配，两者取并集。不同目标争用同一参数或整条规则未命中时报错；共享参数的别名按同一个参数对象处理。用户构造函数必须返回叶子`torch.optim.Optimizer`，参数集合与分配结果一致，并支持无closure的step和`zero_grad(set_to_none=True)`。

## 参数说明

`type: Muon`与`type: AdamW`的条目在加载配置时转换为`fsdp_turbo/fsdp_turbo_config.py`中的`MuonOptimizerConfig`、`AdamWOptimizerConfig`，字段即全部可配参数、默认值与注释；写错字段名在加载时报错并列出合法字段，YAML中的字符串数值按字段类型转换。条目中`lr`、`weight_decay`不写时沿用`optimizer.lr`、`optimizer.weight_decay`。Python中也可以直接写`optimizers={"muon": MuonOptimizerConfig(momentum=0.9)}`。其他`type`（注册名、`torch.optim`名或点路径）保持字典，原样传给构造函数，仅按构造签名检查参数名。

### Muon（`type: Muon`）

- `p2p_wave_bytes`：默认`1073741824`（1 GiB），通信wave中单个owner组装的字节上限；动态显存余量更小时取余量。
- `local_wave_peak_bytes`：默认`null`，无通信wave中单个owner的字节上限；`null`时使用动态显存余量。
- `hsdp_bc_bytes`、`hsdp_bc_inflight_bytes`、`enable_hsdp`、`hsdp_replica_count`：HSDP副本广播批大小、在途上限、是否按副本切分NS、副本组数。
- `matched_adamw_rms`：Muon更新尺度系数，默认`0.2`。
- `momentum`、`nesterov`：动量系数与Nesterov开关，默认`0.95`、`true`。
- `ns_steps`：每次更新内部的NS迭代次数，默认`5`。
- `hybrid_ns`：默认`false`；开启后从第九次NS迭代切换系数，因此`ns_steps <= 8`时不发生切换。
- `gram_ns`：默认`true`；长宽比大于1.5的矩阵在短边Gram上做等价的NS迭代，结果不变、计算量更小。设为`false`时所有矩阵都走普通五次迭代。
- `gram_ns_reset_steps`：默认`2`；Gram NS每隔这么多次迭代用当前矩阵重建一次Gram，抑制bf16误差累积。必须为正整数，不小于`ns_steps`时不重建；仅在`gram_ns`开启时生效。
- `comm`：owner exchange传输方式，默认`p2p`，可选`alltoall`；不改变NS的逻辑矩阵。
- `swap`：默认`false`；开启后动量长期保存在锁页CPU内存。常驻与交换共用同一套规划、wave流水与HSDP广播，只是动量存放位置不同。
- `mem_fraction_static`：默认`0.8`，动态wave预算使用的安全比例。
- `ignore_params`：默认空列表；自动选择Muon参数时排除匹配项，交给非Muon条目。支持不区分大小写的子串或glob；显式路由到Muon的参数不受它影响。
- `num_attention_heads`、`num_key_value_heads`、`head_dim`、`hidden_size`：默认从模型配置读取，用于识别Per-Head QKV布局。

### AdamW（`type: AdamW`）

`fsdp_turbo.optimizer.AdamW`继承`torch.optim.AdamW`，构造参数与原生一致（`betas`、`eps`、`amsgrad`、`foreach`、`fused`等），状态键为原生的`exp_avg`、`exp_avg_sq`、`step`。常驻时`step()`直接调用原生实现；另增加：

- `swap`：默认`false`；开启后两份矩状态长期保存在锁页CPU内存，`step()`改走`step_with_swap()`，按批预取下一批的同时计算当前批，每批调用原生函数式`adamw`。
- `swap_batch_bytes`：默认`67108864`（64 MiB），每批两份矩状态的字节上限；实际取它与`可用显存 × mem_fraction_static / 2`的较小值。
- `mem_fraction_static`：默认`0.8`。

DTensor与普通Tensor会拆到不同参数组，避免foreach / fused内核混用。旧`optimizer_type: AdamWSwap`仍对应`fsdp_turbo.memory.swap_optimizer`中的实现，与这里的`AdamW(swap=True)`互不替代。

### Wave与HSDP（`type: Muon`）

- `p2p_wave_bytes`：默认`1073741824`（1 GiB），限制P2P/AllToAll通信wave；实际取它与动态预算的较小值，动态预算不可用时使用该值。
- `local_wave_peak_bytes`：默认`null`，无通信本地wave的估算峰值上限。依次选择显式值、动态预算、P2P上限。
- `enable_hsdp`：默认`true`，在可用replica维上执行Muon更新去重，并广播更新后的参数分片。
- `hsdp_bc_bytes`：默认`536870912`（512 MiB），HSDP单批广播上限，用于checkpoint动量广播，以及下一项未设置时的训练广播。
- `hsdp_bc_inflight_bytes`：默认`null`，仅覆盖训练广播的单批大小。
- `hsdp_replica_count`：默认`null`，使用完整replica组；较小值须整除组大小，并拆为独立更新、广播的子组。

动态预算先计算各rank的历史预留显存峰值与当前预留显存之差，再除以5；取各rank估算值中的最小值，再乘`mem_fraction_static`。基础估算会缓存。

## 优化器构建入口

```python
from fsdp_turbo.training.factories.optimizer_factory import create_optimizer

optimizer = create_optimizer(
    model,
    {"muon": {"type": "Muon", "swap": True}, "adamw": {"type": "AdamW", "swap": True}},
    routes=[],
    lr=0.02,
    weight_decay=0.1,
    ep_size=1,
)
```

独立调用不需要导入Trainer、中央训练配置或初始化ParallelState。显式`ep_size`优先于模型配置；传入`1`可禁止EP分域。只有一个子优化器且没有路由时直接返回该优化器，否则返回带路由清单的`MultiOptimizer`。新包导入不注册任何工厂项。

构建职责由两层承担：`create_optimizer`负责配置与优化器类型解析、EP启用判断，以及legacy/vocab/bigmemory路径编排；`MultiOptimizer.from_model`接收已解析的`OptimizerSpec`、规范化路由与`ep_enabled`，在模块内部完成参数收集与去重、归属分配、decay分组、EP/non-EP拆分、子优化器构建和路由清单生成。具体算法的`select_parameters`与`prepare_param_groups`仍由各优化器实现。直接组合已创建的子优化器时，继续使用`MultiOptimizer(model, children, key_names=...)`。

启用EP分域时，专家参数同时识别HSDP的`efsdp`维度与纯FSDP平铺后的`edp_efsdp`维度。`edp=1`导致mesh平铺不会把专家参数归入non-EP；例如EP=2、EFSDP=4、EDP=1时，专家Muon参数属于`ep_muon`，普通矩阵属于`non_ep_muon`，普通AdamW参数属于`non_ep_adamw`。自定义优化器仍按实际参数所属域构建，仅普通LayerNorm参数路由到`norms`时会生成`non_ep_norms`。显式`ep_size=1`仍禁止分域。修复前若checkpoint已把该拓扑下的专家参数记录在non-EP子项中，修复后路由清单会变化；这类checkpoint不能直接恢复优化器状态，可用`checkpoint.load_optim: false`重新初始化。

Checkpoint通过`prepare_checkpoint_state()`与`materialized_optimizer_state()`准备状态，无需直接操作状态管理器。

## 注意事项

- 分波预算不是优化器总显存硬上限；NS scratch、重叠通信缓冲及状态传输仍占内存，单个超大矩阵可能无法通过分波避免OOM。
- 直接构造`Muon`且未传`param_name_by_id`时，参数按其在参数组中的位置命名，保证各rank的计算owner分配一致；经`create_optimizer`构建时使用模型参数名。
- HSDP配置依赖实际replica组，EP/non-EP分别以各自拓扑为准；Muon的去重与完整矩阵通信不会自动应用于AdamW或用户算法。HSDP下动量只保存在replica owner上，checkpoint时由owner广播、保存后丢弃非owner的副本。
- 用户优化器需自行支持分配到的Tensor/DTensor布局与dtype。显式路由到Muon仍要求二维或已识别的Expert布局，一维参数不支持。
- 每个参数只属于一个子优化器，子项按EP/non-EP域、再按条目配置顺序排列；共享一次外层裁剪和scheduler，所有实际参数组需有lr。缺梯度不会改变子项成员，也不支持要求重复closure的算法。
- AdamW的bias correction按每个参数自己的step计数（原生语义），某参数某步没有梯度时其step不增加。
- Checkpoint保存路由清单并在恢复前校验，清单与条目在配置中的书写顺序无关；归属或实现类改变时恢复会被拒绝，可用`checkpoint.load_optim: false`重建优化器状态，但它不会自动重置scheduler。
- 自定义`type`会执行Python代码，仅使用可信插件与配置。Checkpoint同样只从可信训练产物恢复。
- 模型是否采用Muon由模型owner决定；优化器接入不要求修改`fsdp_turbo/models/`。示例中的短程训练用于冒烟与profiling，不代表已完成收敛、全部设备布局或断点续训验收。
