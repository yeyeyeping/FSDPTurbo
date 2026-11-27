# FSDPTurbo软件安装

本文主要向用户介绍如何基于PyTorch框架快速完成FSDPTurbo（分布式训练加速库）的安装。

## 硬件配套和支持的操作系统

**表1** 产品硬件支持列表

|产品|是否支持|
|--|:-:|
|Ascend 950PR&950DT系列产品|√|
|Atlas A3训练系列产品|√|
|Atlas A3推理系列产品|x|
|Atlas A2训练系列产品|√|
|Atlas A2推理系列产品|x|
|Atlas 200I/500 A2推理产品|x|
|Atlas推理系列产品|x|
|Atlas训练系列产品|x|

> [!NOTE]
>
> 本节表格中“√”代表支持，“x”代表不支持。

- 各硬件产品对应物理机部署场景支持的操作系统请参考[兼容性查询助手](https://www.hiascend.com/hardware/compatibility)。
- 各硬件产品对应虚拟机及容器部署场景支持的操作系统请参考《CANN软件安装》的“[操作系统兼容性说明](https://www.hiascend.com/document/detail/zh/CANNCommunityEdition/latest/softwareinst/instg/instg_0101.html?OS=openEuler&InstallType=netyum)”章节。

## 安装前准备

请参见《版本说明》中的“[相关产品版本配套说明](../release_notes_fsdpturbo.md#相关产品版本配套说明)”章节，下载安装对应的软件版本。

请单击[固件与驱动](https://www.hiascend.com/hardware/firmware-drivers)，并根据引导完成固件与驱动的安装。

> [!NOTICE]
>
> 安装运行程序建议使用非root用户，且建议对安装程序的目录文件做好权限管控：文件夹权限设置为750，文件权限设置为640。可以通过设置umask控制安装后文件的权限，如设置umask为0027。
>
> 更多安全相关内容请参见《[安全声明](../SECURITYNOTE.md)》中各组件关于“文件权限控制”的说明。

## 安装FSDPTurbo

### 方式一：镜像安装

> [!NOTE]
>
> - 使用镜像前，请先确认机器型号和系统架构，并选择对应的镜像标签。
> - 最新镜像已预装CANN 9.2.0、PyTorch 2.10.0、TorchNPU 26.2.0、Triton-Ascend 3.6.0、FSDPTurbo 26.2.0及相关源码依赖。
> - 若当前环境与提供的镜像不兼容，请选择[方式二：源码安装](#方式二源码安装)。
> - 如需自定义构建镜像，请参考[Dockerfile](../../../docker/Dockerfile)和[Docker镜像构建说明](../../../docker/OVERVIEW.zh.md)。

1. 获取镜像

   最新镜像均配套[FSDPTurbo的26.2.0分支](https://gitcode.com/Ascend/FSDPTurbo/tree/26.2.0)，请按需[获取镜像](https://www.hiascend.com/developer/ascendhub/detail/e2284cdcb23647538a9ec51b8c9988c7)。

   <!-- npu="950" id1 -->
   - <term>Ascend 950PR&950DT系列产品</term>：v26.2.0-cann9.2.0-torch_npu2.10.0.post7-950-ubuntu22.04-py3.12

   - <term>Ascend 950PR&950DT系列产品</term>：v26.2.0-cann9.2.0-torch_npu2.10.0.post7-950-openeuler24.03-py3.12
   <!-- end id1 -->
   <!-- npu="A3" id2 -->
   - <term>Atlas A3训练系列产品</term>：v26.2.0-cann9.2.0-torch_npu2.10.0.post7-a3-ubuntu22.04-py3.12

   - <term>Atlas A3训练系列产品</term>：v26.2.0-cann9.2.0-torch_npu2.10.0.post7-a3-openeuler24.03-py3.12
   <!-- end id2 -->
   <!-- npu="910b" id3 -->
   - <term>Atlas A2训练系列产品</term>：v26.2.0-cann9.2.0-torch_npu2.10.0.post7-910b-ubuntu22.04-py3.12

   - <term>Atlas A2训练系列产品</term>：v26.2.0-cann9.2.0-torch_npu2.10.0.post7-910b-openeuler24.03-py3.12
   <!-- end id3 -->

   请根据机器型号选择对应的镜像标签，并将以下命令中的占位符替换为正式发布的镜像仓库地址和标签：

   ```shell
   docker pull IMAGE_REPOSITORY/fsdpturbo:IMAGE_TAG

   # 确认是否成功获取镜像
   docker image list
   ```

2. 创建容器

   以下命令以单卡训练环境为例。请将`IMAGE_NAME`、设备编号及数据挂载路径替换为实际值：

   ```shell
   docker run -it -d \
     --name fsdpturbo \
     --privileged \
     --network host \
     --ipc=host \
     --device=/dev/davinci0 \
     --device=/dev/davinci_manager \
     --device=/dev/hisi_hdc \
     --device=/dev/devmm_svm \
     -v /usr/local/Ascend/driver:/usr/local/Ascend/driver \
     -v /usr/local/dcmi:/usr/local/dcmi \
     -v /usr/local/sbin/npu-smi:/usr/local/sbin/npu-smi \
     -v /etc/ascend_install.info:/etc/ascend_install.info \
     -v /data:/data \
     IMAGE_NAME \
     bash
   ```

   > [!NOTE]
   >
   > - 当前默认驱动和固件安装在`/usr/local/Ascend`，如有差异请修改挂载路径。
   > - 请将`/data`替换为宿主机上的真实数据目录。
   > - 如需使用多个NPU，请根据实际设备编号增加`--device=/dev/davinci<X>`参数。
   > - 镜像默认工作目录为`/FSDPTurbo`，FSDPTurbo源码位于`/FSDPTurbo`。

   **表 2** 参数说明

   |参数|说明|
   |---|---|
   |`-it`|启动交互式终端。其中，`-i`保持容器标准输入打开，`-t`为容器分配伪终端。|
   |`-d`|使容器在后台运行，不阻塞当前终端。|
   |`--name`|指定容器名称。示例中为`fsdpturbo`，同一 Docker 环境中的容器名称不能重复。|
   |`--privileged`|赋予容器访问宿主机NPU设备及相关管理工具所需的权限。|
   |`--network host`|使容器使用宿主机网络栈。|
   |`--ipc=host`|使容器使用宿主机IPC命名空间，适用于需要较大共享内存或跨进程通信的训练任务。|
   |`--device`|将宿主机设备映射到容器。`/dev/davinci<X>`为NPU设备；`/dev/davinci_manager`、`/dev/hisi_hdc`和`/dev/devmm_svm`分别用于NPU管理、HDC通信和内存管理。|
   |`-v /usr/local/Ascend/driver:/usr/local/Ascend/driver`|将宿主机NPU驱动目录挂载到容器中的相同路径。|
   |`-v /usr/local/dcmi:/usr/local/dcmi`|挂载DCMI管理工具目录。|
   |`-v /usr/local/sbin/npu-smi:/usr/local/sbin/npu-smi`|挂载`npu-smi`工具。实际安装路径不同时需同步修改。|
   |`-v /etc/ascend_install.info:/etc/ascend_install.info`|挂载宿主机昇腾软件安装信息文件。|
   |`-v /data:/data`|将宿主机数据目录挂载到容器。冒号左侧路径应替换为宿主机上的真实目录。|
   |`IMAGE_NAME`|待启动的完整镜像名称及标签，可通过`docker image list`查询。|
   |`bash`|容器启动后执行的命令。示例中启动Bash终端。|

3. 加载容器并确认环境状态

   ```shell
   # 查询本地容器 ID 或名称
   docker ps -a

   # 加载容器
   docker exec -it CONTAINER_ID_OR_NAME bash

   # 确认NPU是否可以正常使用
   npu-smi info

   # 确认Python软件栈版本
   python3 -c "import torch; import torch_npu; import triton; print(torch.__version__); print(triton.__version__); print(torch.npu.is_available())"
   ```

### 方式二：源码安装

请参考如下操作获取对应源码及安装相关依赖，完成FSDPTurbo的源码安装。

1. （可选）创建虚拟环境

   建议使用Python 3.12版本，具体可参见[版本说明](../release_notes_fsdpturbo.md)。若不希望影响全局Python环境，可使用venv、conda、uv等常用虚拟环境管理工具创建独立的虚拟环境。以conda为例，可参考如下命令：

   ```bash
   conda create -n fsdpturbo python=3.12
   conda activate fsdpturbo
   ```

2. 安装CANN

   安装配套版本的NPU驱动固件、CANN软件并配置CANN环境变量，具体请参考《[CANN快速安装](https://www.hiascend.com/cann/download?versionId=783&ids=d806%2Ch0501%2Ch0601%2Ch0703)》。

   CANN软件提供进程级环境变量设置脚本，训练场景下使用NPU执行业务代码前需要调用该脚本，否则业务代码将无法执行。

   ```shell
   # 非root用户的默认安装路径
   source ${HOME}/Ascend/cann/set_env.sh
   ```

   ```shell
   # root用户默认安装路径
   source /usr/local/Ascend/cann/set_env.sh
   ```

   以上命令以CANN离线安装场景未指定安装路径为例，给出了不同用户的默认安装路径及对应的配置环境变量的命令。若用户指定安装路径或使用其他安装方式，请参考《[CANN软件安装](https://www.hiascend.com/document/detail/zh/CANNCommunityEdition/latest/softwareinst/instg/instg_0000.html)》查阅对应的配置环境变量的命令。

3. 安装PyTorch及TorchNPU

   根据引导安装配套版本的PyTorch以及TorchNPU，具体请参考《[TorchNPU快速安装](https://www.hiascend.com/developer/software/ai-frameworks/pytorch/download?versionId=175&ids=89dda9ba9de741349efa03687a487678%2C98%2C107%2C1%2C6%2C177%2C)》。

   > [!NOTE]
   >
   > - 更多TorchNPU插件版本请单击[Link](https://gitcode.com/ascend/pytorch/releases)。
   > - TorchNPU相关文档请参见《[TorchNPU使用导读](https://www.hiascend.com/document/detail/zh/Pytorch/latest/index/index.html)》。

4. 安装Triton-Ascend

   安装配套版本的Triton-Ascend，请参考[Triton-Ascend安装指南](https://triton-ascend.readthedocs.io/zh-cn/latest/installation_guide.html#id1)，获取配套版本的Triton-Ascend安装指令。可参考如下安装命令：

   ```shell
   pip install triton-ascend==3.2.2 --extra-index-url=https://mirrors.huaweicloud.com/ascend/repos/pypi
   ```

   > [!NOTE]
   >
   > Triton-Ascend 3.2.0及以下版本，Triton-Ascend和Triton不能同时存在。需先卸载社区Triton，再安装Triton-Ascend。

5. 安装torchao-ascend

   若需使用量化训练（MXFP8/W8A16/W4A16/W4A8），安装torchao及torchao-ascend日包：

   ```shell
   pip3 install torchao==0.18.0
   pip3 install --no-deps https://ascend.devcloud.huaweicloud.com/pypi/nightly/torchao-ascend/torchao_ascend-0.18.0.dev20261129160855-py3-none-any.whl
   ```

   > [!NOTE]
   >
   > - 最新日包版本号可在[nightly索引](https://ascend.devcloud.huaweicloud.com/pypi/nightly/torchao-ascend/)查询，替换后需自行验证兼容性。
   > - 日包元数据声明`torch>=2.11.0`，实际依赖的PyTorch/TorchNPU接口在PyTorch 2.10均已提供，故使用`--no-deps`安装以保持已安装的PyTorch版本不变。

6. 安装FSDPTurbo

   ```shell
   git clone https://gitcode.com/Ascend/FSDPTurbo.git
   cd FSDPTurbo
   pip3 install -e .
   ```

   基础依赖（torch、torchvision、transformers、datasets等）将随上述命令自动安装。如需使用以下扩展能力，可安装对应的可选依赖：

   ```shell
   # 安装Qwen3.8等线性注意力模型所需的固定版本依赖
   pip3 install -e ".[fla]" fla-core==0.5.2 flash-linear-attention==0.5.2
   # 安装量化训练依赖（torchao）
   pip3 install -e ".[quant]"
   # 安装NPU可选依赖（含torch_npu、torchao-ascend、triton_ascend）
   pip3 install -e ".[npu]"
   ```

   > [!NOTE]
   >
   > - `[npu]`可选依赖包含torch_npu和torchao-ascend。若已按步骤3安装配套版本的TorchNPU、按步骤5安装torchao-ascend日包，pip将跳过已满足的依赖，不会重复安装或变更版本。
   > - torchvision为自动安装的基础依赖，仅多模态（图文）训练需要：纯文本训练不使用，安装后如无需要可执行`pip uninstall torchvision`移除。
   > - 若环境中已安装PyTorch，安装torchvision时需选择与该PyTorch配套的版本（如`torch==2.10.0`对应`torchvision==0.25.0`），否则pip可能因依赖解析变更已安装的PyTorch版本。

## 本地构建Docker镜像

也可以通过[Docker镜像概述](../../../docker/OVERVIEW.zh.md)提供的构建文件，在容器内完成源码安装。该入口默认构建固定`v26.2.0`提交及其配套软件栈，包含源码和示例；模型权重与数据集通过宿主目录挂载提供。构建参数和运行方式见上述文档，候选构建矩阵不代表公开镜像已经发布。

## 验证安装

执行以下命令，确认FSDPTurbo已正确安装：

```bash
python -c "import fsdp_turbo; print(fsdp_turbo.__file__)"
```

可进一步确认NPU与TorchNPU状态：

```bash
# 确认NPU是否可以正常使用
npu-smi info
# 确认torch_npu是否可用，输出True表示正常
python -c "import torch; import torch_npu; print(torch.npu.is_available())"
```

> [!NOTE]
>
> 每个新终端执行训练任务前，需先加载CANN环境变量（参见[源码安装](#方式二源码安装)步骤2）。更多训练相关环境变量说明请参考[环境变量说明](../features/environment_variable.md)。

安装成功后，可参考[快速入门](./quick_start_fsdpturbo.md)启动第一个训练任务。
