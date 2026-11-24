# FSDPTurbo Docker镜像概述

简体中文 | [English](https://gitcode.com/Ascend/FSDPTurbo/blob/main/docker/OVERVIEW.md)

## FSDPTurbo

FSDPTurbo是基于PyTorch FSDP2构建的大模型分布式训练加速库，可直接对接Hugging Face Transformers模型，并提供多维并行、显存优化和量化加速能力。镜像预装FSDPTurbo及配套软件，便于用户在华为昇腾设备上开展大模型预训练和微调。

## 快速参考

| 项目 | 说明 |
| ------ | ------ |
| 镜像名称 | `fsdpturbo` |
| 源码仓库 | [Ascend/FSDPTurbo](https://gitcode.com/Ascend/FSDPTurbo) |
| Dockerfile路径 | [docker/Dockerfile](https://gitcode.com/Ascend/FSDPTurbo/blob/main/docker/Dockerfile) |
| 默认场景 | FSDPTurbo训练与开发 |
| 基础镜像 | `swr.cn-south-1.myhuaweicloud.com/ascendhub/cann:9.2.0-910b-openeuler24.03-py3.12` |
| 默认工作目录 | `/FSDPTurbo` |
| 默认源码 | `v26.2.0`，校验提交为`89ac6ef663e05e325d49f5bdc126fd6602269c1f` |

镜像从指定版本安装FSDPTurbo，并保留源码和示例。模型权重、数据集和训练输出通过宿主机目录挂载提供。默认FSDPTurbo镜像不要求安装MindSpeed Core、Megatron-LM、MegatronAdaptor或TransformerEngineNPU。

本目录提供本地构建流程。[候选构建矩阵](https://gitcode.com/Ascend/FSDPTurbo/blob/main/docker/support_tags.md)不表示公开镜像已经发布或NPU验证已经完成。已有`ci/`镜像用于另一种流程：仅提供依赖环境，运行时挂载源码。

## 默认软件版本

| 组件 | 版本 |
| ------ | ------ |
| FSDPTurbo源码 | `v26.2.0`，提交`89ac6ef663e05e325d49f5bdc126fd6602269c1f` |
| CANN | `9.2.0` |
| Python | `3.12` |
| PyTorch | `2.10.0+cpu` |
| TorchNPU | `2.10.0.post7` |
| torchvision | `0.25.0+cpu` |
| Triton / Triton-Ascend | `3.6.0` / `3.6.0` |
| Transformers | `5.15.0` |

PyTorch使用CPU wheel，并通过TorchNPU在NPU上执行。FSDPTurbo的Python包版本为`0.1.0`；产品版本通过源码tag和提交标识。软件配套信息参见[26.2.0版本说明](https://gitcode.com/Ascend/FSDPTurbo/blob/v26.2.0/docs/zh/release_notes_fsdpturbo.md)。

构建通过`/etc/fsdpturbo-constraints.txt`约束表中的运行时依赖。`/etc/fsdpturbo-image.json`记录源码ref、校验后的提交、可选依赖开关及运行时版本；`/etc/fsdpturbo-pip-freeze.txt`记录实际解析的Python依赖。其他依赖可能在后续重建时变化，每次发布应保留实际镜像digest及这些记录。

默认不安装包含`fla-core`和`flash-linear-attention`的`[npu]`可选依赖。所选模型需要这些依赖时，通过`--install-npu-extras`启用。该选项不包含所有可选算子：Kimi KCP、W4A8等路径还需要按所选特性与硬件核对相应依赖。

## 镜像tag字段

默认tag包含目标架构：

```text
{image_version}-cann{cann_version}-torch_npu{torch_npu_version}-{npu_type}-{os}-py{python_version}-{arch}
```

示例：

```text
fsdpturbo:v26.2.0-cann9.2.0-torch_npu2.10.0.post7-910b-openeuler24.03-py3.12-aarch64
```

## 构建参数

在仓库根目录执行`bash docker/build.sh --help`查看构建入口。

| 参数 | 说明 | 默认值 |
| ------ | ------ | ------ |
| `-t, --npu-type` | NPU镜像参数：`a3`、`910b`或`950` | `910b` |
| `-o, --os` | `openeuler24.03`或`ubuntu22.04` | `openeuler24.03` |
| `-a, --arch` | 目标CPU架构：`aarch64`或`x86_64` | 宿主机架构 |
| `-i, --image-name` | 完整输出镜像名称和tag | 根据版本与平台生成 |
| `-n, --no-cache` | 禁用Docker构建缓存 | 不启用 |
| `--base-image-version` | CANN基础镜像版本 | `9.2.0` |
| `--base-image` | 完整基础镜像引用，优先于自动生成的引用 | 空 |
| `--python-version` | 基础镜像tag中的Python版本 | `3.12` |
| `--torch-version` | PyTorch版本 | `2.10.0+cpu` |
| `--torch-npu-version` | TorchNPU wheel版本 | `2.10.0.post7` |
| `--torchvision-version` | torchvision版本 | `0.25.0+cpu` |
| `--triton-version` | Triton版本 | `3.6.0` |
| `--triton-ascend-version` | Triton-Ascend版本 | `3.6.0` |
| `--transformers-version` | Transformers版本 | `5.15.0` |
| `--fsdpturbo-branch` | 获取源码使用的分支或tag | `v26.2.0` |
| `--fsdpturbo-commit` | 预期完整源码提交 | `89ac6ef663e05e325d49f5bdc126fd6602269c1f` |
| `--image-version` | 自动生成tag时使用的产品版本字段 | 源码ref，初始为`v26.2.0` |
| `--install-npu-extras` | 安装FSDPTurbo的`[npu]`可选依赖 | 不启用 |

脚本从可识别的CANN基础镜像tag获取芯片、操作系统、Python和CANN默认值；显式指定的参数必须与该tag一致。使用自定义基础镜像时，需要提供匹配的平台与版本参数。宿主机代理变量按名称转发给Docker。

修改源码分支时，需要同时指定匹配的完整提交和合适的镜像版本。仅修改镜像tag中的版本字段不会改变源码。自定义软件组合和基础镜像需要单独验证兼容性。

## 快速开始

### 本地构建

使用能够访问CANN镜像仓库、源码仓库和Python wheel源的Linux Docker构建环境。优先选择与目标CPU架构相同的构建机。指定`--arch`不会提供NPU设备，也不能替代目标设备验证。

在仓库根目录执行：

```bash
bash docker/build.sh
```

构建A3的openEuler、aarch64镜像：

```bash
bash docker/build.sh -t a3 -o openeuler24.03 -a aarch64
```

指定完整基础镜像引用：

```bash
bash docker/build.sh \
  --arch aarch64 \
  --base-image swr.cn-south-1.myhuaweicloud.com/ascendhub/cann:9.2.0-910b-openeuler24.03-py3.12
```

启用可选线性注意力依赖：

```bash
bash docker/build.sh --install-npu-extras --image-version v26.2.0-npu-extras
```

### 运行本地镜像

先在宿主机安装配套的驱动和固件。将数据、权重和输出目录替换为已存在的绝对路径，并使用构建输出的镜像名。以下示例映射8个逻辑NPU设备，设备路径和挂载内容需根据实际宿主机及驱动调整。

```bash
FSDPTURBO_IMAGE=fsdpturbo:v26.2.0-cann9.2.0-torch_npu2.10.0.post7-910b-openeuler24.03-py3.12-aarch64

docker run -it \
  --name fsdpturbo \
  --network host \
  --ipc=host \
  --device=/dev/davinci0 \
  --device=/dev/davinci1 \
  --device=/dev/davinci2 \
  --device=/dev/davinci3 \
  --device=/dev/davinci4 \
  --device=/dev/davinci5 \
  --device=/dev/davinci6 \
  --device=/dev/davinci7 \
  --device=/dev/davinci_manager \
  --device=/dev/devmm_svm \
  --device=/dev/hisi_hdc \
  -v /usr/local/Ascend/driver:/usr/local/Ascend/driver:ro \
  -v /usr/local/dcmi:/usr/local/dcmi:ro \
  -v /usr/local/bin/npu-smi:/usr/local/bin/npu-smi:ro \
  -v /etc/ascend_install.info:/etc/ascend_install.info:ro \
  -v /absolute/path/to/data:/data:ro \
  -v /absolute/path/to/weights:/weights:ro \
  -v /absolute/path/to/output:/output \
  "$FSDPTURBO_IMAGE" /bin/bash
```

入口脚本在执行指定命令前加载CANN环境，兼容`/usr/local/Ascend/cann/set_env.sh`与旧版`/usr/local/Ascend/ascend-toolkit/set_env.sh`路径。镜像已经包含`/FSDPTurbo`，将其他目录挂载到此处会替换容器可见的已安装源码。

### 进入运行中的容器

`docker exec`不会执行镜像入口脚本。进入Shell后，在执行NPU命令前显式加载环境：

```bash
docker exec -it fsdpturbo /bin/bash
```

在新打开的容器Shell中执行：

```bash
if [ -f /usr/local/Ascend/cann/set_env.sh ]; then
  source /usr/local/Ascend/cann/set_env.sh
else
  source /usr/local/Ascend/ascend-toolkit/set_env.sh
fi
```

在容器内检查源码和完整API导入：

```bash
cd /FSDPTurbo
git rev-parse HEAD
cat /etc/fsdpturbo-image.json
python -m pip check
python -c "from fsdp_turbo.fsdp_turbo import FSDPTurbo; from fsdp_turbo.fsdp_turbo_config import FSDPTurboConfig"
npu-smi info
```

这些检查仅确认安装状态与宿主设备可见性。发布前还需要在各目标平台验证实际NPU执行、HCCL、所选模型训练及checkpoint保存恢复。测试入口参见[默认源码版本的测试说明](https://gitcode.com/Ascend/FSDPTurbo/blob/v26.2.0/tests/README.md)。

## 兼容性说明

- 默认镜像使用`v26.2.0`配套软件栈。在`main`分支执行这些Docker构建文件，不会自动选用`main`分支的训练代码。
- 产品文档要求所列模型示例的单NPU内存至少为64GB。部分完整示例使用16个设备，8设备减层冒烟不能等同于这些完整示例的验证。详见[26.2.0模型列表](https://gitcode.com/Ascend/FSDPTurbo/blob/v26.2.0/docs/zh/models/supported_models.md)。
- 低精度格式与可选算子取决于硬件和已安装的算子栈。不支持的特性、跳过的测试与验证通过项需要分别记录。
- 基础镜像提供用户态CANN软件，宿主机提供配套驱动和固件。不要用不匹配的宿主Toolkit目录覆盖容器内的CANN目录。

## 许可证与运行权限

FSDPTurbo许可证见[LICENSE](https://gitcode.com/Ascend/FSDPTurbo/blob/main/LICENSE)。分发镜像时，应保留基础镜像及各依赖的许可证声明。

镜像沿用现有构建模板，默认以`root`运行。生产部署建议配置非root用户，并授予所分配NPU设备的访问权限以及输出、缓存目录的写权限。按部署要求设置设备访问范围和CPU、内存限制。详见[安全声明](https://gitcode.com/Ascend/FSDPTurbo/blob/main/docs/zh/SECURITYNOTE.md)。
