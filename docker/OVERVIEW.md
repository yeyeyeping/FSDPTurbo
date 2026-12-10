# FSDPTurbo Docker Image Overview

[简体中文](https://gitcode.com/Ascend/FSDPTurbo/blob/main/docker/OVERVIEW.zh.md) | English

## FSDPTurbo

FSDPTurbo is a distributed training acceleration library built on PyTorch FSDP2. It integrates directly with Hugging Face Transformers models and supports multidimensional parallelism, memory optimization, and quantization-based acceleration. The image includes FSDPTurbo and its software dependencies for pretraining and fine-tuning large models on Huawei Atlas devices.

## Quick Reference

| Name | Description                                                                        |
| ------ |------------------------------------------------------------------------------------|
| Image name | `fsdpturbo`                                                                        |
| Source repository | [Ascend/FSDPTurbo](https://gitcode.com/Ascend/FSDPTurbo)                           |
| Dockerfile path | [docker/Dockerfile](https://gitcode.com/Ascend/FSDPTurbo/blob/main/docker/Dockerfile)  |
| Default scenario | FSDPTurbo training and development                                                 |
| Base image | `swr.cn-south-1.myhuaweicloud.com/ascendhub/cann:9.2.0-910b-openeuler24.03-py3.12` |
| Default working directory | `/FSDPTurbo`                                                                       |
| Default source | `v26.2.0`, verified against commit `89ac6ef663e05e325d49f5bdc126fd6602269c1f`      |

This image installs FSDPTurbo from the selected source revision and retains its source and examples. Model weights, datasets, and training outputs are supplied through host mounts. MindSpeed Core, Megatron-LM, MegatronAdaptor, and TransformerEngineNPU are not required by the default FSDPTurbo image.

The files in this directory provide a local build workflow. The [candidate build matrix](https://gitcode.com/Ascend/FSDPTurbo/blob/main/docker/support_tags.md) does not announce publicly available images or completed NPU validation. The existing `ci/` image serves a different workflow: it provides dependencies and expects the source to be mounted at runtime.

## Default Software Versions

| Component | Version |
| ------ | ------ |
| FSDPTurbo source | `v26.2.0` at `89ac6ef663e05e325d49f5bdc126fd6602269c1f` |
| CANN | `9.2.0` |
| Python | `3.12` |
| PyTorch | `2.10.0+cpu` |
| TorchNPU | `2.10.0.post7` |
| torchvision | `0.25.0+cpu` |
| Triton / Triton-Ascend | `3.6.0` / `3.6.0` |
| Transformers | `5.15.0` |

The CPU PyTorch wheel is used with TorchNPU for NPU execution. FSDPTurbo's Python package version is `0.1.0`; the product release is identified by the source tag and commit. See the [26.2.0 release notes](https://gitcode.com/Ascend/FSDPTurbo/blob/v26.2.0/docs/zh/release_notes_fsdpturbo.md) for the matching software stack.

The build constrains the listed runtime packages in `/etc/fsdpturbo-constraints.txt`. `/etc/fsdpturbo-image.json` records the source ref, verified commit, extras selection, and runtime versions; `/etc/fsdpturbo-pip-freeze.txt` records the resolved Python dependencies. Other dependencies can change on a later rebuild; retain the built image digest and these records for each release.

The optional `[npu]` extra, including `fla-core` and `flash-linear-attention`, is not installed by default. Enable `--install-npu-extras` when the selected model requires these dependencies. This extra does not by itself provide every optional operator: Kimi KCP and W4A8 paths have additional dependencies that must be checked for the selected feature and hardware.

## Image Tag Fields

The default tag includes the target architecture:

```text
{image_version}-cann{cann_version}-torch_npu{torch_npu_version}-{npu_type}-{os}-py{python_version}-{arch}
```

For example:

```text
fsdpturbo:v26.2.0-cann9.2.0-torch_npu2.10.0.post7-910b-openeuler24.03-py3.12-aarch64
```

## Build Parameters

Run `bash docker/build.sh --help` from the repository root to view the build interface.

| Parameter | Description | Default                                           |
| ------ | ------ |---------------------------------------------------|
| `-t, --npu-type` | NPU image token: `a3`, `910b`, or `950` | `910b`                                            |
| `-o, --os` | `openeuler24.03` or `ubuntu22.04` | `openeuler24.03`                                  |
| `-a, --arch` | Target CPU architecture: `aarch64` or `x86_64` | Host architecture                                 |
| `-i, --image-name` | Complete output image name and tag | Generated from the selected versions and platform |
| `-n, --no-cache` | Disable the Docker build cache | Disabled                                          |
| `--base-image-version` | CANN base image version | `9.2.0`                                           |
| `--base-image` | Complete base image reference, taking precedence over the generated reference | Empty                                             |
| `--python-version` | Python version in the base image tag | `3.12`                                            |
| `--torch-version` | PyTorch version | `2.10.0+cpu`                                      |
| `--torch-npu-version` | TorchNPU wheel version | `2.10.0.post7`                                    |
| `--torchvision-version` | torchvision version | `0.25.0+cpu`                                      |
| `--triton-version` | Triton version | `3.6.0`                                           |
| `--triton-ascend-version` | Triton-Ascend version | `3.6.0`                                           |
| `--transformers-version` | Transformers version | `5.15.0`                                          |
| `--fsdpturbo-branch` | Source branch or tag to fetch | `v26.2.0`                                         |
| `--fsdpturbo-commit` | Expected full source commit | `89ac6ef663e05e325d49f5bdc126fd6602269c1f`        |
| `--image-version` | Product version field in the generated image tag | Source ref, initially `v26.2.0`                   |
| `--install-npu-extras` | Install the optional FSDPTurbo `[npu]` extra | Disabled                                          |

A recognized CANN base image tag supplies the chip, OS, Python, and CANN defaults; explicitly supplied values must agree with that tag. For a custom base image, supply matching platform and version arguments. Host proxy variables are forwarded to Docker by name.

Changing the source branch requires a matching full commit and an appropriate image version. Changing an image tag field alone does not change the source revision. Custom software stacks and base images require separate compatibility validation.

## Quick Start

### Build Locally

Use a Linux Docker build environment with access to the CANN registry, source repository, and Python wheel indexes. Prefer a builder with the same CPU architecture as the target. Selecting `--arch` does not provide NPU hardware or replace native device validation.

From the repository root:

```bash
bash docker/build.sh
```

Build an A3 image for openEuler and aarch64:

```bash
bash docker/build.sh -t a3 -o openeuler24.03
```

Select a complete base image reference:

```bash
bash docker/build.sh \
  --base-image swr.cn-south-1.myhuaweicloud.com/ascendhub/cann:9.2.0-910b-openeuler24.03-py3.12
```

Build with the optional linear attention dependencies:

```bash
bash docker/build.sh v26.2.0-npu-extras
```

### Run the Local Image

Install a compatible driver and firmware on the host first. Replace the data, weights, and output paths with existing absolute host paths, and use the image name printed by the build. The following example exposes eight logical NPU devices; adjust device paths and mounts for the actual host and driver.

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

The entrypoint loads the CANN environment before executing the requested command. It supports `/usr/local/Ascend/cann/set_env.sh` and the older `/usr/local/Ascend/ascend-toolkit/set_env.sh` location. The image already contains `/FSDPTurbo`; mounting another directory there replaces the installed source visible to the container.

### Enter a Running Container

`docker exec` does not invoke the image entrypoint. Open a shell and load the environment explicitly before running NPU commands:

```bash
docker exec -it fsdpturbo /bin/bash
```

Inside the new container shell, run:

```bash
if [ -f /usr/local/Ascend/cann/set_env.sh ]; then
  source /usr/local/Ascend/cann/set_env.sh
else
  source /usr/local/Ascend/ascend-toolkit/set_env.sh
fi
```

Inside the container, check the installed source and full API imports:

```bash
cd /FSDPTurbo
git rev-parse HEAD
cat /etc/fsdpturbo-image.json
python -m pip check
python -c "from fsdp_turbo.fsdp_turbo import FSDPTurbo; from fsdp_turbo.fsdp_turbo_config import FSDPTurboConfig"
npu-smi info
```

These checks establish installation and host device visibility only. Validate actual NPU execution, HCCL, selected model training, and checkpoint save/restore on each target platform before release. See the [tests at the default source revision](https://gitcode.com/Ascend/FSDPTurbo/blob/v26.2.0/tests/README.md) for the test entry points.

## Compatibility Notes

- The default image follows the `v26.2.0` stack. Building these Docker files from `main` does not automatically select the `main` training code.
- Product documentation specifies at least 64GB of device memory per NPU for the listed model examples. Some full examples use 16 devices; an eight-device reduced-layer smoke test is not equivalent to validating those full examples. See the [26.2.0 model list](https://gitcode.com/Ascend/FSDPTurbo/blob/v26.2.0/docs/zh/models/supported_models.md).
- Low-precision formats and optional kernels depend on hardware and the installed operator stack. Record unsupported features and skipped tests separately from successful validation.
- The base image contains user-space CANN software; the host provides compatible drivers and firmware. Avoid replacing the container's CANN directory with an unrelated host toolkit.

## License and Runtime Permissions

FSDPTurbo's license is available in [LICENSE](https://gitcode.com/Ascend/FSDPTurbo/blob/main/LICENSE). Preserve the license notices for the base image and all included dependencies when distributing an image.

The image runs as `root` by default, following the existing build template. For production use, configure a non-root user with access to the assigned NPU devices and writable output/cache directories. Adjust device access and CPU/memory limits to the deployment requirements. See the [security statement](https://gitcode.com/Ascend/FSDPTurbo/blob/main/docs/en/SECURITYNOTE.md).
