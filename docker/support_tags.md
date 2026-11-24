# Candidate Image Build Matrix

[English overview](https://gitcode.com/Ascend/FSDPTurbo/blob/main/docker/OVERVIEW.md) | [中文概述](https://gitcode.com/Ascend/FSDPTurbo/blob/main/docker/OVERVIEW.zh.md)

This table describes local build candidates for the default FSDPTurbo `v26.2.0` source revision. It is not a list of published image tags or completed device validation. Build the image locally with [build.sh](https://gitcode.com/Ascend/FSDPTurbo/blob/main/docker/build.sh); no public FSDPTurbo registry path is asserted here.

## CANN 9.2.0 and Python 3.12

The common tag prefix is:

```text
fsdpturbo:v26.2.0-cann9.2.0-torch_npu2.10.0.post7
```

Append the platform suffix below to that prefix. Each row defines two separate single-architecture builds, not a multi-architecture manifest.

| Product | NPU argument | Operating system | Architecture suffixes | Dockerfile |
| ------ | ------ | ------ | ------ | ------ |
| A2 | `910b` | openEuler 24.03 | `-910b-openeuler24.03-py3.12-aarch64`, `-910b-openeuler24.03-py3.12-x86_64` | [Dockerfile](https://gitcode.com/Ascend/FSDPTurbo/blob/main/docker/Dockerfile) |
| A2 | `910b` | Ubuntu 22.04 | `-910b-ubuntu22.04-py3.12-aarch64`, `-910b-ubuntu22.04-py3.12-x86_64` | [Dockerfile](https://gitcode.com/Ascend/FSDPTurbo/blob/main/docker/Dockerfile) |
| A3 | `a3` | openEuler 24.03 | `-a3-openeuler24.03-py3.12-aarch64`, `-a3-openeuler24.03-py3.12-x86_64` | [Dockerfile](https://gitcode.com/Ascend/FSDPTurbo/blob/main/docker/Dockerfile) |
| A3 | `a3` | Ubuntu 22.04 | `-a3-ubuntu22.04-py3.12-aarch64`, `-a3-ubuntu22.04-py3.12-x86_64` | [Dockerfile](https://gitcode.com/Ascend/FSDPTurbo/blob/main/docker/Dockerfile) |
| 950 | `950` | openEuler 24.03 | `-950-openeuler24.03-py3.12-aarch64`, `-950-openeuler24.03-py3.12-x86_64` | [Dockerfile](https://gitcode.com/Ascend/FSDPTurbo/blob/main/docker/Dockerfile) |
| 950 | `950` | Ubuntu 22.04 | `-950-ubuntu22.04-py3.12-aarch64`, `-950-ubuntu22.04-py3.12-x86_64` | [Dockerfile](https://gitcode.com/Ascend/FSDPTurbo/blob/main/docker/Dockerfile) |

The base image pattern is `swr.cn-south-1.myhuaweicloud.com/ascendhub/cann:9.2.0-{npu_type}-{os}-py3.12`. Confirm the base image and wheel availability for each target architecture before building. A successful build does not establish driver compatibility, NPU feature coverage, numerical accuracy, or training performance.

The `950` token is shared by the listed product family; validation on one device model does not establish coverage for every device model in that family. Record the exact hardware, driver, firmware, source commit, image digest, and test results when publishing a validated image.
