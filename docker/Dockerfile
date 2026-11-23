# FSDPTurbo release image, adapted from MindSpeed/docker/Dockerfile.
# Supports x86_64/aarch64 and Ubuntu/openEuler CANN base images.
ARG OS=openeuler24.03
ARG BASE_IMAGE_VERSION=9.2.0
ARG NPU_TYPE=910b
ARG PYTHON_VERSION=3.12
ARG BASE_IMAGE=""

FROM ${BASE_IMAGE:-swr.cn-south-1.myhuaweicloud.com/ascendhub/cann:${BASE_IMAGE_VERSION}-${NPU_TYPE}-${OS}-py${PYTHON_VERSION}}

USER root
SHELL ["/bin/bash", "-o", "pipefail", "-c"]

ARG OS_FAMILY=openeuler
ARG PYTHON_VERSION=3.12
ARG TORCH_VERSION=2.10.0+cpu
ARG TORCH_NPU_VERSION=2.10.0.post7
ARG TORCHVISION_VERSION=0.25.0+cpu
ARG TRITON_VERSION=3.6.0
ARG TRITON_ASCEND_VERSION=3.6.0
ARG TRANSFORMERS_VERSION=5.15.0
ARG FSDPTURBO_BRANCH=v26.2.0
ARG FSDPTURBO_COMMIT=89ac6ef663e05e325d49f5bdc126fd6602269c1f
ARG INSTALL_NPU_EXTRAS=false

LABEL org.opencontainers.image.source="https://gitcode.com/Ascend/FSDPTurbo" \
      org.opencontainers.image.version="${FSDPTURBO_BRANCH}" \
      org.opencontainers.image.revision="${FSDPTURBO_COMMIT}"

COPY configure_apt_repo.sh configure_yum_repo.sh /tmp/
RUN if [ "$OS_FAMILY" = "ubuntu" ]; then \
        bash /tmp/configure_apt_repo.sh && \
        apt-get install -y --no-install-recommends \
            build-essential cmake curl git jq libnuma-dev vim wget && \
        apt-get clean && rm -rf /var/lib/apt/lists/*; \
    elif [ "$OS_FAMILY" = "openeuler" ]; then \
        bash /tmp/configure_yum_repo.sh && \
        yum install -y \
            cmake curl findutils gcc gcc-c++ git jq make numactl-devel tar vim wget which && \
        yum clean all && rm -rf /var/cache/yum; \
    else \
        echo "ERROR: Unsupported OS family: ${OS_FAMILY}"; exit 1; \
    fi && \
    rm -f /tmp/configure_apt_repo.sh /tmp/configure_yum_repo.sh

RUN case "$(uname -m)" in x86_64|aarch64) ;; *) exit 1 ;; esac && \
    python3 -c 'import sys; assert f"{sys.version_info.major}.{sys.version_info.minor}" == sys.argv[1], "Base image Python version mismatch"' "$PYTHON_VERSION" && \
    python3 -m pip install --no-cache-dir --upgrade pip packaging setuptools==80.10.2 wheel ninja

WORKDIR /
RUN git clone --depth 1 --branch "$FSDPTURBO_BRANCH" \
        https://gitcode.com/Ascend/FSDPTurbo.git /FSDPTurbo && \
    test "$(git -C /FSDPTurbo rev-parse HEAD)" = "$FSDPTURBO_COMMIT"

# Constrain all install steps so extras cannot replace the release runtime.
# Tolerate only known CANN base-image dependency findings.
RUN printf '%s\n' \
        "torch==${TORCH_VERSION}" \
        "torch_npu==${TORCH_NPU_VERSION}" \
        "torchvision==${TORCHVISION_VERSION}" \
        "triton==${TRITON_VERSION}" \
        "triton-ascend==${TRITON_ASCEND_VERSION}" \
        "transformers==${TRANSFORMERS_VERSION}" \
        > /etc/fsdpturbo-constraints.txt && \
    python3 -m pip install --no-cache-dir -c /etc/fsdpturbo-constraints.txt \
        --index-url https://download.pytorch.org/whl/cpu \
        "torch==${TORCH_VERSION}" "torchvision==${TORCHVISION_VERSION}" && \
    python3 -m pip install --no-cache-dir -c /etc/fsdpturbo-constraints.txt \
        --extra-index-url https://mirrors.huaweicloud.com/ascend/repos/pypi \
        "torch_npu==${TORCH_NPU_VERSION}" \
        "triton==${TRITON_VERSION}" "triton-ascend==${TRITON_ASCEND_VERSION}" \
        "transformers==${TRANSFORMERS_VERSION}" && \
    case "$INSTALL_NPU_EXTRAS" in \
        true) FSDPTURBO_SOURCE='/FSDPTurbo[npu]' ;; \
        false) FSDPTURBO_SOURCE='/FSDPTurbo' ;; \
        *) echo 'ERROR: INSTALL_NPU_EXTRAS must be true or false'; exit 1 ;; \
    esac && \
    python3 -m pip install --no-cache-dir -c /etc/fsdpturbo-constraints.txt \
        --extra-index-url https://mirrors.huaweicloud.com/ascend/repos/pypi \
        -e "$FSDPTURBO_SOURCE" && \
    (pip_check_status=0; \
        python3 -m pip check > /tmp/fsdpturbo-pip-check.txt 2>&1 || pip_check_status=$?; \
        cat /tmp/fsdpturbo-pip-check.txt && \
        if [ "$pip_check_status" -ne 0 ]; then \
            [ "$pip_check_status" -eq 1 ] && \
            awk '/^(msboost|mindstudio-[^[:space:]]+|cannsim|cann-ops(-[^[:space:]]+)?|dataflow|ms-service-profiler) [^[:space:]]+ (requires .+ which is not installed[.]|has requirement .+ but you have .+)$/ { known = 1; next } \
                NF { unexpected = 1 } END { exit (!known || unexpected) }' /tmp/fsdpturbo-pip-check.txt; \
        fi) && \
    rm -f /tmp/fsdpturbo-pip-check.txt && \
    python3 -c 'import json, sys; from pathlib import Path; from importlib.metadata import version; from packaging.version import Version; names = ("torch", "torch_npu", "torchvision", "triton", "triton-ascend", "transformers"); expected = dict(zip(names, sys.argv[1:7])); actual = {name: version(name) for name in names}; assert all(Version(actual[name]) == Version(want) for name, want in expected.items()), (expected, actual); Path("/etc/fsdpturbo-image.json").write_text(json.dumps({"source_ref": sys.argv[7], "source_commit": sys.argv[8], "npu_extras": sys.argv[9] == "true", "packages": actual}, indent=2) + "\n")' \
        "$TORCH_VERSION" "$TORCH_NPU_VERSION" "$TORCHVISION_VERSION" \
        "$TRITON_VERSION" "$TRITON_ASCEND_VERSION" "$TRANSFORMERS_VERSION" \
        "$FSDPTURBO_BRANCH" "$FSDPTURBO_COMMIT" "$INSTALL_NPU_EXTRAS" && \
    python3 -m pip freeze > /etc/fsdpturbo-pip-freeze.txt

COPY entrypoint.sh /usr/local/bin/fsdpturbo-entrypoint.sh
RUN chmod 755 /usr/local/bin/fsdpturbo-entrypoint.sh

WORKDIR /FSDPTurbo
ENTRYPOINT ["/usr/local/bin/fsdpturbo-entrypoint.sh"]
CMD ["/bin/bash"]
