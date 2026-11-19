#!/bin/bash
set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
NPU_TYPE="910b"
OS="openeuler24.03"
ARCH=""
BASE_IMAGE_VERSION="9.2.0"
BASE_IMAGE=""
PYTHON_VERSION="3.12"
TORCH_VERSION="2.10.0+cpu"
TORCH_NPU_VERSION="2.10.0.post7"
TORCHVISION_VERSION="0.25.0+cpu"
TRITON_VERSION="3.6.0"
TRITON_ASCEND_VERSION="3.6.0"
TRANSFORMERS_VERSION="5.15.0"
FSDPTURBO_BRANCH="v26.2.0"
FSDPTURBO_COMMIT="89ac6ef663e05e325d49f5bdc126fd6602269c1f"
INSTALL_NPU_EXTRAS=false
IMAGE_VERSION=""
IMAGE_NAME=""
NO_CACHE=false
NPU_TYPE_EXPLICIT=false
OS_EXPLICIT=false
PYTHON_VERSION_EXPLICIT=false
BASE_IMAGE_VERSION_EXPLICIT=false

show_help() {
    cat << EOF
Usage: $0 [OPTIONS]

Build the FSDPTurbo release image (adapted from MindSpeed/docker/build.sh).

Options:
    -t, --npu-type TYPE        a3, 910b, or 950 (default: 910b)
    -o, --os OS                openeuler24.03 or ubuntu22.04 (default: openeuler24.03)
    -a, --arch ARCH            aarch64 or x86_64 (default: host architecture)
    -i, --image-name NAME      Override the generated fsdpturbo image name
    -n, --no-cache             Build without cache
    --base-image-version VER   CANN version (default: 9.2.0)
    --base-image IMAGE         Full base image, passed through unchanged
    --python-version VER       Python in the base image (default: 3.12)
    --torch-version VER        PyTorch CPU wheel (default: 2.10.0+cpu)
    --torch-npu-version VER    TorchNPU wheel (default: 2.10.0.post7)
    --torchvision-version VER  torchvision CPU wheel (default: 0.25.0+cpu)
    --triton-version VER       Triton version (default: 3.6.0)
    --triton-ascend-version VER Triton-Ascend version (default: 3.6.0)
    --transformers-version VER Transformers version (default: 5.15.0)
    --fsdpturbo-branch REF     Source branch or tag (default: v26.2.0)
    --fsdpturbo-commit SHA     Expected full source commit (default: v26.2.0 commit)
    --install-npu-extras       Install the optional FSDPTurbo [npu] dependencies
    --image-version VERSION    Version in the generated image tag (default: source ref)
    -h, --help                 Show help

Examples:
    bash $0
    bash $0 -t a3 -o openeuler24.03 -a aarch64
    bash $0 -t 950 -o ubuntu22.04 -a x86_64 --install-npu-extras

Recognized CANN base tags supply chip, OS, Python and CANN defaults.
Explicit values must match a recognized base tag. For a custom base, set them explicitly.
Changing the source ref also requires its matching full commit.
Host proxy variables are forwarded by name; values are not printed.
EOF
}

while [ $# -gt 0 ]; do
    case "$1" in
        -h|--help) show_help; exit 0 ;;
        -n|--no-cache) NO_CACHE=true; shift; continue ;;
        --install-npu-extras) INSTALL_NPU_EXTRAS=true; shift; continue ;;
        -t|--npu-type|-o|--os|-a|--arch|-i|--image-name|--base-image-version|--base-image|--python-version|--torch-version|--torch-npu-version|--torchvision-version|--triton-version|--triton-ascend-version|--transformers-version|--fsdpturbo-branch|--fsdpturbo-commit|--image-version) ;;
        *) echo "ERROR: Unknown argument: $1" >&2; exit 1 ;;
    esac
    if [ $# -lt 2 ] || [ -z "$2" ] || [[ "$2" == -* ]]; then
        echo "ERROR: $1 requires a value" >&2
        exit 1
    fi
    case "$1" in
        -t|--npu-type) NPU_TYPE="$2"; NPU_TYPE_EXPLICIT=true ;;
        -o|--os) OS="$2"; OS_EXPLICIT=true ;;
        -a|--arch) ARCH="$2" ;;
        -i|--image-name) IMAGE_NAME="$2" ;;
        --base-image-version) BASE_IMAGE_VERSION="$2"; BASE_IMAGE_VERSION_EXPLICIT=true ;;
        --base-image) BASE_IMAGE="$2" ;;
        --python-version) PYTHON_VERSION="$2"; PYTHON_VERSION_EXPLICIT=true ;;
        --torch-version) TORCH_VERSION="$2" ;;
        --torch-npu-version) TORCH_NPU_VERSION="$2" ;;
        --torchvision-version) TORCHVISION_VERSION="$2" ;;
        --triton-version) TRITON_VERSION="$2" ;;
        --triton-ascend-version) TRITON_ASCEND_VERSION="$2" ;;
        --transformers-version) TRANSFORMERS_VERSION="$2" ;;
        --fsdpturbo-branch) FSDPTURBO_BRANCH="$2" ;;
        --fsdpturbo-commit) FSDPTURBO_COMMIT="$2" ;;
        --image-version) IMAGE_VERSION="$2" ;;
    esac
    shift 2
done

NPU_TYPE=$(echo "$NPU_TYPE" | tr '[:upper:]' '[:lower:]')
OS=$(echo "$OS" | tr '[:upper:]' '[:lower:]')
if [ -n "$BASE_IMAGE" ]; then
    BASE_WITHOUT_DIGEST="${BASE_IMAGE%%@*}"
    BASE_TAG="${BASE_WITHOUT_DIGEST##*:}"
    if [[ "$BASE_TAG" =~ ^(.+)-(a3|910b|950)-(openeuler24[.]03|ubuntu22[.]04)-py([0-9]+[.][0-9]+)(-devel)?$ ]]; then
        DETECTED_CANN="${BASH_REMATCH[1]}"
        DETECTED_CHIP="${BASH_REMATCH[2]}"
        DETECTED_OS="${BASH_REMATCH[3]}"
        DETECTED_PYTHON="${BASH_REMATCH[4]}"
        if { [ "$NPU_TYPE_EXPLICIT" = true ] && [ "$NPU_TYPE" != "$DETECTED_CHIP" ]; } || \
           { [ "$OS_EXPLICIT" = true ] && [ "$OS" != "$DETECTED_OS" ]; } || \
           { [ "$PYTHON_VERSION_EXPLICIT" = true ] && [ "$PYTHON_VERSION" != "$DETECTED_PYTHON" ]; } || \
           { [ "$BASE_IMAGE_VERSION_EXPLICIT" = true ] && [ "$BASE_IMAGE_VERSION" != "$DETECTED_CANN" ]; }; then
            echo "ERROR: Explicit platform/version options conflict with the base image tag" >&2
            exit 1
        fi
        BASE_IMAGE_VERSION="$DETECTED_CANN"
        NPU_TYPE="$DETECTED_CHIP"
        OS="$DETECTED_OS"
        PYTHON_VERSION="$DETECTED_PYTHON"
    fi
fi

case "$NPU_TYPE" in a3|910b|950) ;; *) echo 'ERROR: NPU type must be a3, 910b, or 950' >&2; exit 1 ;; esac
case "$OS" in
    ubuntu22.04) OS_FAMILY=ubuntu ;;
    openeuler24.03) OS_FAMILY=openeuler ;;
    *) echo 'ERROR: OS must be ubuntu22.04 or openeuler24.03' >&2; exit 1 ;;
esac
if [[ ! "$FSDPTURBO_COMMIT" =~ ^[0-9a-f]{40}$ ]]; then
    echo 'ERROR: --fsdpturbo-commit must be a full lowercase commit SHA' >&2
    exit 1
fi
ARCH=$(echo "${ARCH:-$(uname -m)}" | tr '[:upper:]' '[:lower:]')
case "$ARCH" in
    arm64|aarch64) ARCH_NAME=aarch64; TARGET_PLATFORM=linux/arm64 ;;
    amd64|x86_64) ARCH_NAME=x86_64; TARGET_PLATFORM=linux/amd64 ;;
    *) echo 'ERROR: Architecture must be aarch64 or x86_64' >&2; exit 1 ;;
esac
if [ -z "$IMAGE_NAME" ]; then
    TAG_VERSION=$(echo "${IMAGE_VERSION:-$FSDPTURBO_BRANCH}" | tr '/:' '--')
    IMAGE_NAME="fsdpturbo:${TAG_VERSION}-cann${BASE_IMAGE_VERSION}-torch_npu${TORCH_NPU_VERSION}-${NPU_TYPE}-${OS}-py${PYTHON_VERSION}-${ARCH_NAME}"
fi

BUILD_ARGS=(
    --build-arg "OS=${OS}"
    --build-arg "OS_FAMILY=${OS_FAMILY}"
    --build-arg "NPU_TYPE=${NPU_TYPE}"
    --build-arg "BASE_IMAGE_VERSION=${BASE_IMAGE_VERSION}"
    --build-arg "PYTHON_VERSION=${PYTHON_VERSION}"
    --build-arg "TORCH_VERSION=${TORCH_VERSION}"
    --build-arg "TORCH_NPU_VERSION=${TORCH_NPU_VERSION}"
    --build-arg "TORCHVISION_VERSION=${TORCHVISION_VERSION}"
    --build-arg "TRITON_VERSION=${TRITON_VERSION}"
    --build-arg "TRITON_ASCEND_VERSION=${TRITON_ASCEND_VERSION}"
    --build-arg "TRANSFORMERS_VERSION=${TRANSFORMERS_VERSION}"
    --build-arg "FSDPTURBO_BRANCH=${FSDPTURBO_BRANCH}"
    --build-arg "FSDPTURBO_COMMIT=${FSDPTURBO_COMMIT}"
    --build-arg "INSTALL_NPU_EXTRAS=${INSTALL_NPU_EXTRAS}"
)
if [ -n "$BASE_IMAGE" ]; then
    BUILD_ARGS+=(--build-arg "BASE_IMAGE=${BASE_IMAGE}")
fi
for PROXY_VAR in http_proxy https_proxy HTTP_PROXY HTTPS_PROXY NO_PROXY no_proxy; do
    if [ -n "${!PROXY_VAR:-}" ]; then
        BUILD_ARGS+=(--build-arg "$PROXY_VAR")
    fi
done
if [ "$NO_CACHE" = true ]; then
    BUILD_ARGS+=(--no-cache)
fi

echo "Image: ${IMAGE_NAME}"
echo "Platform: ${TARGET_PLATFORM}; chip: ${NPU_TYPE}; OS: ${OS}"
echo "CANN: ${BASE_IMAGE_VERSION}; Python: ${PYTHON_VERSION}"
echo "Torch: ${TORCH_VERSION}; TorchNPU: ${TORCH_NPU_VERSION}; torchvision: ${TORCHVISION_VERSION}"
echo "Triton: ${TRITON_VERSION}; Triton-Ascend: ${TRITON_ASCEND_VERSION}; Transformers: ${TRANSFORMERS_VERSION}"
echo "FSDPTurbo: ${FSDPTURBO_BRANCH}@${FSDPTURBO_COMMIT}; NPU extras: ${INSTALL_NPU_EXTRAS}"

docker build --platform "$TARGET_PLATFORM" -t "$IMAGE_NAME" \
    -f "${SCRIPT_DIR}/Dockerfile" "${BUILD_ARGS[@]}" --network=host "$SCRIPT_DIR"
