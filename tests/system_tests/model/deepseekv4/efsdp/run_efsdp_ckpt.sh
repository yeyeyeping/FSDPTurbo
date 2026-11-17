#!/usr/bin/env bash
# MoonEP efsdp=1 DCP smoke: baseline → resume, compare steps 3–6, and check
# step-1 expert grad (VMM home survived to_empty). edp=4 ep=2 efsdp=1.
#
#   bash tests/system_tests/model/deepseekv4/efsdp/run_efsdp_ckpt.sh
set -euo pipefail

EFSDP_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
FSDP_TURBO_ROOT="${FSDP_TURBO_ROOT:-$(cd "${EFSDP_DIR}/../../../../.." && pwd)}"
export FSDP_TURBO_ROOT

if [[ -n "${CANN_SET_ENV:-}" && -f "${CANN_SET_ENV}" ]]; then
  # shellcheck source=/dev/null
  source "${CANN_SET_ENV}"
elif [[ -f /usr/local/Ascend/ascend-toolkit/set_env.sh ]]; then
  # shellcheck source=/dev/null
  source /usr/local/Ascend/ascend-toolkit/set_env.sh
fi
# shellcheck source=./_cann_python_path.sh
source "${EFSDP_DIR}/_cann_python_path.sh"

if [[ -n "${MOONEP_ROOT:-}" ]]; then
  _ACTIVATE="${MOONEP_ROOT}/npu_patch/scripts/activate_env.sh"
  if [[ -f "${_ACTIVATE}" ]]; then
    # shellcheck source=/dev/null
    source "${_ACTIVATE}"
  fi
fi

export PYTHONPATH="${FSDP_TURBO_ROOT}${PYTHONPATH:+:$PYTHONPATH}"

CKPT_DCP_ROOT="${EFSDP_DIR}/output/ckpt_dcp"
EP_DISPATCHER="${EP_DISPATCHER:-moonep}"
export EP_DISPATCHER

require_moonep_patch() {
  if ! python3 -c "import npu_patch" >/dev/null 2>&1; then
    echo "SKIP: MoonEP DCP requires npu_patch (set MOONEP_ROOT and build MoonEP npu_patch)." >&2
    exit 0
  fi
}

TOKENIZER_PATH="${TOKENIZER_PATH:-${FSDP_TURBO_ROOT}/examples/deepseekv4/tokenizer}"
if [[ ! -f "${TOKENIZER_PATH}/tokenizer.json" ]]; then
  echo "SKIP: tokenizer not found at TOKENIZER_PATH=${TOKENIZER_PATH}" >&2
  exit 0
fi
export TOKENIZER_PATH

export EXPERT_PARALLEL_SIZE="${EP_SIZE:-2}"
export EXPERT_FFULLY_SHARD_PARALLEL_SIZE="${EFSDP_SIZE:-4}"
export EP_SIZE="${EXPERT_PARALLEL_SIZE}"
if [[ -n "${EDP_SIZE:-}" ]]; then
  export EXPERT_DATA_PARALLEL_SIZE="${EDP_SIZE}"
fi

NUM_NPUS_PER_NODE="${NUM_NPUS_PER_NODE:-8}"
EDP_FOR_CHECK="${EDP_SIZE:-$((NUM_NPUS_PER_NODE / (EXPERT_PARALLEL_SIZE * EXPERT_FFULLY_SHARD_PARALLEL_SIZE)))}"
EXPECTED_WORLD=$((EXPERT_PARALLEL_SIZE * EXPERT_FFULLY_SHARD_PARALLEL_SIZE * EDP_FOR_CHECK))
if [[ "${NUM_NPUS_PER_NODE}" -ne "${EXPECTED_WORLD}" ]]; then
  echo "WARN: NUM_NPUS=${NUM_NPUS_PER_NODE} != ep*efsdp*edp=${EXPECTED_WORLD}" >&2
fi

MASTER_ADDR="${MASTER_ADDR:-localhost}"
LOG_DIR="${EFSDP_DIR}/logs"
mkdir -p "${LOG_DIR}"

CKPT_OUT_SUBDIR="${CKPT_OUT_SUBDIR:-ep${EXPERT_PARALLEL_SIZE}_efs${EXPERT_FFULLY_SHARD_PARALLEL_SIZE}}"
OUT_DIR="${CKPT_DCP_ROOT}/${CKPT_OUT_SUBDIR}"
mkdir -p "${OUT_DIR}"
export CKPT_OUTPUT_DIR="${OUT_DIR}"

export MAX_STEPS="${MAX_STEPS:-6}"
export SAVE_MAX_STEPS="${SAVE_MAX_STEPS:-3}"
export CKPT_COMPARE_STEPS="${CKPT_COMPARE_STEPS:-3,4,5,6}"

run_phase() {
  local phase="$1"
  local log="${LOG_DIR}/ckpt_${phase}_${EP_DISPATCHER}_edp${EDP_FOR_CHECK}_${CKPT_OUT_SUBDIR}.log"
  echo "=== CKPT_PHASE=${phase} dispatcher=${EP_DISPATCHER} edp=${EDP_FOR_CHECK} ep=${EXPERT_PARALLEL_SIZE} efsdp=${EXPERT_FFULLY_SHARD_PARALLEL_SIZE} ==="
  echo "  log: ${log}"
  export CKPT_PHASE="${phase}"
  cd "${FSDP_TURBO_ROOT}"
  set +e
  torchrun \
    --nproc_per_node="${NUM_NPUS_PER_NODE}" \
    --nnodes=1 \
    --master_addr="${MASTER_ADDR}" \
    --master_port="${MASTER_PORT:-$((29620 + RANDOM % 1000))}" \
    tests/system_tests/model/deepseekv4/efsdp/test_deepseekv4_efsdp_ckpt.py \
    2>&1 | tee "${log}"
  local st="${PIPESTATUS[0]}"
  set -e
  return "${st}"
}

run_ckpt_smoke() {
  if [[ "${CKPT_CLEAN_DIR:-1}" == "1" ]]; then
    rm -rf "${OUT_DIR}"
    mkdir -p "${OUT_DIR}"
    export CKPT_OUTPUT_DIR="${OUT_DIR}"
  fi
  run_phase baseline || return $?
  run_phase resume || return $?

  METRIC_BASE="${OUT_DIR}/metrics_baseline.json"
  METRIC_RESUME="${OUT_DIR}/metrics_resume.json"
  if [[ ! -f "${METRIC_BASE}" || ! -f "${METRIC_RESUME}" ]]; then
    echo "FAIL: missing metrics under ${OUT_DIR}" >&2
    return 1
  fi

  python3 "${EFSDP_DIR}/compare_efsdp_ckpt.py" \
    --baseline "${METRIC_BASE}" \
    --save "${METRIC_BASE}" \
    --resume "${METRIC_RESUME}" \
    --steps "${CKPT_COMPARE_STEPS}"
}

# label subdir ep efsdp edp [dispatcher]
run_case() {
  local label="$1"
  local subdir="$2"
  local ep_size="$3"
  local efsdp_size="$4"
  local edp_size="$5"
  local dispatcher="${6:-moonep}"
  echo ""
  echo "======== DCP smoke (${dispatcher}): ${label} ========"
  export EP_DISPATCHER="${dispatcher}"
  if [[ "${dispatcher}" == "all2all" ]]; then
    export EFSDP_USE_FUSED_OPS=true
  else
    export EFSDP_USE_FUSED_OPS=false
  fi
  export CKPT_OUT_SUBDIR="${subdir}"
  export EP_SIZE="${ep_size}"
  export EFSDP_SIZE="${efsdp_size}"
  export EDP_SIZE="${edp_size}"
  export EXPERT_PARALLEL_SIZE="${ep_size}"
  export EXPERT_FFULLY_SHARD_PARALLEL_SIZE="${efsdp_size}"
  export EXPERT_DATA_PARALLEL_SIZE="${edp_size}"
  EDP_FOR_CHECK="${edp_size}"
  EXPECTED_WORLD=$((ep_size * efsdp_size * edp_size))
  OUT_DIR="${CKPT_DCP_ROOT}/${subdir}"
  mkdir -p "${OUT_DIR}"
  export CKPT_OUTPUT_DIR="${OUT_DIR}"
  run_ckpt_smoke
}

MODE="${MODE:-moonep}"
case "${MODE}" in
  all|moonep)
    require_moonep_patch
    export EP_DISPATCHER=moonep
    export EXPERT_GRAD_CHECK="${EXPERT_GRAD_CHECK:-1}"
    _moonep_subdir="${CKPT_OUT_SUBDIR:-edp4_ep2_efs1}"
    run_case "edp=4 ep=2 efsdp=1" "${_moonep_subdir}" 2 1 4 moonep
    ;;
  single)
    if [[ "${EP_DISPATCHER}" == "moonep" ]]; then
      require_moonep_patch
    fi
    if [[ "${EP_DISPATCHER}" == "all2all" ]]; then
      export EFSDP_USE_FUSED_OPS="${EFSDP_USE_FUSED_OPS:-true}"
    fi
    run_ckpt_smoke
    ;;
  *)
    echo "MODE must be moonep or single; got ${MODE}" >&2
    exit 1
    ;;
esac

echo "DCP smoke finished (logs under ${LOG_DIR}/, last OUT_DIR=${OUT_DIR})."
