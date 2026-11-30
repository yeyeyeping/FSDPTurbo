#!/bin/bash
# Copyright 2026 Huawei Technologies Co., Ltd.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.


# Kimi K3.1 Pro distributed training entry, matching the Kimi-K3 launcher layout.
set -eo pipefail

CANN_DIR=/usr/local/Ascend
source "$CANN_DIR/ascend-toolkit/set_env.sh"
source "$CANN_DIR/nnal/atb/set_env.sh"
export HCCL_NPU_SOCKET_PORT_RANGE="auto"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"
export PYTHONPATH="$REPO_ROOT${PYTHONPATH:+:$PYTHONPATH}"
cd "$SCRIPT_DIR"

NNODES=${NNODES:-1}
GPUS_PER_NODE=${GPUS_PER_NODE:-16}
MASTER_ADDR=${MASTER_ADDR:-127.0.0.1}
MASTER_PORT=${MASTER_PORT:-29500}
NODE_RANK=${NODE_RANK:-0}
CONFIG_FILE=${CONFIG_FILE:-"$SCRIPT_DIR/config.yaml"}
LOG_PATH=${LOG_PATH:-"$SCRIPT_DIR/logs/kimik31pro_$(date +%Y%m%d_%H%M%S).log"}
mkdir -p "$(dirname "$LOG_PATH")"
EXTRA_ARGS=()
if [[ -n "${NUM_HIDDEN_LAYERS:-}" ]]; then
    EXTRA_ARGS+=(--num-hidden-layers "$NUM_HIDDEN_LAYERS")
fi

printf 'Kimi K3.1 Pro: nodes=%s, processes/node=%s, config=%s\n' "$NNODES" "$GPUS_PER_NODE" "$CONFIG_FILE"
torchrun \
    --nnodes="$NNODES" \
    --node_rank="$NODE_RANK" \
    --nproc_per_node="$GPUS_PER_NODE" \
    --master_addr="$MASTER_ADDR" \
    --master_port="$MASTER_PORT" \
    "$SCRIPT_DIR/train.py" --config "$CONFIG_FILE" "${EXTRA_ARGS[@]}" "$@" 2>&1 | tee "$LOG_PATH"
