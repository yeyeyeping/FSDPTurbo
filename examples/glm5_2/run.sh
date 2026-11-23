#!/bin/bash
# ============================================================
# GLM-5.2 Distributed Training Launch Script
# ============================================================

set -e

CANN_DIR=${CANN_DIR:-/usr/local/Ascend}
source $CANN_DIR/ascend-toolkit/set_env.sh
source $CANN_DIR/nnal/atb/set_env.sh

export HCCL_NPU_SOCKET_PORT_RANGE="auto"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"
export PYTHONPATH="$(cd "$SCRIPT_DIR/../.." && pwd):${PYTHONPATH:-}"

# --- Cluster Configuration ---
NNODES=${NNODES:-16}
GPUS_PER_NODE=${GPUS_PER_NODE:-8}
MASTER_ADDR=${MASTER_ADDR:-"127.0.0.1"}
MASTER_PORT=${MASTER_PORT:-6605}
NODE_RANK=${NODE_RANK:-0}

# --- Training Arguments ---
CONFIG_FILE=${CONFIG_FILE:-"config.yaml"}

LOG_DIR=${LOG_DIR:-"$SCRIPT_DIR/logs"}
LOG_PATH=${LOG_PATH:-"$LOG_DIR/glm5_2_node${NODE_RANK}_$(date +%Y%m%d_%H%M%S).log"}
mkdir -p "$LOG_DIR"

echo "============================================================"
echo "GLM-5.2 Training"
echo "  NNODES: $NNODES"
echo "  GPUS_PER_NODE: $GPUS_PER_NODE"
echo "  MASTER_ADDR: $MASTER_ADDR"
echo "  MASTER_PORT: $MASTER_PORT"
echo "  NODE_RANK: $NODE_RANK"
echo "  CONFIG: $CONFIG_FILE"
echo "============================================================"

torchrun \
    --nnodes=$NNODES \
    --node_rank=$NODE_RANK \
    --nproc_per_node=$GPUS_PER_NODE \
    --master_addr=$MASTER_ADDR \
    --master_port=$MASTER_PORT \
    train.py \
    --config "$CONFIG_FILE" 2>&1 | tee "$LOG_PATH"
