#!/bin/bash
# ============================================================
# DeepSeek-V4.1-Flash 16-node x 16-NPU (256P) Full-Model Training Launch Script
# node_rank comes from VC_TASK_INDEX injected by Volcano (0..15)
# Environment variables follow the working run_4n64p.sh (conda env / triton ascend backend / CANN custom op paths)
# ============================================================

set -eo pipefail

# The container's default python is the system python3.8 + torch 2.1.0; training must use
# the conda env (fsdpturbo310 by default, created by setup_env_py310.sh; override with CONDA_ENV)
CONDA_ENV=${CONDA_ENV:-fsdpturbo310}
export PATH=/home/miniconda3/envs/$CONDA_ENV/bin:$PATH

source /usr/local/Ascend/cann/set_env.sh
export LD_PRELOAD=/home/miniconda3/envs/$CONDA_ENV/lib/libstdc++.so.6${LD_PRELOAD:+:$LD_PRELOAD}
# npu_utils.so built by the triton ascend backend depends on libtorch_npu.so / libtorch.so
ENV_SITE=$(/home/miniconda3/envs/$CONDA_ENV/bin/python -c 'import site; print(site.getsitepackages()[0])')
export LD_LIBRARY_PATH=$ENV_SITE/torch_npu/lib:$ENV_SITE/torch/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}
export LD_LIBRARY_PATH=/usr/local/Ascend/cann-9.3.0/opp/vendors/custom_transformer/op_api/lib/:${LD_LIBRARY_PATH}
export LD_LIBRARY_PATH=/usr/local/Ascend/cann-9.3.0/opp/vendors/custom_li_transformer/op_api/lib/:${LD_LIBRARY_PATH}
export LD_LIBRARY_PATH=/usr/local/Ascend/cann-9.3.0/opp/vendors/custom_exp_transformer/op_api/lib/:${LD_LIBRARY_PATH}
export ASCEND_CUSTOM_OPP_PATH=/usr/local/Ascend/cann/opp/vendors/custom_li_transformer:/usr/local/Ascend/cann/opp/vendors/custom_exp_transformer

export HCCL_NPU_SOCKET_PORT_RANGE="auto"
export TASK_QUEUE_ENABLE=2
# The 40-layer model has a very heavy first-step lazy init and host scheduling; a single
# collective wait can exceed HCCL's default 1800s (EI0002 notify wait timeout=1836s was
# aborted in practice), so raise it to 2 hours.
export HCCL_EXEC_TIMEOUT=7200
# HCCL communication domain setup timeout (default 120s, max 600s): the setup window is
# tighter for 256 ranks than for 128 ranks (more peers, larger arrival skew), keep the 600s cap.
export HCCL_CONNECT_TIMEOUT=600
# Reduce fragmentation when HBM is nearly full
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
# With 256 processes x N workers, the Rust global thread pool in HF tokenizers sizes itself
# by CPU count and can hit the pod thread limit (ThreadPoolBuildError: Resource temporarily
# unavailable), crashing DataLoader workers; disable its internal parallelism.
export TOKENIZERS_PARALLELISM=false

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"
export PYTHONPATH="$REPO_ROOT${PYTHONPATH:+:$PYTHONPATH}"
cd "$SCRIPT_DIR"
mkdir -p ./logs

# --- Cluster Configuration ---
NNODES=${NNODES:-16}
GPUS_PER_NODE=${GPUS_PER_NODE:-16}
# 4n64p practice: the platform does not inject VC_TASK_HOSTS; the node list is in VC_WORKER_HOSTS
HOSTS="${VC_WORKER_HOSTS:-}"
MASTER_ADDR="${MASTER_ADDR:-${HOSTS%%,*}}"
MASTER_ADDR=${MASTER_ADDR:-127.0.0.1}

MASTER_PORT=${MASTER_PORT:-29500}
NODE_RANK=${NODE_RANK:-${VC_TASK_INDEX:-0}}

# --- Training Arguments ---
CONFIG_FILE=${CONFIG_FILE:-"config_A3_16n256die.yaml"}
# Log name includes the config name (without path and .yaml suffix) so logs of different sharding strategies do not mix
CONFIG_NAME=$(basename "${CONFIG_FILE%.yaml}")

echo "============================================================"
echo "DeepSeek-V4.1-Flash Multimodal Training (16n x 16p, full 384e)"
echo "  NNODES: $NNODES"
echo "  GPUS_PER_NODE: $GPUS_PER_NODE"
echo "  NODE_RANK: $NODE_RANK (VC_TASK_INDEX=$VC_TASK_INDEX)"
echo "  MASTER_ADDR: $MASTER_ADDR"
echo "  MASTER_PORT: $MASTER_PORT"
echo "  CONFIG: $CONFIG_FILE"
echo "============================================================"

torchrun \
    --nnodes=$NNODES \
    --nproc_per_node=$GPUS_PER_NODE \
    --node_rank=$NODE_RANK \
    --master_addr=$MASTER_ADDR \
    --master_port=$MASTER_PORT \
    train.py \
    --config "$CONFIG_FILE" "$@" 2>&1 | tee "./logs/dsv41_16n256p_${CONFIG_NAME}_task${NODE_RANK}_$(date +%Y%m%d_%H%M%S).log"
