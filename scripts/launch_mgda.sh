#!/usr/bin/env bash
# Launch the MGDA baseline with torchrun. Run once per node.
#
# Usage:
#   bash scripts/launch_mgda.sh [config_name]            (default: mgda_5reward_16gpu)
#
# Environment (defaults in brackets):
#   NNODES [1]  NPROC_PER_NODE [number of visible GPUs]  NODE_RANK [0]
#   MASTER_ADDR [localhost]  MASTER_PORT [29651]
#   STB_LOG_ROOT [./logs]  STB_SD35_PATH [./pretrained/stable-diffusion-3.5-medium]
#   STB_REWARD_CKPT_DIR [./reward_ckpts]
# The *_16gpu configs expect NNODES * NPROC_PER_NODE = 16 (e.g. 2 nodes x 8 GPUs or
# 16 nodes x 1 GPU); use the *_8gpu configs for a single 8-GPU node.
set -eo pipefail
cd "$(dirname "$0")/.."

export PYTHONPATH="$(pwd)"
export TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export WANDB_PROJECT=${WANDB_PROJECT:-stb}

CONFIG=${1:-mgda_5reward_16gpu}
NNODES=${NNODES:-1}
NODE_RANK=${NODE_RANK:-0}
MASTER_ADDR=${MASTER_ADDR:-localhost}
MASTER_PORT=${MASTER_PORT:-29651}
if [ -z "${NPROC_PER_NODE:-}" ]; then
  NPROC_PER_NODE=$(python -c "import torch; print(torch.cuda.device_count())")
fi

echo ">> config=$CONFIG nnodes=$NNODES nproc_per_node=$NPROC_PER_NODE node_rank=$NODE_RANK master=$MASTER_ADDR:$MASTER_PORT"
torchrun \
  --nnodes "$NNODES" \
  --nproc_per_node "$NPROC_PER_NODE" \
  --node_rank "$NODE_RANK" \
  --master_addr "$MASTER_ADDR" \
  --master_port "$MASTER_PORT" \
  scripts/train_mgda.py \
  --config "config/mgda.py:$CONFIG"
