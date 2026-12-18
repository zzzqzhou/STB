#!/usr/bin/env bash
# Evaluate a checkpoint on the drawbench test prompts.
# Scores: imagereward, pickscore, aesthetic, unifiedreward, clipscore, hpsv2.
# unifiedreward runs UnifiedReward-7b in-process (one image at a time) and is the slow part.
# Usage: [CUDA_VISIBLE_DEVICES=0,1,...] bash scripts/eval_drawbench.sh <checkpoint_path> [output_root]
#   <checkpoint_path>: a training checkpoint dir (containing lora/) or a flat PEFT adapter dir.
# Output -> <output_root>/<ckpt_name>/drawbench/{images,evaluation_results.jsonl,average_scores.json}
set -e
cd "$(dirname "$0")/.."

export PYTHONPATH="$(pwd)"
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0}

CKPT=${1:?usage: bash scripts/eval_drawbench.sh <checkpoint_path> [output_root]}
OUT_ROOT=${2:-${STB_EVAL_ROOT:-./eval_results}}
NGPU=$(tr ',' '\n' <<<"$CUDA_VISIBLE_DEVICES" | grep -c .)
OUT=$OUT_ROOT/$(basename "$CKPT")/drawbench
echo ">> dataset=drawbench  ckpt=$CKPT  gpus=$CUDA_VISIBLE_DEVICES  out=$OUT"

# Auto-detect checkpoint layout: flat PEFT adapter dir vs training checkpoint/<lora>.
if [ -f "$CKPT/adapter_config.json" ]; then
  CKPT_FLAG=(--lora_hf_path "$CKPT")
elif [ -d "$CKPT/lora" ]; then
  CKPT_FLAG=(--checkpoint_path "$CKPT")
else
  echo "ERROR: $CKPT has neither adapter_config.json nor lora/ subdir"; exit 1
fi

torchrun --nproc_per_node="$NGPU" --master_port="${MASTER_PORT:-29513}" \
  scripts/evaluation.py \
    "${CKPT_FLAG[@]}" \
    --model_type sd3 --dataset drawbench \
    --guidance_scale 1.0 --mixed_precision fp16 \
    --output_dir "$OUT" --save_images
