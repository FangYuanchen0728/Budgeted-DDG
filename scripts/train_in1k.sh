#!/usr/bin/env bash
# Train Budgeted DDG on ImageNet-1K student backbones
# (vit-base, vit-small, deit-small, resnet50).
#
# Usage:
#   bash scripts/train_in1k.sh OfficeHome vit-base /path/to/datasets 1
#   bash scripts/train_in1k.sh OfficeHome resnet50 /path/to/datasets 1

set -euo pipefail

DATASET="${1:-OfficeHome}"
BACKBONE="${2:-vit-base}"   # vit-base | vit-small | deit-small | resnet50
DATA_DIR="${3:-./data}"
TEST_ENV="${4:-0}"
GPUS="${GPUS:-0,1}"
PORT="${PORT:-29511}"
SEED="${SEED:-0}"
BUDGET="${BUDGET:-0.5}"
TARGET="${TARGET:-projected_image}"
GAMMA="${GAMMA:-0.15}"

case "$DATASET" in
  PACS)            CFG="configs/PACS_in1k.yaml";           STEPS=9500;  S1=5000; SWAD=6000; CFREQ=200;  LBATCH=16 ;;
  OfficeHome)      CFG="configs/OfficeHome_in1k.yaml";     STEPS=9500;  S1=5000; SWAD=6000; CFREQ=200;  LBATCH=16 ;;
  TerraIncognita)  CFG="configs/TerraIncognita_in1k.yaml"; STEPS=9500;  S1=5000; SWAD=6000; CFREQ=200;  LBATCH=16 ;;
  VLCS)            CFG="configs/VLCS_in1k.yaml";           STEPS=9500;  S1=5000; SWAD=6000; CFREQ=200;  LBATCH=16 ;;
  DomainNet)       CFG="configs/DomainNet_in1k.yaml";      STEPS=20000; S1=5000; SWAD=7000; CFREQ=1000; LBATCH=11 ;;
  *) echo "Unknown dataset: $DATASET"; exit 1 ;;
esac

IFS=',' read -ra GPU_ARR <<< "$GPUS"
NPROC="${#GPU_ARR[@]}"
if [ "$NPROC" -eq 1 ]; then
  LBATCH=$((LBATCH * 2))
fi

RUN_NAME="ddg-budgeted-in1k-${BACKBONE}-${DATASET,,}-te${TEST_ENV}-b${BUDGET}-g${GAMMA}-s${SEED}"

export CUDA_VISIBLE_DEVICES="$GPUS"
export DDG_RESIDUAL_GAMMA="$GAMMA"

torchrun --nproc_per_node="$NPROC" --master_port="$PORT" train_all.py \
  "$RUN_NAME" "$CFG" \
  --dataset "$DATASET" \
  --data_dir "$DATA_DIR" \
  --algorithm DistillDiffusion \
  --backbone "$BACKBONE" \
  --clip_backbone ViT-L/14 \
  --test_envs "$TEST_ENV" \
  --seed "$SEED" \
  --trial_seed "$SEED" \
  --lmd 0.5 \
  --prompt_style 2 \
  --stage1_steps "$S1" \
  --swadstart_steps "$SWAD" \
  --steps "$STEPS" \
  --checkpoint_freq "$CFREQ" \
  --model_save "$S1" \
  --local_batch_per_domain "$LBATCH" \
  --gradient_accumulation_steps 1 \
  --checkpoint_frozen_unet \
  --diffusion_weight 1.0 \
  --save_final_swad \
  --teacher_budget "$BUDGET" \
  --dfc_image_target "$TARGET" \
  --residual_gamma "$GAMMA" \
  --stage2_backbone_lr_mult 1.0 \
  --freeze_proj_stage2
