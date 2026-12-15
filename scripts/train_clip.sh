#!/usr/bin/env bash
# Train Budgeted DDG (rho=0.50, gamma=0.15) or full-query DDG (rho=1.0, raw image target)
# on DomainBed benchmarks with CLIP ViT-B/16 initialization.
#
# Usage:
#   bash scripts/train_clip.sh PACS /path/to/datasets 0                # Budgeted DDG (default)
#   MODE=full bash scripts/train_clip.sh PACS /path/to/datasets 0      # Full-query DDG baseline
#   GPUS=0,1 bash scripts/train_clip.sh OfficeHome /path/to/datasets 1

set -euo pipefail

DATASET="${1:-PACS}"
DATA_DIR="${2:-./data}"
TEST_ENV="${3:-0}"
MODE="${MODE:-budgeted}"   # budgeted | full
GPUS="${GPUS:-0,1}"
PORT="${PORT:-29501}"
SEED="${SEED:-0}"

# Benchmark-specific schedules matching paper Section IV-A
case "$DATASET" in
  PACS)            CFG="configs/PACS.yaml";           STEPS=8000;  S1=5000; SWAD=5000; CFREQ=200;  LBATCH=16 ;;
  OfficeHome)      CFG="configs/OfficeHome.yaml";     STEPS=8000;  S1=5000; SWAD=5000; CFREQ=200;  LBATCH=16 ;;
  TerraIncognita)  CFG="configs/TerraIncognita.yaml"; STEPS=8000;  S1=5000; SWAD=5000; CFREQ=200;  LBATCH=16 ;;
  VLCS)            CFG="configs/VLCS.yaml";           STEPS=2400;  S1=800;  SWAD=800;  CFREQ=100;  LBATCH=16 ;;
  DomainNet)       CFG="configs/DomainNet.yaml";      STEPS=20000; S1=5000; SWAD=5000; CFREQ=1000; LBATCH=11 ;;
  *) echo "Unknown dataset: $DATASET"; exit 1 ;;
esac

if [ "$MODE" = "full" ] || [ "$MODE" = "icme" ]; then
  BUDGET=1.0
  TARGET="ddg"
  GAMMA=1.0
  RUN_NAME="ddg-full-clip-${DATASET,,}-te${TEST_ENV}-s${SEED}"
else
  BUDGET="${BUDGET:-0.5}"
  TARGET="${TARGET:-projected_image}"
  GAMMA="${GAMMA:-0.15}"
  RUN_NAME="ddg-budgeted-clip-${DATASET,,}-te${TEST_ENV}-b${BUDGET}-g${GAMMA}-s${SEED}"
fi

IFS=',' read -ra GPU_ARR <<< "$GPUS"
NPROC="${#GPU_ARR[@]}"
if [ "$NPROC" -eq 1 ]; then
  LBATCH=$((LBATCH * 2))
fi

export CUDA_VISIBLE_DEVICES="$GPUS"
export DDG_RESIDUAL_GAMMA="$GAMMA"

torchrun --nproc_per_node="$NPROC" --master_port="$PORT" train_all.py \
  "$RUN_NAME" "$CFG" \
  --dataset "$DATASET" \
  --data_dir "$DATA_DIR" \
  --algorithm DistillDiffusion \
  --backbone clip_vit-b16 \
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
  --stage2_backbone_lr_mult 0.1
