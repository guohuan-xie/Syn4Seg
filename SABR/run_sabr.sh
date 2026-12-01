#!/usr/bin/env bash

# ----------------------------------------------------------------------------
# Paths
# ----------------------------------------------------------------------------
SCRIPT_PATH="./sabr_refine.py"
IMAGE_DIR="/xieguohuan/data/generate_dataset/pascal"
MASK_DIR="/xieguohuan/data/generate_dataset/pascal_mask/5shot"
SAM_CHECKPOINT="./model/sam_vit_h_4b8939.pth"

# ----------------------------------------------------------------------------
# SABR Options
# ----------------------------------------------------------------------------
SAM_MODEL_TYPE="vit_h"
DELTA=5
GPUS="0,1,2,3,4,5"

# ============================================================================
# Execute SABR
# ============================================================================
python3 "${SCRIPT_PATH}" \
  --image-dir "${IMAGE_DIR}" \
  --mask-dir "${MASK_DIR}" \
  --sam-checkpoint "${SAM_CHECKPOINT}" \
  --sam-model-type "${SAM_MODEL_TYPE}" \
  --delta "${DELTA}" \
  --gpus "${GPUS}"
