#!/usr/bin/env bash

# ----------------------------------------------------------------------------
# Paths
# ----------------------------------------------------------------------------
SCRIPT_PATH="./train_net.py"
CONFIG_PATH="./configs/pascal/maskformer2_R50_bs16_90k.yaml"

# ----------------------------------------------------------------------------
# Training Settings
# ----------------------------------------------------------------------------
# Specify which GPUs to use (comma-separated list)
CUDA_VISIBLE_DEVICES="2,3,4,5"
SPLIT=2
SHOT=1

# Auto-calculate number of GPUs from CUDA_VISIBLE_DEVICES
NUM_GPUS=$(echo $CUDA_VISIBLE_DEVICES | awk -F',' '{print NF}')

# ============================================================================
# Execute Training
# ============================================================================
CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES}" SPLIT="${SPLIT}" SHOT="${SHOT}" python3 "${SCRIPT_PATH}" \
  --config-file "${CONFIG_PATH}" \
  --num-gpus "${NUM_GPUS}" \
