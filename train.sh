#!/usr/bin/env bash
set -euo pipefail

# ==========================================
# MS-TCN2 MultiLabel training configuration
# ==========================================
GPU_ID=4
SEED=2026              # Random seed; original baseline: 1538574472
DATASET="carom"
SPLIT=1
SPLIT_DIR="./data/carom/splits"
LABEL_SET="vehicle"      # all = 32 labels; vehicle = indices 0..23 (24 labels)

TRAIN_SET="train_aug"       # train / train_aug
VAL_SET="val_aug"           # val / val_aug

NUM_EPOCHS=500
NUM_LAYERS_PG=11
NUM_LAYERS_R=10
NUM_R=0
NUM_F_MAPS=64
LR=0.0003
POS_WEIGHT=1
BATCH_SIZE=1
REFINEMENT_INPUT="group_softmax" # sigmoid / logits / group_softmax (36) / group_softmax_implicit (24)

SMOOTHING_WEIGHT=0.15
SMOOTHING_TAU=4.0
LAMBDA_COUNT=0.0
# Type-preserving conditional count balancing (group_softmax only).
# 0=original group CE, 0.5=partial balance, 1.0=full balance.
# Fixed weights: CAROM split 1 train_aug, batch size 1, sample rate 1.
COUNT_BALANCE_BETA=0.0
# Positive route BCE weight; background and count terms are unchanged.
ROUTE_POS_WEIGHT=1.0
# ===== Input feature experiment =====
# i3d = baseline; spatial = spatial only; concat = direct / scaled; separate = two projections.
FEATURE_MODE="i3d"
FEATURES_DIM=2048              # I3D dimension, NOT total dimension
SPATIAL_ROOT="./data/carom/spatial_features_carom"
SPATIAL_ASSIGNMENT="hard"      # hard / soft
SPATIAL_DIM=256
SPATIAL_SCALE=1.0  # concat only: 1.0 plain; e.g. 3.0 scaled
SPATIAL_HIDDEN_DIM=16          # separate only: 64-16=48 I3D, 16 spatial

# Save train -> no_aug, train_aug -> train_aug so predict.sh can find them.
if [[ "$TRAIN_SET" == "train_aug" ]]; then
  MODEL_GROUP="train_aug"
else
  MODEL_GROUP="no_aug"
fi
# 32-class paths stay unchanged, while 24-class checkpoints are isolated.
if [[ "$LABEL_SET" == "vehicle" ]]; then
  MODEL_DIR="./models/$DATASET/split_$SPLIT/vehicle/$MODEL_GROUP"
else
  MODEL_DIR="./models/$DATASET/split_$SPLIT/$MODEL_GROUP"
fi
# Isolate new seed experiments from existing count/spatial checkpoints.
if [[ ! "$SEED" =~ ^(0|[1-9][0-9]*)$ ]] || [[ ${#SEED} -gt 10 ]] || (( SEED > 4294967295 )); then
  echo "ERROR: SEED must be an integer in 0..4294967295" >&2
  exit 1
fi
RUN_NAME="${FEATURE_MODE}_scale${SPATIAL_SCALE}"
if [[ "$FEATURE_MODE" != "i3d" && "$SPATIAL_ASSIGNMENT" != "hard" ]]; then
  RUN_NAME="${RUN_NAME}_${SPATIAL_ASSIGNMENT}"
fi
if [[ "$FEATURE_MODE" == "separate" ]]; then
  RUN_NAME="${RUN_NAME}_h${SPATIAL_HIDDEN_DIM}"
fi
MODEL_DIR="$MODEL_DIR/seed_experiment/seed_${SEED}/${RUN_NAME}"
RESULTS_DIR="${MODEL_DIR/#.\/models\//.\/results\/}"

# Run from repository root (same folder as main.py).
ROOT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT_DIR"

if [[ ! -f main.py ]]; then
  echo "ERROR: main.py not found in $ROOT_DIR" >&2
  exit 1
fi
for bundle in \
  "$SPLIT_DIR/${TRAIN_SET}.split${SPLIT}.bundle" \
  "$SPLIT_DIR/${VAL_SET}.split${SPLIT}.bundle"; do
  if [[ ! -f "$bundle" ]]; then
    echo "ERROR: missing split bundle: $bundle" >&2
    exit 1
  fi
done

# Reserve this directory atomically: never overwrite a previous run.
if [[ -e "$RESULTS_DIR" || -L "$RESULTS_DIR" ]]; then
  echo "ERROR: results directory already exists: $RESULTS_DIR" >&2
  exit 1
fi
mkdir -p -- "$(dirname -- "$MODEL_DIR")"
if ! mkdir -- "$MODEL_DIR"; then
  echo "ERROR: cannot reserve model directory: $MODEL_DIR" >&2
  echo "If restarting, rename the previous run directory first." >&2
  exit 1
fi

export SEED
export CUDA_VISIBLE_DEVICES="$GPU_ID"

echo "GPU: $GPU_ID"
echo "Random Seed: $SEED"
echo "Label set: $LABEL_SET"
echo "Train: ${TRAIN_SET}.split${SPLIT}.bundle"
echo "Val:   ${VAL_SET}.split${SPLIT}.bundle"
echo "Length policy: min(Feature, GT) in batch_gen.py"
echo "Model output: $MODEL_DIR"
echo "Results output: $RESULTS_DIR"
echo "Count balance beta: $COUNT_BALANCE_BETA"
echo "Route positive weight: $ROUTE_POS_WEIGHT"
echo "Feature mode: $FEATURE_MODE | spatial: $SPATIAL_ASSIGNMENT | scale: $SPATIAL_SCALE | hidden: $SPATIAL_HIDDEN_DIM"

python main.py \
  --action train \
  --label_set "$LABEL_SET" \
  --dataset "$DATASET" \
  --split "$SPLIT" \
  --split_dir "$SPLIT_DIR" \
  --model_dir "$MODEL_DIR" \
  --results_dir "$RESULTS_DIR" \
  --train_set "$TRAIN_SET" \
  --val_set "$VAL_SET" \
  --num_epochs "$NUM_EPOCHS" \
  --num_layers_PG "$NUM_LAYERS_PG" \
  --feature_mode "$FEATURE_MODE" \
  --features_dim "$FEATURES_DIM" \
  --spatial_root "$SPATIAL_ROOT" \
  --spatial_assignment "$SPATIAL_ASSIGNMENT" \
  --spatial_dim "$SPATIAL_DIM" \
  --spatial_scale "$SPATIAL_SCALE" \
  --spatial_hidden_dim "$SPATIAL_HIDDEN_DIM" \
  --num_layers_R "$NUM_LAYERS_R" \
  --num_R "$NUM_R" \
  --num_f_maps "$NUM_F_MAPS" \
  --lr "$LR" \
  --bce_pos_weight "$POS_WEIGHT" \
  --smoothing_weight "$SMOOTHING_WEIGHT" \
  --smoothing_tau "$SMOOTHING_TAU" \
  --lambda_count "$LAMBDA_COUNT" \
  --count_balance_beta "$COUNT_BALANCE_BETA" \
  --route_pos_weight "$ROUTE_POS_WEIGHT" \
  --bz "$BATCH_SIZE" \
  --refinement_input "$REFINEMENT_INPUT" \
  --save_best_only \
  --stage_diagnostics

