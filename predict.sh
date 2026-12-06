#!/usr/bin/env bash
set -euo pipefail

# ===========================================
# Predict one checkpoint or all .model files
# ===========================================
# Examples:
# PREDICT_MODEL="train_aug"                     -> every .model in that folder
# PREDICT_MODEL="no_aug"                        -> every .model in that folder
# PREDICT_MODEL="train_aug/best_R3_sigmoid_pw1_s0.15_tau4_lr0.0003_bz1.model"
# seed_all: predict the four seed-control best checkpoints.
# Or select a seed run directory / one checkpoint / legacy model directory.
# v2a_all selects the two best checkpoints from the default motion variant.
PREDICT_MODEL="${PREDICT_MODEL:-v2a_all}"
SEED="${SEED:-1538574472}"
MOTION_ROOT="${MOTION_ROOT:-}"
TRACKING_ROOT="${TRACKING_ROOT:-}" # selected source root; explicit checkpoint recommended
DEFAULT_MOTION_ROOT="./data/carom/motion_features_carom/g16_b4_dt0.5_s0.5_fps30_soft"
MOTION_VARIANT="$(basename -- "${TRACKING_ROOT:-${MOTION_ROOT:-$DEFAULT_MOTION_ROOT}}")"
V2A_SCALE="${V2A_SCALE:-1.0}"
SEEDS=(42 2026)
SEED_TRAIN_GROUP="train_aug"
SEED_RUNS=(i3d_scale1.0 concat_scale3.0)
# By default, protect prediction outputs from overwriting.
OVERWRITE="${OVERWRITE:-false}"
PREDICT_SET="${PREDICT_SET:-val_aug}"             # val / val_aug / test / test_aug
LABEL_SET="vehicle"             # all=32 classes; vehicle=24 classes (0..23)
STAGE_DIAGNOSTICS=true  # true / false

GPU_ID="${GPU_ID:-3}"
DATASET="carom"
SPLIT=1
SPLIT_DIR="./data/carom/splits"
# Keep older 32-class locations unchanged; separate 24-class results.
if [[ "$LABEL_SET" == "vehicle" ]]; then
  MODEL_ROOT="./models/$DATASET/split_$SPLIT/vehicle"
  RESULTS_ROOT="./results/$DATASET/split_$SPLIT/vehicle"
else
  MODEL_ROOT="./models/$DATASET/split_$SPLIT"
  RESULTS_ROOT="./results/$DATASET/split_$SPLIT"
fi

# Must match the architecture used when training (not stored in standard tag).
NUM_LAYERS_PG=11
NUM_LAYERS_R=10
NUM_F_MAPS=64
# Blank means infer from new checkpoint tag (old standard checkpoints default to I3D).
FEATURES_DIM=""
FEATURE_MODE="${FEATURE_MODE:-}"
SPATIAL_ROOT="${SPATIAL_ROOT:-}"
FEATURE_SOURCE="${FEATURE_SOURCE:-}"
SPATIAL_ASSIGNMENT="${TRACKING_ASSIGNMENT:-${SPATIAL_ASSIGNMENT:-}}"
SPATIAL_DIM="${TRACKING_DIM:-${SPATIAL_DIM:-}}"
SPATIAL_SCALE="${TRACKING_SCALE:-${SPATIAL_SCALE:-}}"
SPATIAL_HIDDEN_DIM="${TRACKING_HIDDEN_DIM:-${SPATIAL_HIDDEN_DIM:-}}"

# Standard checkpoint tags (including group_softmax36 and group_softmax_implicit) are auto-detected.
# If the filename has no standard tag, these are used instead.
DEFAULT_NUM_R=3
DEFAULT_REFINEMENT_INPUT="sigmoid"

ROOT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT_DIR"

if [[ ! -f main.py ]]; then
  echo "ERROR: main.py not found in $ROOT_DIR" >&2
  exit 1
fi
if [[ ! -f "$SPLIT_DIR/${PREDICT_SET}.split${SPLIT}.bundle" ]]; then
  echo "ERROR: missing split bundle: $SPLIT_DIR/${PREDICT_SET}.split${SPLIT}.bundle" >&2
  exit 1
fi

# Resolve checkpoint selection before starting any prediction.
CHECKPOINTS=()
MODEL_ROOT_ABS="$(realpath -m -- "$MODEL_ROOT")"
if [[ "$PREDICT_MODEL" == "v2a_all" ]]; then
  MODEL_TARGET="$MODEL_ROOT/$SEED_TRAIN_GROUP/seed_experiment/seed_${SEED}"
  shopt -s nullglob
  for mode in spatial concat; do
    scale=1.0
    [[ "$mode" != concat ]] || scale="$V2A_SCALE"
    run="$MODEL_TARGET/v2a_${MOTION_VARIANT}_${mode}_scale${scale}"
    matches=("$run"/best_*_v2a-*.model)
    if (( ${#matches[@]} != 1 )); then
      echo "ERROR: expected exactly one V2-A best checkpoint in $run" >&2; exit 1
    fi
    CHECKPOINTS+=("${matches[0]}")
  done
  shopt -u nullglob
elif [[ "$PREDICT_MODEL" == "seed_all" ]]; then
  MODEL_TARGET="$MODEL_ROOT/$SEED_TRAIN_GROUP/seed_experiment"
  TAG="best_R0_group_softmax36_pw1_s0.15_tau4_lr0.0003_bz1"
  for seed in "${SEEDS[@]}"; do
    for run in "${SEED_RUNS[@]}"; do
      case "$run" in
        i3d_scale1.0) name="$TAG.model" ;;
        concat_scale3.0) name="${TAG}_sfhard-concat-i2048-d256-a3.0.model" ;;
        *) echo "ERROR: unsupported seed_all run: $run" >&2; exit 1 ;;
      esac
      checkpoint="$MODEL_TARGET/seed_${seed}/$run/$name"
      if [[ ! -f "$checkpoint" ]]; then
        echo "ERROR: missing checkpoint: $checkpoint" >&2
        exit 1
      fi
      CHECKPOINTS+=("$checkpoint")
    done
  done
else
  case "$PREDICT_MODEL" in
    /*|./*|../*) MODEL_TARGET="$PREDICT_MODEL" ;;
    *) MODEL_TARGET="$MODEL_ROOT/$PREDICT_MODEL" ;;
  esac
  if [[ -d "$MODEL_TARGET" ]]; then
    shopt -s nullglob
    # Preserve the original behavior for a non-seed directory.
    if [[ "$(realpath -m -- "$MODEL_TARGET")" == */seed_experiment/* ]]; then
      CHECKPOINTS=("$MODEL_TARGET"/best_*.model)
    else
      CHECKPOINTS=("$MODEL_TARGET"/*.model)
    fi
    shopt -u nullglob
  elif [[ -f "$MODEL_TARGET" ]]; then
    CHECKPOINTS=("$MODEL_TARGET")
  else
    echo "ERROR: model file or folder does not exist: $MODEL_TARGET" >&2
    exit 1
  fi
fi

if (( ${#CHECKPOINTS[@]} == 0 )); then
  echo "ERROR: no selected checkpoints in $MODEL_TARGET" >&2
  exit 1
fi
if [[ "$OVERWRITE" != "true" && "$OVERWRITE" != "false" ]]; then
  echo "ERROR: OVERWRITE must be true or false" >&2
  exit 1
fi

# Keep the seed and feature run in output paths. Legacy paths are unchanged.
OUTPUT_DIRS=()
declare -A SEEN_OUTPUTS=()
for checkpoint in "${CHECKPOINTS[@]}"; do
  checkpoint_abs="$(realpath -m -- "$checkpoint")"
  checkpoint_name="$(basename -- "$checkpoint" .model)"
  parent="$(dirname -- "$checkpoint_abs")"
  if [[ "$parent" == "$MODEL_ROOT_ABS/"* ]]; then
    relative="${parent#"$MODEL_ROOT_ABS/"}"
    if [[ "$relative" == */seed_experiment/* ]]; then
      MODEL_SOURCE="${relative#*/seed_experiment/}"
      MODEL_SOURCE="seed_experiment/$MODEL_SOURCE"
      # For a non-train_aug seed group, retain the group to avoid collisions.
      if [[ "$relative" != train_aug/seed_experiment/* ]]; then
        MODEL_SOURCE="$relative"
      fi
    else
      MODEL_SOURCE="$(basename -- "$parent")"
    fi
  else
    MODEL_SOURCE="$(basename -- "$parent")"
    if [[ "$parent" == */seed_experiment/* ]]; then
      MODEL_SOURCE="external_seed_experiment/${parent#/}"
    fi
  fi
  out_dir="$RESULTS_ROOT/$PREDICT_SET/$MODEL_SOURCE/$checkpoint_name"
  if [[ -n "${SEEN_OUTPUTS[$out_dir]:-}" ]]; then
    echo "ERROR: selected checkpoints share output directory: $out_dir" >&2
    exit 1
  fi
  SEEN_OUTPUTS["$out_dir"]=1
  if [[ "$OVERWRITE" == false && ( -e "$out_dir" || -L "$out_dir" ) ]]; then
    echo "ERROR: output already exists: $out_dir" >&2
    echo "Rename the previous output or use OVERWRITE=true explicitly." >&2
    exit 1
  fi
  OUTPUT_DIRS+=("$out_dir")
done

export CUDA_VISIBLE_DEVICES="$GPU_ID"

FEATURE_ARGS=()
[[ -z "$TRACKING_ROOT" ]] || FEATURE_ARGS+=(--tracking_root "$TRACKING_ROOT")
[[ -z "$SPATIAL_ROOT" ]] || FEATURE_ARGS+=(--spatial_root "$SPATIAL_ROOT")
[[ -z "$MOTION_ROOT" ]] || FEATURE_ARGS+=(--motion_root "$MOTION_ROOT")
[[ -z "$FEATURE_SOURCE" ]] || FEATURE_ARGS+=(--feature_source "$FEATURE_SOURCE")
[[ -z "$FEATURES_DIM" ]] || FEATURE_ARGS+=(--features_dim "$FEATURES_DIM")
[[ -z "$FEATURE_MODE" ]] || FEATURE_ARGS+=(--feature_mode "$FEATURE_MODE")
[[ -z "$SPATIAL_ASSIGNMENT" ]] || FEATURE_ARGS+=(--spatial_assignment "$SPATIAL_ASSIGNMENT")
[[ -z "$SPATIAL_DIM" ]] || FEATURE_ARGS+=(--spatial_dim "$SPATIAL_DIM")
[[ -z "$SPATIAL_SCALE" ]] || FEATURE_ARGS+=(--spatial_scale "$SPATIAL_SCALE")
[[ -z "$SPATIAL_HIDDEN_DIM" ]] || FEATURE_ARGS+=(--spatial_hidden_dim "$SPATIAL_HIDDEN_DIM")

DIAGNOSTICS_ARGS=()
if [[ "$STAGE_DIAGNOSTICS" == "true" ]]; then
  DIAGNOSTICS_ARGS+=(--stage_diagnostics)
fi

echo "GPU: $GPU_ID"
echo "Label set: $LABEL_SET"
echo "Prediction split: $PREDICT_SET"
echo "Model selection:  $MODEL_TARGET"
echo "Checkpoints: ${#CHECKPOINTS[@]}"
echo "Length policy: min(Feature, GT) in model.py"

for i in "${!CHECKPOINTS[@]}"; do
  checkpoint="${CHECKPOINTS[$i]}"
  out_dir="${OUTPUT_DIRS[$i]}"
  # Reserve each output atomically to protect concurrent prediction processes.
  if [[ "$OVERWRITE" == true ]]; then
    mkdir -p -- "$out_dir"
  else
    mkdir -p -- "$(dirname -- "$out_dir")"
    mkdir -- "$out_dir"
  fi
  echo
  echo "============================="
  echo "Predicting: $checkpoint"
  echo "Output:     $out_dir"
  echo "============================="

  # MLP tags supply their own hidden width and depth. Legacy TCN uses the
  # same manual architecture settings as before.
  ARCH_ARGS=()
  if [[ "$(basename -- "$checkpoint")" != *_mlp-l* ]]; then
    ARCH_ARGS+=(--num_f_maps "$NUM_F_MAPS")
  fi
  python main.py \
    --action predict \
    --label_set "$LABEL_SET" \
    --dataset "$DATASET" \
    --split "$SPLIT" \
    --split_dir "$SPLIT_DIR" \
    --predict_set "$PREDICT_SET" \
    --model_dir "$(dirname -- "$checkpoint")" \
    --predict_model_path "$checkpoint" \
    --results_dir "$out_dir" \
    "${FEATURE_ARGS[@]}" \
    --num_layers_PG "$NUM_LAYERS_PG" \
    --num_layers_R "$NUM_LAYERS_R" \
    "${ARCH_ARGS[@]}" \
    --num_R "$DEFAULT_NUM_R" \
    --refinement_input "$DEFAULT_REFINEMENT_INPUT" \
    "${DIAGNOSTICS_ARGS[@]}"
done

echo
echo "Done. Results under: $RESULTS_ROOT/$PREDICT_SET/"
