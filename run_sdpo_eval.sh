#!/bin/bash

# Usage: ./run_eval.sh [checkpoint_path]
# Runs evaluation only (no training) on the DeepScaleR test set

# Activate conda environment
source $(conda info --base)/etc/profile.d/conda.sh
conda activate SDPO

# =============================================================================
# CONFIGURATION
# =============================================================================

CONFIG_NAME="sdpo"

DATA_PATH="datasets/deepscaler"
VAL_FILE="${DATA_PATH}/sub_test.parquet"

# Model checkpoint to evaluate
CHECKPOINT_PATH=${1:-"/workspace/SDPO/output_models/LOCAL-SDPO-train256-alpha0.5-rollout8-lr1e-6-lambda0.0-clip_adv_highnull-drossTrue-gtSol-Qwen-Qwen3-4B-Base-deepscaler_math/global_step_100"}

ROLLOUT_BATCH_SIZE=8
MINI_BATCH_SIZE=32
TRAIN_BATCH_SIZE=32
export N_GPUS_PER_NODE=2

# =============================================================================
# SETUP
# =============================================================================

export PROJECT_ROOT="$( cd "$( dirname "${BASH_SOURCE[0]}" )" && pwd )"
export PYTHONPATH=$PROJECT_ROOT:$PYTHONPATH
export USER=${USER:-$(whoami)}

# =============================================================================
# EXECUTION
# =============================================================================

CHECKPOINT_NAME=$(basename "$CHECKPOINT_PATH")
EXP_NAME="EVAL-${CHECKPOINT_NAME}"
WANDB_RUN_NAME="EVAL_${CHECKPOINT_NAME}"

ARGS="data.train_files=[\"$PROJECT_ROOT/$VAL_FILE\"] \
data.val_files=[\"$PROJECT_ROOT/$VAL_FILE\"] \
data.train_batch_size=$TRAIN_BATCH_SIZE \
trainer.default_local_dir=$(dirname $CHECKPOINT_PATH) \
trainer.experiment_name=$WANDB_RUN_NAME \
trainer.group_name=SDPO-eval \
trainer.val_before_train=True \
trainer.val_only=True \
trainer.validation_data_dir=${CHECKPOINT_PATH}/generations \
trainer.resume_mode=resume_path \
trainer.resume_from_path=$CHECKPOINT_PATH \
actor_rollout_ref.rollout.n=$ROLLOUT_BATCH_SIZE \
actor_rollout_ref.model.path=Qwen/Qwen3-4B-Base \
actor_rollout_ref.actor.ppo_mini_batch_size=$MINI_BATCH_SIZE \
actor_rollout_ref.rollout.val_kwargs.n=1 \
actor_rollout_ref.rollout.tensor_model_parallel_size=1 \
trainer.n_gpus_per_node=$N_GPUS_PER_NODE"

echo "----------------------------------------------------------------"
echo "Starting Evaluation Only (DeepScaleR Test)"
echo "Experiment: $EXP_NAME"
echo "Checkpoint: $CHECKPOINT_PATH"
echo "Val File: $VAL_FILE"
echo "----------------------------------------------------------------"

bash "$PROJECT_ROOT/training/verl_training.sh" "$EXP_NAME" "$CONFIG_NAME" "$DATA_PATH" $ARGS
