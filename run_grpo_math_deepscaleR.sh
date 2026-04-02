#!/bin/bash

# Usage: ./run_grpo_math.sh [experiment_name_suffix]
# Runs GRPO training on the DeepScaleR math dataset

# Activate conda environment
source $(conda info --base)/etc/profile.d/conda.sh
conda activate SDPO

# =============================================================================
# CONFIGURATION
# =============================================================================

CONFIG_NAME="baseline_grpo"

DATA_PATH="datasets/deepscaler"
TRAIN_FILE="${DATA_PATH}/train.parquet"
VAL_FILE="${DATA_PATH}/sub_test.parquet"

# Hyperparameters
TRAIN_BATCH_SIZE=256
ROLLOUT_BATCH_SIZE=8
MINI_BATCH_SIZE=32
LR=1e-6
MODEL_PATH="Qwen/Qwen3-4B"
export N_GPUS_PER_NODE=2

# Allow overriding experiment name suffix
SUFFIX=${1:-"deepscaler_math"}

# =============================================================================
# SETUP
# =============================================================================

export PROJECT_ROOT="$( cd "$( dirname "${BASH_SOURCE[0]}" )" && pwd )"
export PYTHONPATH=$PROJECT_ROOT:$PYTHONPATH
export USER=${USER:-$(whoami)}

# =============================================================================
# EXECUTION
# =============================================================================

MODEL_NAME=$(echo "$MODEL_PATH" | tr '/' '-')
DATASET_NAME=$(basename "$DATA_PATH")
EXP_NAME="LOCAL-GRPO-train${TRAIN_BATCH_SIZE}-mbs${MINI_BATCH_SIZE}-rollout${ROLLOUT_BATCH_SIZE}-lr${LR}-${MODEL_NAME}-${SUFFIX}"
WANDB_RUN_NAME="GRPO_${MODEL_NAME}_${DATASET_NAME}"

ARGS="data.train_files=[\"$PROJECT_ROOT/$TRAIN_FILE\"] \
data.val_files=[\"$PROJECT_ROOT/$VAL_FILE\"] \
data.train_batch_size=$TRAIN_BATCH_SIZE \
trainer.default_local_dir=$PROJECT_ROOT/output_models/$EXP_NAME \
trainer.experiment_name=$WANDB_RUN_NAME \
trainer.group_name=GRPO-local \
trainer.save_freq=20 \
actor_rollout_ref.rollout.n=$ROLLOUT_BATCH_SIZE \
actor_rollout_ref.model.path=$MODEL_PATH \
actor_rollout_ref.actor.optim.lr=$LR \
actor_rollout_ref.actor.ppo_mini_batch_size=$MINI_BATCH_SIZE \
actor_rollout_ref.actor.optim.lr_warmup_steps=10 \
algorithm.rollout_correction.rollout_is=token \
actor_rollout_ref.rollout.val_kwargs.n=1 \
trainer.n_gpus_per_node=$N_GPUS_PER_NODE"
# trainer.total_training_steps=100"

echo "----------------------------------------------------------------"
echo "Starting Local GRPO Training (DeepScaleR Math)"
echo "Experiment: $EXP_NAME"
echo "Data: $DATA_PATH"
echo "Model: $MODEL_PATH"
echo "----------------------------------------------------------------"

bash "$PROJECT_ROOT/training/verl_training.sh" "$EXP_NAME" "$CONFIG_NAME" "$DATA_PATH" $ARGS
