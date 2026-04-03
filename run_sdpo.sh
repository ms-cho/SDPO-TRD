#!/bin/bash

# Usage: ./run_local_sdpo.sh [experiment_name_suffix]

# Activate conda environment
source $(conda info --base)/etc/profile.d/conda.sh
conda activate SDPO

# For 95 server
# export NCCL_P2P_DISABLE=1

# =============================================================================
# CONFIGURATION
# =============================================================================

CONFIG_NAME="sdpo"

# Default to ToolUse dataset
DATA_PATH="datasets/sciknoweval/chemistry_sol"  # "datasets/sciknoweval/chemistry/" "datasets/tooluse" 
TRAIN_FILE="${DATA_PATH}/train.parquet"
VAL_FILE="${DATA_PATH}/test.parquet"
# Hyperparameters (from experiments/run_sdpo_all.sh)
TRAIN_BATCH_SIZE=128
ROLLOUT_BATCH_SIZE=8
MINI_BATCH_SIZE=32
LR=1e-5
LAMBDA=0.0
CLIP_ADV_HIGH=null
DONTS_REPROMPT_ON_SELF_SUCCESS=True
ALPHA=0.5
USE_GT_SOLUTION=${USE_GT_SOLUTION:-True}
MODEL_PATH="Qwen/Qwen3-8B"  # "Qwen/Qwen3-8B" "allenai/Olmo-3-7B-Instruct"
export N_GPUS_PER_NODE=2

# Allow overriding experiment name suffix
SUFFIX=${1:-"chemistry_sdpo"}

# =============================================================================
# SETUP
# =============================================================================

# Get the directory where this script is located
export PROJECT_ROOT="$( cd "$( dirname "${BASH_SOURCE[0]}" )" && pwd )"
export PYTHONPATH=$PROJECT_ROOT:$PYTHONPATH

# Define USER for Hydra config (required by user.yaml)
export USER=${USER:-$(whoami)}

# =============================================================================
# EXECUTION
# =============================================================================

MODEL_NAME=$(echo "$MODEL_PATH" | tr '/' '-')
DATASET_NAME=$(basename "$DATA_PATH")
if [ "$USE_GT_SOLUTION" = "True" ]; then
    GT_TAG="-gtSol"
else
    GT_TAG=""
fi
EXP_NAME="LOCAL-SDPO-train${TRAIN_BATCH_SIZE}-alpha${ALPHA}-rollout${ROLLOUT_BATCH_SIZE}-lr${LR}-lambda${LAMBDA}-clip_adv_high${CLIP_ADV_HIGH}-dross${DONTS_REPROMPT_ON_SELF_SUCCESS}${GT_TAG}-${MODEL_NAME}-${SUFFIX}"
WANDB_RUN_NAME="SDPO_${MODEL_NAME}_${DATASET_NAME}_gtSol-${USE_GT_SOLUTION}"
ARGS="data.train_files=[\"$PROJECT_ROOT/$TRAIN_FILE\"] \
data.val_files=[\"$PROJECT_ROOT/$VAL_FILE\"] \
data.train_batch_size=$TRAIN_BATCH_SIZE \
trainer.default_local_dir=$PROJECT_ROOT/output_models/$EXP_NAME \
trainer.experiment_name=$WANDB_RUN_NAME \
trainer.group_name=SDPO-local \
trainer.save_freq=20 \
actor_rollout_ref.rollout.n=$ROLLOUT_BATCH_SIZE \
actor_rollout_ref.model.path=$MODEL_PATH \
actor_rollout_ref.actor.optim.lr=$LR \
actor_rollout_ref.actor.ppo_mini_batch_size=$MINI_BATCH_SIZE \
actor_rollout_ref.actor.self_distillation.distillation_topk=100 \
algorithm.rollout_correction.rollout_is=token \
actor_rollout_ref.actor.self_distillation.dont_reprompt_on_self_success=${DONTS_REPROMPT_ON_SELF_SUCCESS} \
actor_rollout_ref.actor.self_distillation.alpha=$ALPHA \
actor_rollout_ref.actor.self_distillation.include_environment_feedback=False \
actor_rollout_ref.actor.optim.lr_warmup_steps=10 \
actor_rollout_ref.rollout.val_kwargs.n=1 \
actor_rollout_ref.rollout.tensor_model_parallel_size=1 \
trainer.n_gpus_per_node=$N_GPUS_PER_NODE \
actor_rollout_ref.actor.self_distillation.use_ground_truth_solution=${USE_GT_SOLUTION}"

echo "----------------------------------------------------------------"
echo "Starting Local SDPO Training"
echo "Experiment: $EXP_NAME"
echo "Data: $DATA_PATH"
echo "Model: $MODEL_PATH"
echo "----------------------------------------------------------------"

bash "$PROJECT_ROOT/training/verl_training.sh" "$EXP_NAME" "$CONFIG_NAME" "$DATA_PATH" $ARGS