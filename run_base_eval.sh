#!/bin/bash

# Usage: ./run_sdpo_eval_base.sh [model_path]
# Runs evaluation only (no training) with a base model on the DeepScaleR sub_test set

# Activate conda environment
source $(conda info --base)/etc/profile.d/conda.sh
conda activate SDPO

# =============================================================================
# CONFIGURATION
# =============================================================================

CONFIG_NAME="sdpo"

DATA_PATH="datasets/deepscaler"
VAL_FILE="${DATA_PATH}/test.parquet"

MODEL_PATH=${1:-"Qwen/Qwen3-8B"}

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

MODEL_NAME=$(echo "$MODEL_PATH" | tr '/' '-')
EXP_NAME="EVAL-${MODEL_NAME}"
WANDB_RUN_NAME="EVAL_${MODEL_NAME}"

ARGS="data.train_files=[\"$PROJECT_ROOT/$VAL_FILE\"] \
data.val_files=[\"$PROJECT_ROOT/$VAL_FILE\"] \
data.train_batch_size=$TRAIN_BATCH_SIZE \
trainer.default_local_dir=$PROJECT_ROOT/output_models/$EXP_NAME \
trainer.experiment_name=$WANDB_RUN_NAME \
trainer.group_name=SDPO-eval \
trainer.val_before_train=True \
trainer.val_only=True \
trainer.validation_data_dir=$PROJECT_ROOT/output_models/$EXP_NAME/generations \
actor_rollout_ref.rollout.n=$ROLLOUT_BATCH_SIZE \
actor_rollout_ref.model.path=$MODEL_PATH \
actor_rollout_ref.actor.ppo_mini_batch_size=$MINI_BATCH_SIZE \
actor_rollout_ref.rollout.val_kwargs.n=1 \
actor_rollout_ref.rollout.tensor_model_parallel_size=1 \
trainer.n_gpus_per_node=$N_GPUS_PER_NODE"

echo "----------------------------------------------------------------"
echo "Starting Evaluation Only (Base Model)"
echo "Model: $MODEL_PATH"
echo "Val File: $VAL_FILE"
echo "----------------------------------------------------------------"

bash "$PROJECT_ROOT/training/verl_training.sh" "$EXP_NAME" "$CONFIG_NAME" "$DATA_PATH" $ARGS

# =============================================================================
# SUMMARIZE SCORES
# =============================================================================

GEN_DIR="$PROJECT_ROOT/output_models/$EXP_NAME/generations"
SUMMARY_FILE="$GEN_DIR/summary.json"

python3 -c "
import json, glob, os

gen_dir = '$GEN_DIR'
files = sorted(glob.glob(os.path.join(gen_dir, '*.jsonl')))
if not files:
    print('No generation files found.')
    exit(0)

for f in files:
    samples = [json.loads(line) for line in open(f)]
    scores = [s['score'] for s in samples]
    n = len(scores)
    correct = sum(1 for s in scores if s > 0)
    accuracy = correct / n if n > 0 else 0

    summary = {
        'file': os.path.basename(f),
        'num_samples': n,
        'accuracy': round(accuracy, 4),
        'mean_score': round(sum(scores) / n, 4) if n > 0 else 0,
        'num_correct': correct,
        'per_sample': [{'index': i, 'score': s['score'], 'input': s['input'][:100], 'output': s['output'][:200], 'gt': s.get('gts', '')} for i, s in enumerate(samples)]
    }

    out = os.path.join(gen_dir, 'summary.json')
    with open(out, 'w') as fp:
        json.dump(summary, fp, indent=2, ensure_ascii=False)

    print(f'=== Evaluation Summary ({os.path.basename(f)}) ===')
    print(f'Samples: {n}')
    print(f'Correct: {correct}/{n}')
    print(f'Accuracy: {accuracy:.2%}')
    print(f'Mean Score: {summary[\"mean_score\"]}')
    print(f'Summary saved to: {out}')
"
