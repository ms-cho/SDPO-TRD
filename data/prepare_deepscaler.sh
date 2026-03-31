#!/bin/bash
# Download and prepare the DeepScaleR math dataset for SDPO training
# This creates datasets/deepscaler/ with train.json, test.json, train.parquet, test.parquet

set -e

# Activate conda environment
# source .venv/bin/activate
# conda activate SDPO

SCRIPT_DIR="$( cd "$( dirname "${BASH_SOURCE[0]}" )" && pwd )"
export PROJECT_ROOT="$( cd "$SCRIPT_DIR/.." && pwd )"
export PYTHONPATH=$PROJECT_ROOT:$PYTHONPATH

OUTPUT_DIR="$PROJECT_ROOT/datasets/deepscaler"
mkdir -p "$OUTPUT_DIR"

echo "Step 1: Downloading and formatting DeepScaleR dataset..."
python "$SCRIPT_DIR/load_dataset.py" \
    --dataset_name "agentica-org/DeepScaleR-Preview-Dataset" \
    --output_path "$OUTPUT_DIR/all.json"

echo "Step 2: Filtering samples with solutions and splitting into train/test(100)..."
python "$SCRIPT_DIR/sample_uniform.py" \
    --json_path "$OUTPUT_DIR/all.json" \
    --output_dir "$OUTPUT_DIR" \
    --test_size 100 \
    --seed 42

echo "Step 3: Preprocessing to parquet (+ sub_test with 10 random test samples)..."
python "$SCRIPT_DIR/preprocess.py" --data_source "$OUTPUT_DIR" --sub_test_size 10

echo "Done! Dataset prepared at $OUTPUT_DIR/"
echo "Files:"
ls -lh "$OUTPUT_DIR/"
