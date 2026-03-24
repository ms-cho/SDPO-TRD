#!/bin/bash
# Download and prepare the DeepScaleR math dataset for SDPO training
# This creates datasets/deepscaler/ with train.json, test.json, train.parquet, test.parquet

set -e

# Activate conda environment
source $(conda info --base)/etc/profile.d/conda.sh
conda activate SDPO

export PROJECT_ROOT="$( cd "$( dirname "${BASH_SOURCE[0]}" )" && pwd )"
export PYTHONPATH=$PROJECT_ROOT:$PYTHONPATH

OUTPUT_DIR="datasets/deepscaler"
mkdir -p "$OUTPUT_DIR"

echo "Step 1: Downloading and formatting DeepScaleR dataset..."
python data/load_dataset.py \
    --dataset_name "agentica-org/DeepScaleR-Preview-Dataset" \
    --output_path "$OUTPUT_DIR/all.json"

echo "Step 2: Uniformly sampling 10K and splitting into train(9K)/test(1K)..."
python data/sample_uniform.py \
    --json_path "$OUTPUT_DIR/all.json" \
    --output_dir "$OUTPUT_DIR" \
    --num_samples 10000 \
    --test_ratio 0.1 \
    --seed 42

echo "Step 3: Preprocessing to parquet..."
python data/preprocess.py --data_source "$OUTPUT_DIR"

echo "Done! Dataset prepared at $OUTPUT_DIR/"
echo "Files:"
ls -lh "$OUTPUT_DIR/"
