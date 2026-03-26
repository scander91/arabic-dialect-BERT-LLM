#!/bin/bash
source venv/bin/activate

export CUDA_VISIBLE_DEVICES=1

MODELS=("arabert" "sudabert")
DATASETS=("NADI-Enhanced" "QADI-Enhanced-Balanced")

for model in "${MODELS[@]}"; do
    for dataset in "${DATASETS[@]}"; do
        echo "=========================================="
        echo "Running: $model on $dataset (GPU 1)"
        echo "=========================================="
        python scripts/05_bert_experiments.py --model $model --dataset $dataset --imbalance none
    done
done
echo "DONE!"
