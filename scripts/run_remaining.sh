#!/bin/bash
source venv/bin/activate

for model in marbert camelbert; do
    for dataset in NADI-Original QADI-Original; do
        echo "Running: $model on $dataset"
        python scripts/05_bert_experiments.py --model $model --dataset $dataset
    done
done
echo "DONE!"
