#!/bin/bash

# تفعيل البيئة
source venv/bin/activate

# قائمة النماذج
MODELS=("arabert" "marbert" "camelbert" "sudabert")

# قائمة الـ datasets (بدون Sudanese-TestSet)
DATASETS=("QADI-Original" "NADI-Original")

# تشغيل التجارب
for model in "${MODELS[@]}"; do
    for dataset in "${DATASETS[@]}"; do
        echo "=========================================="
        echo "Running: $model on $dataset"
        echo "=========================================="
        python scripts/05_bert_experiments.py --model $model --dataset $dataset
    done
done

echo "ALL DONE!"
