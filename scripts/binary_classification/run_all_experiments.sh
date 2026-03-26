#!/bin/bash
# Master script to run all binary classification experiments
# Can run unattended overnight

set -e

LOG_DIR="logs/binary_classification"
mkdir -p $LOG_DIR

TIMESTAMP=$(date +%Y%m%d_%H%M%S)
LOG_FILE="$LOG_DIR/experiment_$TIMESTAMP.log"

echo "Starting experiments at $(date)" | tee -a $LOG_FILE
echo "Log file: $LOG_FILE" | tee -a $LOG_FILE

# ===== BERT EXPERIMENTS =====
echo "" | tee -a $LOG_FILE
echo "========================================" | tee -a $LOG_FILE
echo "BERT EXPERIMENTS" | tee -a $LOG_FILE
echo "========================================" | tee -a $LOG_FILE

# QADI-Binary BERT (GPU 0)
echo "[$(date)] Starting QADI-Binary BERT training on GPU 0..." | tee -a $LOG_FILE
python3 scripts/binary_classification/02_train_bert_binary.py \
    --dataset qadi \
    --gpu 0 \
    2>&1 | tee -a $LOG_FILE

# NADI-Binary BERT (GPU 1)
echo "[$(date)] Starting NADI-Binary BERT training on GPU 1..." | tee -a $LOG_FILE
python3 scripts/binary_classification/02_train_bert_binary.py \
    --dataset nadi \
    --gpu 1 \
    2>&1 | tee -a $LOG_FILE

# ===== LLM EXPERIMENTS =====
echo "" | tee -a $LOG_FILE
echo "========================================" | tee -a $LOG_FILE
echo "LLM EXPERIMENTS" | tee -a $LOG_FILE
echo "========================================" | tee -a $LOG_FILE

# QADI-Binary LLM (GPU 0)
echo "[$(date)] Starting QADI-Binary LLM evaluation on GPU 0..." | tee -a $LOG_FILE
python3 scripts/binary_classification/03_eval_llm_binary.py \
    --dataset qadi \
    --gpu 0 \
    2>&1 | tee -a $LOG_FILE

# NADI-Binary LLM (GPU 1)
echo "[$(date)] Starting NADI-Binary LLM evaluation on GPU 1..." | tee -a $LOG_FILE
python3 scripts/binary_classification/03_eval_llm_binary.py \
    --dataset nadi \
    --gpu 1 \
    2>&1 | tee -a $LOG_FILE

echo "" | tee -a $LOG_FILE
echo "========================================" | tee -a $LOG_FILE
echo "ALL EXPERIMENTS COMPLETE at $(date)" | tee -a $LOG_FILE
echo "========================================" | tee -a $LOG_FILE
