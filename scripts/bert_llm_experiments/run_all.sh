#!/bin/bash
# Master script to run BERT and LLM experiments
# Usage: nohup bash scripts/bert_llm_experiments/run_all.sh > logs/full_experiment.log 2>&1 &

echo "=============================================="
echo "BERT vs LLM SENTIMENT EXPERIMENT"
echo "Started: $(date)"
echo "=============================================="

# Setup
cd ~/sudanese_dialect_project
source venv/bin/activate

# Create log directory
mkdir -p logs
mkdir -p results/sentiment_bert_llm_comparison

# Use GPU 0
export CUDA_VISIBLE_DEVICES=0

echo ""
echo "=== STEP 1: BERT EXPERIMENTS ==="
echo "Started: $(date)"
echo ""

python scripts/bert_llm_experiments/01_bert_sentiment.py 2>&1 | tee logs/bert_sentiment.log

echo ""
echo "=== BERT COMPLETED: $(date) ==="
echo ""

echo ""
echo "=== STEP 2: LLM EXPERIMENTS ==="
echo "Started: $(date)"
echo ""

python scripts/bert_llm_experiments/02_llm_sentiment.py 2>&1 | tee logs/llm_sentiment.log

echo ""
echo "=== LLM COMPLETED: $(date) ==="
echo ""

echo "=============================================="
echo "ALL EXPERIMENTS COMPLETED"
echo "Finished: $(date)"
echo "=============================================="
echo ""
echo "Results saved in:"
echo "  - results/sentiment_bert_llm_comparison/bert_results.json"
echo "  - results/sentiment_bert_llm_comparison/llm_results.json"
echo ""
echo "Logs saved in:"
echo "  - logs/bert_sentiment.log"
echo "  - logs/llm_sentiment.log"
