#!/bin/bash
# Run missing LLM experiments

cd ~/sudanese_dialect_project

echo "=============================================="
echo "Running Missing LLM Experiments"
echo "=============================================="
echo "Missing experiments:"
echo "  1. Sentiment: ALLaM-7B, AceGPT-7B, BLOOMZ-7B"
echo "  2. Binary QADI: JAIS-13B few-shot"
echo "  3. Binary NADI: JAIS-13B few-shot"
echo "=============================================="
echo ""

# Activate virtual environment
source venv/bin/activate

# Set CUDA device (change if needed)
export CUDA_VISIBLE_DEVICES=1

# Run the script
python scripts/run_missing_llm_experiments.py

echo ""
echo "=============================================="
echo "Experiments completed!"
echo "=============================================="
