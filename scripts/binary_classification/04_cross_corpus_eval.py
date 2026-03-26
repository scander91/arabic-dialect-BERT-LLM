#!/usr/bin/env python3
"""
Cross-corpus Evaluation Script
Tests models trained on one dataset against the other dataset's test set.

Author: Research Team
Date: January 2026
"""

import json
import os
import sys
import torch
import numpy as np
from datetime import datetime
from collections import Counter
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, classification_report, confusion_matrix
from transformers import AutoTokenizer, AutoModelForSequenceClassification
import warnings
warnings.filterwarnings("ignore")

# Configuration
MODELS = ["marbert", "marbertv2", "camelbert-da", "arabert", "sudabert", "sudabert-v2"]
LABEL2ID = {"ARA": 0, "SD": 1}
ID2LABEL = {0: "ARA", 1: "SD"}
MAX_LENGTH = 128


def log(message, level="INFO"):
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    print(f"[{timestamp}] [{level}] {message}")
    sys.stdout.flush()


def load_test_data(filepath):
    with open(filepath, 'r', encoding='utf-8') as f:
        data = json.load(f)
    log(f"Loaded {len(data)} test samples from {filepath}")
    return data


def evaluate_model(model_path, tokenizer_path, test_data, device):
    """Evaluate a trained model on test data."""
    
    # Load model and tokenizer
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_path)
    model = AutoModelForSequenceClassification.from_pretrained(model_path)
    model.to(device)
    model.eval()
    
    predictions = []
    labels = []
    
    with torch.no_grad():
        for item in test_data:
            # Tokenize
            inputs = tokenizer(
                item['text'],
                truncation=True,
                padding='max_length',
                max_length=MAX_LENGTH,
                return_tensors='pt'
            )
            inputs = {k: v.to(device) for k, v in inputs.items()}
            
            # Predict
            outputs = model(**inputs)
            pred = torch.argmax(outputs.logits, dim=-1).item()
            
            predictions.append(pred)
            labels.append(LABEL2ID[item['label']])
    
    # Calculate metrics
    accuracy = accuracy_score(labels, predictions)
    f1_macro = f1_score(labels, predictions, average='macro')
    f1_per_class = f1_score(labels, predictions, average=None)
    precision = precision_score(labels, predictions, average='macro')
    recall = recall_score(labels, predictions, average='macro')
    conf_matrix = confusion_matrix(labels, predictions).tolist()
    report = classification_report(labels, predictions, target_names=["ARA", "SD"], output_dict=True)
    
    return {
        "accuracy": float(accuracy),
        "f1_macro": float(f1_macro),
        "f1_ARA": float(f1_per_class[0]),
        "f1_SD": float(f1_per_class[1]),
        "precision_macro": float(precision),
        "recall_macro": float(recall),
        "confusion_matrix": conf_matrix,
        "classification_report": report,
    }


def run_cross_corpus_evaluation(train_dataset, test_dataset, gpu_id=0):
    """
    Evaluate models trained on train_dataset using test_dataset's test set.
    
    Args:
        train_dataset: 'QADI' or 'NADI' - where models were trained
        test_dataset: 'QADI' or 'NADI' - where to test
        gpu_id: GPU to use
    """
    
    log("=" * 70)
    log(f"CROSS-CORPUS EVALUATION: {train_dataset}-trained → {test_dataset}-test")
    log("=" * 70)
    
    os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu_id)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    log(f"Using device: {device} (GPU {gpu_id})")
    
    # Paths
    models_dir = f"results/binary_classification/{train_dataset}-Binary"
    test_file = f"data/splits/Binary-Classification-Balanced/{test_dataset}-Binary_test.json"
    output_dir = f"results/binary_classification/cross_corpus/{train_dataset}_to_{test_dataset}"
    
    os.makedirs(output_dir, exist_ok=True)
    
    # Load test data
    test_data = load_test_data(test_file)
    test_dist = Counter([x['label'] for x in test_data])
    log(f"Test distribution: {dict(test_dist)}")
    
    # Evaluate each model
    all_results = []
    
    for model_name in MODELS:
        log(f"\n{'='*50}")
        log(f"Evaluating {model_name}")
        log(f"{'='*50}")
        
        model_path = os.path.join(models_dir, model_name, "best_model")
        
        if not os.path.exists(model_path):
            log(f"Model not found: {model_path}", "ERROR")
            continue
        
        start_time = datetime.now()
        
        try:
            metrics = evaluate_model(model_path, model_path, test_data, device)
            eval_time = (datetime.now() - start_time).total_seconds()
            
            result = {
                "model_name": model_name,
                "train_dataset": train_dataset,
                "test_dataset": test_dataset,
                "eval_time_seconds": eval_time,
                "test_samples": len(test_data),
                "metrics": metrics,
            }
            
            all_results.append(result)
            
            log(f"  Accuracy: {metrics['accuracy']:.4f}")
            log(f"  F1 Macro: {metrics['f1_macro']:.4f}")
            log(f"  F1 SD:    {metrics['f1_SD']:.4f}")
            log(f"  F1 ARA:   {metrics['f1_ARA']:.4f}")
            log(f"  Time:     {eval_time:.2f}s")
            
            # Save individual result
            with open(os.path.join(output_dir, f"{model_name}_results.json"), 'w') as f:
                json.dump(result, f, indent=2)
                
        except Exception as e:
            log(f"Error evaluating {model_name}: {e}", "ERROR")
            continue
        
        # Clear GPU memory
        torch.cuda.empty_cache()
    
    # Save summary
    log("\n" + "=" * 70)
    log("CROSS-CORPUS EVALUATION COMPLETE - SUMMARY")
    log("=" * 70)
    log(f"Train: {train_dataset}-Binary → Test: {test_dataset}-Binary")
    log("-" * 70)
    
    summary = {
        "train_dataset": train_dataset,
        "test_dataset": test_dataset,
        "test_samples": len(test_data),
        "test_distribution": dict(test_dist),
        "results": []
    }
    
    for r in all_results:
        m = r['metrics']
        log(f"{r['model_name']:15} | Acc: {m['accuracy']:.4f} | F1: {m['f1_macro']:.4f} | F1_SD: {m['f1_SD']:.4f} | F1_ARA: {m['f1_ARA']:.4f}")
        summary["results"].append({
            "model": r["model_name"],
            "accuracy": m["accuracy"],
            "f1_macro": m["f1_macro"],
            "f1_SD": m["f1_SD"],
            "f1_ARA": m["f1_ARA"],
        })
    
    summary_path = os.path.join(output_dir, "summary.json")
    with open(summary_path, 'w') as f:
        json.dump(summary, f, indent=2)
    
    log(f"\nSummary saved to {summary_path}")
    
    return all_results


def main():
    log("=" * 70)
    log("CROSS-CORPUS EVALUATION - BERT BINARY CLASSIFICATION")
    log("=" * 70)
    
    # Experiment 1: QADI-trained models → NADI test
    log("\n\n")
    results_qadi_to_nadi = run_cross_corpus_evaluation("QADI", "NADI", gpu_id=0)
    
    # Experiment 2: NADI-trained models → QADI test
    log("\n\n")
    results_nadi_to_qadi = run_cross_corpus_evaluation("NADI", "QADI", gpu_id=0)
    
    # Final comparison
    log("\n\n" + "=" * 70)
    log("FINAL CROSS-CORPUS COMPARISON")
    log("=" * 70)
    
    log("\nQADI-trained → NADI-test:")
    for r in results_qadi_to_nadi:
        log(f"  {r['model_name']:15} | F1: {r['metrics']['f1_macro']:.4f}")
    
    log("\nNADI-trained → QADI-test:")
    for r in results_nadi_to_qadi:
        log(f"  {r['model_name']:15} | F1: {r['metrics']['f1_macro']:.4f}")
    
    log("\n" + "=" * 70)
    log("ALL CROSS-CORPUS EVALUATIONS COMPLETE")
    log("=" * 70)


if __name__ == "__main__":
    main()
