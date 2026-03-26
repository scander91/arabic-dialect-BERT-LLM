#!/usr/bin/env python3
"""
Verify Cross-Corpus Evaluation (QADI → NADI)
Check if MARBERT, CAMeLBERT-DA, and SudaBERT-v2 really produce identical predictions
"""

import os
import json
import torch
import numpy as np
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix
from datetime import datetime

# Set GPU
os.environ["CUDA_VISIBLE_DEVICES"] = "1"

# Paths
BASE_DIR = os.path.expanduser("~/sudanese_dialect_project")
MODELS_DIR = f"{BASE_DIR}/results/binary_classification/QADI-Binary"
TEST_DATA = f"{BASE_DIR}/data/splits/Binary-Classification-Balanced/NADI-Binary_test.json"
OUTPUT_DIR = f"{BASE_DIR}/results/binary_classification/cross_corpus/QADI_to_NADI_verified"

os.makedirs(OUTPUT_DIR, exist_ok=True)

# Models to verify
MODELS = [
    "marbert",
    "marbertv2", 
    "camelbert-da",
    "arabert",
    "sudabert",
    "sudabert-v2"
]

def load_test_data(filepath):
    with open(filepath, 'r', encoding='utf-8') as f:
        data = json.load(f)
    texts = [item['text'] for item in data]
    labels = [item['label'] for item in data]
    return texts, labels

def evaluate_model(model_name, texts, true_labels):
    print(f"\n{'='*60}")
    print(f"Evaluating: {model_name}")
    print(f"{'='*60}")
    
    model_path = f"{MODELS_DIR}/{model_name}/best_model"
    
    if not os.path.exists(model_path):
        print(f"ERROR: Model path not found: {model_path}")
        return None, None
    
    # Load model and tokenizer
    print(f"Loading model from: {model_path}")
    tokenizer = AutoTokenizer.from_pretrained(model_path)
    model = AutoModelForSequenceClassification.from_pretrained(model_path)
    model.to("cuda")
    model.eval()
    
    # Get predictions
    predictions = []
    batch_size = 32
    
    print(f"Running inference on {len(texts)} samples...")
    start_time = datetime.now()
    
    with torch.no_grad():
        for i in range(0, len(texts), batch_size):
            batch_texts = texts[i:i+batch_size]
            inputs = tokenizer(
                batch_texts, 
                padding=True, 
                truncation=True, 
                max_length=128, 
                return_tensors="pt"
            ).to("cuda")
            
            outputs = model(**inputs)
            preds = torch.argmax(outputs.logits, dim=1).cpu().numpy()
            predictions.extend(preds)
    
    eval_time = (datetime.now() - start_time).total_seconds()
    print(f"Inference time: {eval_time:.2f} seconds")
    
    # Convert labels to numeric
    label_map = {"ARA": 0, "SD": 1}
    true_numeric = [label_map[l] for l in true_labels]
    
    # Calculate metrics
    accuracy = accuracy_score(true_numeric, predictions)
    f1_macro = f1_score(true_numeric, predictions, average='macro')
    f1_per_class = f1_score(true_numeric, predictions, average=None)
    cm = confusion_matrix(true_numeric, predictions)
    
    print(f"Accuracy: {accuracy:.4f} ({accuracy*100:.2f}%)")
    print(f"F1 Macro: {f1_macro:.4f}")
    print(f"F1 ARA:   {f1_per_class[0]:.4f}")
    print(f"F1 SD:    {f1_per_class[1]:.4f}")
    print(f"Confusion Matrix:\n{cm}")
    
    # Save results
    results = {
        "model_name": model_name,
        "train_dataset": "QADI",
        "test_dataset": "NADI",
        "eval_time_seconds": eval_time,
        "test_samples": len(texts),
        "metrics": {
            "accuracy": float(accuracy),
            "f1_macro": float(f1_macro),
            "f1_ARA": float(f1_per_class[0]),
            "f1_SD": float(f1_per_class[1]),
            "confusion_matrix": cm.tolist()
        },
        "timestamp": datetime.now().isoformat()
    }
    
    output_path = f"{OUTPUT_DIR}/{model_name}_results.json"
    with open(output_path, 'w') as f:
        json.dump(results, f, indent=2)
    print(f"Results saved to: {output_path}")
    
    # Clean up GPU memory
    del model
    torch.cuda.empty_cache()
    
    return predictions, results

def main():
    print("="*60)
    print("CROSS-CORPUS VERIFICATION: QADI → NADI")
    print("="*60)
    
    # Load test data
    print(f"\nLoading test data from: {TEST_DATA}")
    texts, labels = load_test_data(TEST_DATA)
    print(f"Loaded {len(texts)} test samples")
    print(f"Label distribution: {dict(zip(*np.unique(labels, return_counts=True)))}")
    
    # Evaluate all models
    all_predictions = {}
    all_results = {}
    
    for model_name in MODELS:
        preds, results = evaluate_model(model_name, texts, labels)
        if preds is not None:
            all_predictions[model_name] = preds
            all_results[model_name] = results
    
    # Compare predictions between models
    print("\n" + "="*60)
    print("PREDICTION COMPARISON")
    print("="*60)
    
    model_names = list(all_predictions.keys())
    for i, m1 in enumerate(model_names):
        for m2 in model_names[i+1:]:
            preds1 = np.array(all_predictions[m1])
            preds2 = np.array(all_predictions[m2])
            identical = np.sum(preds1 == preds2)
            pct = identical / len(preds1) * 100
            print(f"{m1} vs {m2}: {identical}/{len(preds1)} identical ({pct:.1f}%)")
    
    # Check specifically the suspicious trio
    print("\n" + "="*60)
    print("SUSPICIOUS TRIO CHECK (MARBERT, CAMeLBERT-DA, SudaBERT-v2)")
    print("="*60)
    
    trio = ["marbert", "camelbert-da", "sudabert-v2"]
    if all(m in all_predictions for m in trio):
        p1 = np.array(all_predictions["marbert"])
        p2 = np.array(all_predictions["camelbert-da"])
        p3 = np.array(all_predictions["sudabert-v2"])
        
        all_same = np.sum((p1 == p2) & (p2 == p3))
        print(f"All three identical: {all_same}/{len(p1)} samples ({all_same/len(p1)*100:.1f}%)")
        
        if all_same == len(p1):
            print("⚠️  WARNING: All three models produce IDENTICAL predictions!")
            print("   This suggests a potential bug in the original evaluation.")
        else:
            print("✅ Models produce DIFFERENT predictions (original results may be buggy)")
    
    # Save summary
    summary = {
        "verification_timestamp": datetime.now().isoformat(),
        "test_samples": len(texts),
        "results": {m: {
            "accuracy": r["metrics"]["accuracy"],
            "f1_macro": r["metrics"]["f1_macro"],
            "f1_SD": r["metrics"]["f1_SD"],
            "f1_ARA": r["metrics"]["f1_ARA"]
        } for m, r in all_results.items()}
    }
    
    summary_path = f"{OUTPUT_DIR}/verification_summary.json"
    with open(summary_path, 'w') as f:
        json.dump(summary, f, indent=2)
    print(f"\nSummary saved to: {summary_path}")
    
    print("\n" + "="*60)
    print("VERIFICATION COMPLETE")
    print("="*60)

if __name__ == "__main__":
    main()
