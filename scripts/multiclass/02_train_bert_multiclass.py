#!/usr/bin/env python3
"""
BERT Multi-class Classification Training Script
Fine-tunes 6 BERT models on 18-dialect classification.

Author: Research Team
Date: January 2026
"""

import json
import os
import sys
import argparse
import torch
import numpy as np
from datetime import datetime
from collections import Counter
from sklearn.metrics import accuracy_score, f1_score, classification_report, confusion_matrix
from transformers import (
    AutoTokenizer, 
    AutoModelForSequenceClassification,
    TrainingArguments,
    Trainer,
    EarlyStoppingCallback,
    set_seed
)
from datasets import Dataset
import warnings
warnings.filterwarnings("ignore")

# Configuration
RANDOM_SEED = 42
set_seed(RANDOM_SEED)

MODELS = {
    "marbert": "UBC-NLP/MARBERT",
    "marbertv2": "UBC-NLP/MARBERTv2", 
    "camelbert-da": "CAMeL-Lab/bert-base-arabic-camelbert-da",
    "arabert": "aubmindlab/bert-base-arabertv02",
    "sudabert": "Enigma-for-AI/bert-base-sudabert",
    "sudabert-v2": "models/sudabert_v2/sudabert_v2",
}

# 18 QADI dialects
LABELS = ["AE", "BH", "DZ", "EG", "IQ", "JO", "KW", "LB", "LY", "MA", "OM", "PL", "QA", "SA", "SD", "SY", "TN", "YE"]
LABEL2ID = {label: i for i, label in enumerate(LABELS)}
ID2LABEL = {i: label for i, label in enumerate(LABELS)}

TRAINING_CONFIG = {
    "max_length": 128,
    "batch_size": 32,
    "learning_rate": 2e-5,
    "num_epochs": 5,
    "warmup_ratio": 0.1,
    "weight_decay": 0.01,
    "early_stopping_patience": 2,
    "fp16": True,
}


def log(message, level="INFO"):
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    print(f"[{timestamp}] [{level}] {message}")
    sys.stdout.flush()


def load_dataset_json(filepath):
    with open(filepath, 'r', encoding='utf-8') as f:
        data = json.load(f)
    log(f"Loaded {len(data):,} samples from {filepath}")
    return data


def prepare_dataset(data, tokenizer, max_length):
    texts = [item['text'] for item in data]
    labels = [LABEL2ID[item['label']] for item in data]
    
    encodings = tokenizer(
        texts,
        truncation=True,
        padding='max_length',
        max_length=max_length,
        return_tensors=None
    )
    
    dataset = Dataset.from_dict({
        'input_ids': encodings['input_ids'],
        'attention_mask': encodings['attention_mask'],
        'labels': labels
    })
    
    return dataset


def compute_metrics(eval_pred):
    logits, labels = eval_pred
    predictions = np.argmax(logits, axis=-1)
    
    acc = accuracy_score(labels, predictions)
    f1_macro = f1_score(labels, predictions, average='macro')
    f1_weighted = f1_score(labels, predictions, average='weighted')
    
    # Per-class F1 for SD (index 14)
    f1_per_class = f1_score(labels, predictions, average=None)
    f1_sd = f1_per_class[LABEL2ID['SD']]
    
    return {
        'accuracy': acc,
        'f1_macro': f1_macro,
        'f1_weighted': f1_weighted,
        'f1_SD': f1_sd,
    }


def train_model(model_name, model_path, train_data, val_data, test_data, output_dir, gpu_id=0):
    log(f"{'='*60}")
    log(f"Training {model_name}")
    log(f"Model path: {model_path}")
    log(f"{'='*60}")
    
    os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu_id)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    log(f"Using device: {device} (GPU {gpu_id})")
    
    # Load tokenizer and model
    log(f"Loading tokenizer and model...")
    try:
        tokenizer = AutoTokenizer.from_pretrained(model_path)
        model = AutoModelForSequenceClassification.from_pretrained(
            model_path,
            num_labels=len(LABELS),
            id2label=ID2LABEL,
            label2id=LABEL2ID,
            ignore_mismatched_sizes=True
        )
        log(f"Model loaded successfully")
    except Exception as e:
        log(f"Error loading model: {e}", "ERROR")
        return None
    
    # Prepare datasets
    log("Preparing datasets...")
    train_dataset = prepare_dataset(train_data, tokenizer, TRAINING_CONFIG["max_length"])
    val_dataset = prepare_dataset(val_data, tokenizer, TRAINING_CONFIG["max_length"])
    test_dataset = prepare_dataset(test_data, tokenizer, TRAINING_CONFIG["max_length"])
    
    log(f"Train: {len(train_dataset):,}, Val: {len(val_dataset):,}, Test: {len(test_dataset):,}")
    
    # Training arguments
    model_output_dir = os.path.join(output_dir, model_name)
    os.makedirs(model_output_dir, exist_ok=True)
    
    training_args = TrainingArguments(
        output_dir=model_output_dir,
        num_train_epochs=TRAINING_CONFIG["num_epochs"],
        per_device_train_batch_size=TRAINING_CONFIG["batch_size"],
        per_device_eval_batch_size=TRAINING_CONFIG["batch_size"] * 2,
        learning_rate=TRAINING_CONFIG["learning_rate"],
        warmup_ratio=TRAINING_CONFIG["warmup_ratio"],
        weight_decay=TRAINING_CONFIG["weight_decay"],
        eval_strategy="epoch",
        save_strategy="epoch",
        load_best_model_at_end=True,
        metric_for_best_model="f1_macro",
        greater_is_better=True,
        save_total_limit=2,
        fp16=TRAINING_CONFIG["fp16"] and torch.cuda.is_available(),
        logging_dir=os.path.join(model_output_dir, "logs"),
        logging_steps=500,
        report_to="none",
        seed=RANDOM_SEED,
        dataloader_num_workers=4,
    )
    
    # Trainer
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=val_dataset,
        compute_metrics=compute_metrics,
        callbacks=[EarlyStoppingCallback(early_stopping_patience=TRAINING_CONFIG["early_stopping_patience"])]
    )
    
    # Train
    log("Starting training...")
    start_time = datetime.now()
    
    try:
        trainer.train()
    except Exception as e:
        log(f"Training error: {e}", "ERROR")
        return None
    
    train_time = (datetime.now() - start_time).total_seconds()
    log(f"Training completed in {train_time:.2f}s ({train_time/60:.2f} min)")
    
    # Evaluate on TEST set
    log("Evaluating on test set...")
    test_results = trainer.evaluate(test_dataset)
    
    # Get predictions for detailed analysis
    predictions = trainer.predict(test_dataset)
    preds = np.argmax(predictions.predictions, axis=-1)
    labels = predictions.label_ids
    
    # Per-class F1
    f1_per_class = f1_score(labels, preds, average=None)
    per_class_f1 = {ID2LABEL[i]: float(f1_per_class[i]) for i in range(len(LABELS))}
    
    # Classification report
    report = classification_report(labels, preds, target_names=LABELS, output_dict=True)
    conf_matrix = confusion_matrix(labels, preds).tolist()
    
    # Save results
    results = {
        "model_name": model_name,
        "model_path": model_path,
        "train_time_seconds": train_time,
        "train_time_minutes": train_time / 60,
        "train_samples": len(train_dataset),
        "val_samples": len(val_dataset),
        "test_samples": len(test_dataset),
        "num_classes": len(LABELS),
        "metrics": {
            "accuracy": float(test_results["eval_accuracy"]),
            "f1_macro": float(test_results["eval_f1_macro"]),
            "f1_weighted": float(test_results["eval_f1_weighted"]),
            "f1_SD": float(test_results["eval_f1_SD"]),
        },
        "per_class_f1": per_class_f1,
        "classification_report": report,
        "confusion_matrix": conf_matrix,
        "config": TRAINING_CONFIG,
    }
    
    results_path = os.path.join(model_output_dir, "results.json")
    with open(results_path, 'w') as f:
        json.dump(results, f, indent=2)
    
    log(f"Results saved to {results_path}")
    log(f"  Accuracy:  {results['metrics']['accuracy']:.4f}")
    log(f"  F1 Macro:  {results['metrics']['f1_macro']:.4f}")
    log(f"  F1 SD:     {results['metrics']['f1_SD']:.4f}")
    
    # Save best model
    best_model_path = os.path.join(model_output_dir, "best_model")
    trainer.save_model(best_model_path)
    tokenizer.save_pretrained(best_model_path)
    log(f"Best model saved to {best_model_path}")
    
    # Clean up
    del model, trainer
    torch.cuda.empty_cache()
    
    return results


def main():
    parser = argparse.ArgumentParser(description="Train BERT for multi-class dialect classification")
    parser.add_argument("--dataset", type=str, required=True, choices=["baseline", "augmented"],
                        help="Dataset to train on")
    parser.add_argument("--models", type=str, nargs="+", default=list(MODELS.keys()),
                        help="Models to train")
    parser.add_argument("--gpu", type=int, default=0, help="GPU ID")
    parser.add_argument("--output_dir", type=str, default="results/multiclass",
                        help="Output directory")
    args = parser.parse_args()
    
    log("=" * 70)
    log("BERT MULTI-CLASS CLASSIFICATION TRAINING")
    log("=" * 70)
    log(f"Dataset: {args.dataset}")
    log(f"Models: {args.models}")
    log(f"GPU: {args.gpu}")
    
    # Data paths
    if args.dataset == "baseline":
        data_dir = "data/splits/Multiclass-Baseline"
    else:
        data_dir = "data/splits/Multiclass-Augmented"
    
    train_data = load_dataset_json(os.path.join(data_dir, "train.json"))
    val_data = load_dataset_json(os.path.join(data_dir, "val.json"))
    test_data = load_dataset_json(os.path.join(data_dir, "test.json"))
    
    # Check distribution
    train_dist = Counter([x['label'] for x in train_data])
    log(f"Train SD: {train_dist['SD']:,} ({train_dist['SD']/len(train_data)*100:.2f}%)")
    
    # Output directory
    output_dir = os.path.join(args.output_dir, f"multiclass-{args.dataset}")
    os.makedirs(output_dir, exist_ok=True)
    
    # Train models
    all_results = []
    for model_name in args.models:
        if model_name not in MODELS:
            log(f"Unknown model: {model_name}", "WARN")
            continue
        
        results = train_model(
            model_name, MODELS[model_name],
            train_data, val_data, test_data,
            output_dir, args.gpu
        )
        
        if results:
            all_results.append(results)
        
        torch.cuda.empty_cache()
    
    # Summary
    log("\n" + "=" * 70)
    log("TRAINING COMPLETE - SUMMARY")
    log("=" * 70)
    
    summary = {
        "dataset": args.dataset,
        "train_samples": len(train_data),
        "test_samples": len(test_data),
        "num_classes": len(LABELS),
        "models": []
    }
    
    for r in all_results:
        m = r['metrics']
        log(f"{r['model_name']:15} | Acc: {m['accuracy']:.4f} | F1: {m['f1_macro']:.4f} | F1_SD: {m['f1_SD']:.4f} | Time: {r['train_time_minutes']:.1f}min")
        summary["models"].append({
            "name": r["model_name"],
            "accuracy": m["accuracy"],
            "f1_macro": m["f1_macro"],
            "f1_SD": m["f1_SD"],
            "train_time_minutes": r["train_time_minutes"],
        })
    
    summary_path = os.path.join(output_dir, "summary.json")
    with open(summary_path, 'w') as f:
        json.dump(summary, f, indent=2)
    log(f"\nSummary saved to {summary_path}")


if __name__ == "__main__":
    main()
