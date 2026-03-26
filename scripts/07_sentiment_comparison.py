#!/usr/bin/env python3
"""
Compare SudaBERT vs SudaBERT-v2 on Sudanese Sentiment Dataset
Based on original SudaBERT paper (ICCCEEE 2020)

Paper results:
- Arabic-BERT: 75.4% acc, 57.7% F1
- SudaBERT:    76.2% acc, 60.6% F1

Fine-tuning setup (from paper):
- Epochs: 3
- Learning rate: 2e-5
- Batch size: 16
- Max sequence length: 128
"""

import os
import json
import logging
import argparse
from pathlib import Path
from datetime import datetime

import torch
import numpy as np
from torch.utils.data import Dataset, DataLoader
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    Trainer,
    TrainingArguments,
    set_seed
)
from sklearn.metrics import accuracy_score, f1_score, classification_report
import warnings
warnings.filterwarnings('ignore')

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

# Paper fine-tuning config
CONFIG = {
    'epochs': 3,
    'learning_rate': 2e-5,
    'batch_size': 16,
    'max_length': 128,
}

LABEL2ID = {'NEGATIVE': 0, 'POSITIVE': 1, 'OBJECTIVE': 2}
ID2LABEL = {v: k for k, v in LABEL2ID.items()}


class SentimentDataset(Dataset):
    def __init__(self, data, tokenizer, max_length=128):
        self.data = data
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        item = self.data[idx]
        encoding = self.tokenizer(
            item['text'],
            truncation=True,
            max_length=self.max_length,
            padding='max_length',
            return_tensors='pt'
        )
        return {
            'input_ids': encoding['input_ids'].squeeze(),
            'attention_mask': encoding['attention_mask'].squeeze(),
            'labels': torch.tensor(LABEL2ID[item['label']])
        }


def compute_metrics(eval_pred):
    predictions, labels = eval_pred
    predictions = np.argmax(predictions, axis=1)
    
    accuracy = accuracy_score(labels, predictions)
    macro_f1 = f1_score(labels, predictions, average='macro')
    
    return {
        'accuracy': accuracy,
        'macro_f1': macro_f1,
    }


def train_and_evaluate(model_path, model_name, train_data, test_data, output_dir, device):
    """Train and evaluate a model on sentiment dataset."""
    
    logger.info("="*70)
    logger.info(f"MODEL: {model_name}")
    logger.info(f"Path: {model_path}")
    logger.info("="*70)
    
    # Load tokenizer and model
    logger.info("Loading tokenizer and model...")
    tokenizer = AutoTokenizer.from_pretrained(model_path)
    model = AutoModelForSequenceClassification.from_pretrained(
        model_path,
        num_labels=3,
        id2label=ID2LABEL,
        label2id=LABEL2ID
    )
    
    logger.info(f"Parameters: {model.num_parameters():,}")
    
    # Create datasets
    train_dataset = SentimentDataset(train_data, tokenizer, CONFIG['max_length'])
    test_dataset = SentimentDataset(test_data, tokenizer, CONFIG['max_length'])
    
    logger.info(f"Train samples: {len(train_dataset)}")
    logger.info(f"Test samples: {len(test_dataset)}")
    
    # Training arguments (matching paper)
    model_output_dir = output_dir / model_name
    model_output_dir.mkdir(parents=True, exist_ok=True)
    
    training_args = TrainingArguments(
        output_dir=str(model_output_dir / 'checkpoints'),
        num_train_epochs=CONFIG['epochs'],
        per_device_train_batch_size=CONFIG['batch_size'],
        per_device_eval_batch_size=CONFIG['batch_size'],
        learning_rate=CONFIG['learning_rate'],
        warmup_ratio=0.1,
        weight_decay=0.01,
        logging_dir=str(model_output_dir / 'logs'),
        logging_steps=50,
        eval_strategy='epoch',
        save_strategy='epoch',
        load_best_model_at_end=True,
        metric_for_best_model='macro_f1',
        greater_is_better=True,
        fp16=True,
        seed=42,
        report_to=[],
    )
    
    # Trainer
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=test_dataset,
        compute_metrics=compute_metrics,
    )
    
    # Train
    logger.info("Training...")
    logger.info(f"Config: epochs={CONFIG['epochs']}, lr={CONFIG['learning_rate']}, batch={CONFIG['batch_size']}")
    
    train_result = trainer.train()
    
    # Evaluate
    logger.info("Evaluating...")
    eval_result = trainer.evaluate()
    
    # Get predictions for detailed report
    predictions = trainer.predict(test_dataset)
    preds = np.argmax(predictions.predictions, axis=1)
    labels = [LABEL2ID[item['label']] for item in test_data]
    
    # Classification report
    report = classification_report(labels, preds, target_names=['NEGATIVE', 'POSITIVE', 'OBJECTIVE'])
    
    # Results
    results = {
        'model_name': model_name,
        'model_path': model_path,
        'accuracy': eval_result['eval_accuracy'],
        'macro_f1': eval_result['eval_macro_f1'],
        'train_samples': len(train_data),
        'test_samples': len(test_data),
        'config': CONFIG,
        'classification_report': report,
        'timestamp': datetime.now().isoformat()
    }
    
    # Save results
    with open(model_output_dir / 'results.json', 'w') as f:
        json.dump(results, f, indent=2, default=str)
    
    logger.info("\n" + "="*70)
    logger.info(f"RESULTS: {model_name}")
    logger.info("="*70)
    logger.info(f"Accuracy: {results['accuracy']*100:.2f}%")
    logger.info(f"Macro-F1: {results['macro_f1']*100:.2f}%")
    logger.info("\nClassification Report:")
    logger.info(report)
    
    return results


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--model', type=str, required=True, 
                       choices=['sudabert', 'sudabert_v2', 'arabert', 'all'],
                       help='Model to evaluate')
    parser.add_argument('--data_dir', type=str, default='data/splits/Sudanese-Sentiment')
    parser.add_argument('--output_dir', type=str, default='results/sentiment_comparison')
    parser.add_argument('--gpu', type=int, default=0)
    args = parser.parse_args()
    
    set_seed(42)
    
    # Device
    device = torch.device(f'cuda:{args.gpu}' if torch.cuda.is_available() else 'cpu')
    logger.info(f"Using device: {device}")
    
    # Load data
    data_dir = Path(args.data_dir)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    logger.info(f"Loading data from: {data_dir}")
    
    with open(data_dir / 'train.json', 'r', encoding='utf-8') as f:
        train_data = json.load(f)
    with open(data_dir / 'test.json', 'r', encoding='utf-8') as f:
        test_data = json.load(f)
    
    logger.info(f"Train: {len(train_data)}, Test: {len(test_data)}")
    
    # Models to evaluate
    models = {
        'sudabert': 'Enigma-for-AI/bert-base-sudabert',
        'sudabert_v2': 'models/sudabert_v2/sudabert_v2',
        'arabert': 'aubmindlab/bert-base-arabertv02',
    }
    
    # Select models
    if args.model == 'all':
        models_to_run = models
    else:
        models_to_run = {args.model: models[args.model]}
    
    # Run experiments
    all_results = []
    
    for model_name, model_path in models_to_run.items():
        try:
            results = train_and_evaluate(
                model_path, model_name, train_data, test_data, output_dir, device
            )
            all_results.append(results)
        except Exception as e:
            logger.error(f"Error with {model_name}: {e}")
            import traceback
            traceback.print_exc()
    
    # Summary
    logger.info("\n" + "="*70)
    logger.info("SUMMARY: Comparison with Paper")
    logger.info("="*70)
    
    print(f"\n{'Model':<20} {'Accuracy':>12} {'Macro-F1':>12} {'Source':>15}")
    print("-"*65)
    print(f"{'Arabic-BERT (paper)':<20} {'75.40%':>12} {'57.70%':>12} {'Paper':>15}")
    print(f"{'SudaBERT (paper)':<20} {'76.20%':>12} {'60.60%':>12} {'Paper':>15}")
    print("-"*65)
    
    for r in all_results:
        acc = f"{r['accuracy']*100:.2f}%"
        f1 = f"{r['macro_f1']*100:.2f}%"
        print(f"{r['model_name']:<20} {acc:>12} {f1:>12} {'Our exp':>15}")
    
    print("-"*65)
    
    # Save summary
    summary = {
        'paper_results': {
            'Arabic-BERT': {'accuracy': 0.754, 'macro_f1': 0.577},
            'SudaBERT': {'accuracy': 0.762, 'macro_f1': 0.606},
        },
        'our_results': {r['model_name']: {'accuracy': r['accuracy'], 'macro_f1': r['macro_f1']} 
                       for r in all_results},
        'config': CONFIG,
        'timestamp': datetime.now().isoformat()
    }
    
    with open(output_dir / 'comparison_summary.json', 'w') as f:
        json.dump(summary, f, indent=2)
    
    logger.info(f"\nResults saved to: {output_dir}")


if __name__ == '__main__':
    main()
