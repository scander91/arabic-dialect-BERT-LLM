#!/usr/bin/env python3
"""
BERT Sentiment Analysis on Sudanese Sentiment Dataset
Models: MARBERT, MARBERTv2, CAMeLBERT-DA, AraBERT, SudaBERT, SudaBERT-v2
"""

import os
import json
import torch
import numpy as np
from datetime import datetime
from pathlib import Path
from collections import Counter

from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    Trainer,
    TrainingArguments,
    EarlyStoppingCallback
)
from datasets import Dataset
from sklearn.metrics import f1_score, accuracy_score, classification_report, confusion_matrix

# ============================================
# CONFIGURATION
# ============================================

MODELS = {
    "marbert": "UBC-NLP/MARBERT",
    "marbertv2": "UBC-NLP/MARBERTv2",
    "camelbert-da": "CAMeL-Lab/bert-base-arabic-camelbert-da",
    "arabert": "aubmindlab/bert-base-arabertv02",
    "sudabert": "Enigma-for-AI/bert-base-sudabert",
    "sudabert-v2": "models/sudabert_v2/sudabert_v2",
}

LABELS = ["NEGATIVE", "OBJECTIVE", "POSITIVE"]
LABEL2ID = {label: i for i, label in enumerate(LABELS)}
ID2LABEL = {i: label for i, label in enumerate(LABELS)}

DATA_DIR = Path("data/splits/Sudanese-Sentiment")
OUTPUT_DIR = Path("results/sentiment_bert_llm_comparison")

# Training config
NUM_EPOCHS = 3
BATCH_SIZE = 16
LEARNING_RATE = 2e-5
MAX_LENGTH = 128
SEED = 42

# ============================================
# HELPER FUNCTIONS
# ============================================

def load_data():
    """Load train and test data"""
    print("Loading data...")
    
    with open(DATA_DIR / "train.json") as f:
        train_data = json.load(f)
    
    with open(DATA_DIR / "test.json") as f:
        test_data = json.load(f)
    
    print(f"  Train: {len(train_data)} samples")
    print(f"  Test: {len(test_data)} samples")
    
    return train_data, test_data


def compute_class_weights(train_data):
    """Compute class weights for imbalanced data"""
    labels = [x['label'] for x in train_data]
    counts = Counter(labels)
    total = len(labels)
    
    weights = {}
    for label in LABELS:
        weights[label] = total / (len(LABELS) * counts[label])
    
    print(f"  Class weights: {weights}")
    
    # Convert to tensor in label order
    weight_tensor = torch.tensor([weights[label] for label in LABELS], dtype=torch.float32)
    return weight_tensor


def compute_metrics(eval_pred):
    """Compute metrics for evaluation"""
    predictions, labels = eval_pred
    predictions = np.argmax(predictions, axis=-1)
    
    acc = accuracy_score(labels, predictions)
    f1_macro = f1_score(labels, predictions, average='macro')
    f1_weighted = f1_score(labels, predictions, average='weighted')
    f1_per_class = f1_score(labels, predictions, average=None)
    
    return {
        'accuracy': acc,
        'macro_f1': f1_macro,
        'weighted_f1': f1_weighted,
        'f1_negative': f1_per_class[0],
        'f1_objective': f1_per_class[1],
        'f1_positive': f1_per_class[2],
    }


class WeightedTrainer(Trainer):
    """Trainer with weighted loss for imbalanced data"""
    
    def __init__(self, class_weights=None, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.class_weights = class_weights
    
    def compute_loss(self, model, inputs, return_outputs=False, **kwargs):
        labels = inputs.pop("labels")
        outputs = model(**inputs)
        logits = outputs.logits
        
        if self.class_weights is not None:
            weight = self.class_weights.to(logits.device)
            loss_fn = torch.nn.CrossEntropyLoss(weight=weight)
        else:
            loss_fn = torch.nn.CrossEntropyLoss()
        
        loss = loss_fn(logits, labels)
        
        return (loss, outputs) if return_outputs else loss


def train_and_evaluate(model_name, model_path, train_data, test_data, class_weights):
    """Train and evaluate a single model"""
    
    print(f"\n{'='*60}")
    print(f"MODEL: {model_name}")
    print(f"{'='*60}")
    
    result = {
        'model_name': model_name,
        'model_path': model_path,
        'timestamp': datetime.now().isoformat(),
    }
    
    try:
        # Load tokenizer and model
        print(f"Loading {model_name}...")
        tokenizer = AutoTokenizer.from_pretrained(model_path)
        model = AutoModelForSequenceClassification.from_pretrained(
            model_path,
            num_labels=3,
            label2id=LABEL2ID,
            id2label=ID2LABEL,
        )
        print(f"  Model loaded successfully")
        
        # Prepare datasets
        def preprocess(examples):
            return tokenizer(
                examples['text'],
                truncation=True,
                max_length=MAX_LENGTH,
                padding='max_length'
            )
        
        # Convert to Dataset format
        train_texts = [x['text'] for x in train_data]
        train_labels = [LABEL2ID[x['label']] for x in train_data]
        test_texts = [x['text'] for x in test_data]
        test_labels = [LABEL2ID[x['label']] for x in test_data]
        
        train_dataset = Dataset.from_dict({'text': train_texts, 'label': train_labels})
        test_dataset = Dataset.from_dict({'text': test_texts, 'label': test_labels})
        
        train_dataset = train_dataset.map(preprocess, batched=True)
        test_dataset = test_dataset.map(preprocess, batched=True)
        
        train_dataset.set_format('torch', columns=['input_ids', 'attention_mask', 'label'])
        test_dataset.set_format('torch', columns=['input_ids', 'attention_mask', 'label'])
        
        # Training arguments
        model_output_dir = OUTPUT_DIR / f"bert_{model_name}"
        
        training_args = TrainingArguments(
            output_dir=str(model_output_dir),
            num_train_epochs=NUM_EPOCHS,
            per_device_train_batch_size=BATCH_SIZE,
            per_device_eval_batch_size=BATCH_SIZE * 2,
            warmup_ratio=0.1,
            weight_decay=0.01,
            learning_rate=LEARNING_RATE,
            eval_strategy="epoch",
            save_strategy="epoch",
            load_best_model_at_end=True,
            metric_for_best_model="macro_f1",
            greater_is_better=True,
            logging_steps=50,
            seed=SEED,
            fp16=True,
            report_to="none",
        )
        
        # Trainer
        trainer = WeightedTrainer(
            class_weights=class_weights,
            model=model,
            args=training_args,
            train_dataset=train_dataset,
            eval_dataset=test_dataset,
            compute_metrics=compute_metrics,
            callbacks=[EarlyStoppingCallback(early_stopping_patience=2)]
        )
        
        # Train
        print(f"Training {model_name}...")
        train_result = trainer.train()
        result['train_time'] = train_result.metrics.get('train_runtime', 0)
        print(f"  Training completed in {result['train_time']:.1f} seconds")
        
        # Evaluate
        print(f"Evaluating {model_name}...")
        eval_result = trainer.evaluate()
        
        result['accuracy'] = eval_result['eval_accuracy']
        result['macro_f1'] = eval_result['eval_macro_f1']
        result['weighted_f1'] = eval_result['eval_weighted_f1']
        result['f1_negative'] = eval_result['eval_f1_negative']
        result['f1_objective'] = eval_result['eval_f1_objective']
        result['f1_positive'] = eval_result['eval_f1_positive']
        
        print(f"\n  Results for {model_name}:")
        print(f"    Accuracy:  {result['accuracy']:.4f}")
        print(f"    Macro-F1:  {result['macro_f1']:.4f}")
        print(f"    F1-NEG:    {result['f1_negative']:.4f}")
        print(f"    F1-OBJ:    {result['f1_objective']:.4f}")
        print(f"    F1-POS:    {result['f1_positive']:.4f}")
        
        # Get predictions for confusion matrix
        predictions = trainer.predict(test_dataset)
        preds = np.argmax(predictions.predictions, axis=-1)
        
        result['confusion_matrix'] = confusion_matrix(test_labels, preds).tolist()
        result['classification_report'] = classification_report(
            test_labels, preds, target_names=LABELS, output_dict=True
        )
        
        result['status'] = 'success'
        
        # Save model
        trainer.save_model(str(model_output_dir / "best_model"))
        tokenizer.save_pretrained(str(model_output_dir / "best_model"))
        print(f"  Model saved to {model_output_dir}/best_model")
        
        # Clean up GPU memory
        del model, trainer
        torch.cuda.empty_cache()
        
    except Exception as e:
        print(f"  ERROR: {e}")
        result['status'] = 'error'
        result['error'] = str(e)
        import traceback
        result['traceback'] = traceback.format_exc()
    
    return result


def main():
    """Main function"""
    print("="*60)
    print("BERT SENTIMENT ANALYSIS EXPERIMENT")
    print(f"Started: {datetime.now().isoformat()}")
    print("="*60)
    
    # Create output directory
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    
    # Load data
    train_data, test_data = load_data()
    
    # Compute class weights
    class_weights = compute_class_weights(train_data)
    
    # Run experiments
    all_results = []
    
    for model_name, model_path in MODELS.items():
        result = train_and_evaluate(
            model_name=model_name,
            model_path=model_path,
            train_data=train_data,
            test_data=test_data,
            class_weights=class_weights
        )
        all_results.append(result)
        
        # Save intermediate results
        with open(OUTPUT_DIR / "bert_results.json", 'w') as f:
            json.dump(all_results, f, indent=2, ensure_ascii=False)
        print(f"  Results saved to {OUTPUT_DIR}/bert_results.json")
    
    # Print summary
    print("\n" + "="*60)
    print("SUMMARY")
    print("="*60)
    print(f"{'Model':<20} {'Acc':>8} {'Macro-F1':>10} {'Status':>10}")
    print("-"*60)
    
    for r in all_results:
        if r['status'] == 'success':
            print(f"{r['model_name']:<20} {r['accuracy']:>8.4f} {r['macro_f1']:>10.4f} {'OK':>10}")
        else:
            print(f"{r['model_name']:<20} {'N/A':>8} {'N/A':>10} {'FAILED':>10}")
    
    print("\n" + "="*60)
    print(f"Completed: {datetime.now().isoformat()}")
    print("="*60)


if __name__ == "__main__":
    main()
