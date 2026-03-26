#!/usr/bin/env python3
# =============================================================================
# BERT Experiments for Sudanese Arabic Dialect Classification
# =============================================================================
"""
This script runs comprehensive BERT experiments:
- Multiple BERT models (SudaBERT, MARBERT, CAMeLBERT, AraBERT)
- Multiple datasets (QADI-Original, QADI-Enhanced, NADI-Original, NADI-Enhanced)
- Class imbalance handling (none, class_weights, focal_loss)
- Comparison before/after class imbalance strategies

Author: Research Team
Date: January 2026
"""

import os
import sys
import json
import logging
import argparse
import time
from pathlib import Path
from datetime import datetime
from typing import Dict, List, Optional, Tuple, Any
from collections import Counter

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torch.optim import AdamW
from transformers import get_linear_schedule_with_warmup

from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    AutoConfig,
    set_seed
)
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    confusion_matrix,
    classification_report
)
from tqdm import tqdm
import yaml

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


# =============================================================================
# Custom Dataset
# =============================================================================

class DialectDataset(Dataset):
    """Dataset for dialect classification."""
    
    def __init__(
        self,
        texts: List[str],
        labels: List[int],
        tokenizer,
        max_length: int = 128
    ):
        self.texts = texts
        self.labels = labels
        self.tokenizer = tokenizer
        self.max_length = max_length
    
    def __len__(self):
        return len(self.texts)
    
    def __getitem__(self, idx):
        text = str(self.texts[idx])
        label = self.labels[idx]
        
        encoding = self.tokenizer(
            text,
            truncation=True,
            max_length=self.max_length,
            padding='max_length',
            return_tensors='pt'
        )
        
        return {
            'input_ids': encoding['input_ids'].squeeze(0),
            'attention_mask': encoding['attention_mask'].squeeze(0),
            'labels': torch.tensor(label, dtype=torch.long)
        }


# =============================================================================
# Focal Loss for Class Imbalance
# =============================================================================

class FocalLoss(nn.Module):
    """
    Focal Loss for addressing class imbalance.
    
    FL(p_t) = -α_t * (1 - p_t)^γ * log(p_t)
    
    Args:
        alpha: Weighting factor for each class
        gamma: Focusing parameter (default: 2)
    """
    
    def __init__(self, alpha=None, gamma=2.0, reduction='mean'):
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.reduction = reduction
    
    def forward(self, inputs, targets):
        ce_loss = nn.functional.cross_entropy(inputs, targets, reduction='none')
        pt = torch.exp(-ce_loss)
        focal_loss = ((1 - pt) ** self.gamma) * ce_loss
        
        if self.alpha is not None:
            if isinstance(self.alpha, (list, np.ndarray)):
                alpha = torch.tensor(self.alpha, device=inputs.device)
            else:
                alpha = self.alpha
            at = alpha.gather(0, targets)
            focal_loss = at * focal_loss
        
        if self.reduction == 'mean':
            return focal_loss.mean()
        elif self.reduction == 'sum':
            return focal_loss.sum()
        else:
            return focal_loss


# =============================================================================
# Trainer
# =============================================================================

class BERTTrainer:
    """BERT Trainer with class imbalance handling."""
    
    def __init__(
        self,
        model_name: str,
        num_labels: int,
        label2id: Dict[str, int],
        id2label: Dict[int, str],
        device: torch.device,
        output_dir: str,
        config: Dict
    ):
        self.model_name = model_name
        self.num_labels = num_labels
        self.label2id = label2id
        self.id2label = id2label
        self.device = device
        self.output_dir = Path(output_dir)
        self.config = config
        
        # Training config
        self.train_config = config['training']['bert']
        
        # Initialize tokenizer
        logger.info(f"Loading tokenizer: {model_name}")
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        
        # Initialize model
        logger.info(f"Loading model: {model_name}")
        self.model_config = AutoConfig.from_pretrained(
            model_name,
            num_labels=num_labels,
            id2label=id2label,
            label2id=label2id
        )
        self.model = AutoModelForSequenceClassification.from_pretrained(
            model_name,
            config=self.model_config
        )
        self.model.to(self.device)
        
        # Tracking
        self.training_history = []
        self.best_val_f1 = 0
        self.best_model_state = None
        self.train_time = 0
        
    def compute_class_weights(self, labels: List[int]) -> torch.Tensor:
        """Compute inverse frequency class weights."""
        label_counts = Counter(labels)
        total = len(labels)
        n_classes = len(label_counts)
        
        weights = []
        for i in range(n_classes):
            count = label_counts.get(i, 1)
            weight = total / (n_classes * count)
            weights.append(weight)
        
        return torch.tensor(weights, dtype=torch.float).to(self.device)
    
    def create_dataloaders(
        self,
        train_texts: List[str],
        train_labels: List[int],
        val_texts: List[str],
        val_labels: List[int]
    ) -> Tuple[DataLoader, DataLoader]:
        """Create train and validation dataloaders."""
        
        train_dataset = DialectDataset(
            train_texts, train_labels,
            self.tokenizer,
            max_length=self.train_config['max_length']
        )
        
        val_dataset = DialectDataset(
            val_texts, val_labels,
            self.tokenizer,
            max_length=self.train_config['max_length']
        )
        
        train_loader = DataLoader(
            train_dataset,
            batch_size=self.train_config['batch_size'],
            shuffle=True,
            num_workers=4,
            pin_memory=True
        )
        
        val_loader = DataLoader(
            val_dataset,
            batch_size=self.train_config['batch_size'] * 2,
            shuffle=False,
            num_workers=4,
            pin_memory=True
        )
        
        return train_loader, val_loader
    
    def train(
        self,
        train_texts: List[str],
        train_labels: List[int],
        val_texts: List[str],
        val_labels: List[int],
        imbalance_strategy: str = 'none',
        experiment_name: str = 'experiment'
    ) -> Dict:
        """
        Train the model.
        
        Args:
            train_texts: Training texts
            train_labels: Training labels (as integers)
            val_texts: Validation texts
            val_labels: Validation labels
            imbalance_strategy: One of ['none', 'class_weights', 'focal_loss']
            experiment_name: Name for this experiment
        """
        logger.info(f"\n{'='*70}")
        logger.info(f"Training {self.model_name}")
        logger.info(f"Imbalance strategy: {imbalance_strategy}")
        logger.info(f"{'='*70}")
        
        # Create dataloaders
        train_loader, val_loader = self.create_dataloaders(
            train_texts, train_labels, val_texts, val_labels
        )
        
        # Setup loss function based on imbalance strategy
        if imbalance_strategy == 'class_weights':
            class_weights = self.compute_class_weights(train_labels)
            criterion = nn.CrossEntropyLoss(weight=class_weights)
            logger.info(f"Using class weights: {class_weights.tolist()[:5]}...")
        elif imbalance_strategy == 'focal_loss':
            class_weights = self.compute_class_weights(train_labels)
            criterion = FocalLoss(alpha=class_weights.tolist(), gamma=2.0)
            logger.info("Using Focal Loss with gamma=2.0")
        else:
            criterion = nn.CrossEntropyLoss()
            logger.info("Using standard CrossEntropyLoss (no balancing)")
        
        # Setup optimizer
        optimizer = AdamW(
            self.model.parameters(),
            lr=float(self.train_config['learning_rate']),
            weight_decay=float(self.train_config['weight_decay'])
        )
        
        # Setup scheduler
        total_steps = len(train_loader) * self.train_config['epochs']
        warmup_steps = int(total_steps * self.train_config['warmup_ratio'])
        
        scheduler = get_linear_schedule_with_warmup(
            optimizer,
            num_warmup_steps=warmup_steps,
            num_training_steps=total_steps
        )
        
        # Training loop
        best_val_f1 = 0
        patience_counter = 0
        start_time = time.time()
        
        for epoch in range(self.train_config['epochs']):
            epoch_start = time.time()
            
            # Training phase
            self.model.train()
            train_loss = 0
            train_preds = []
            train_true = []
            
            progress_bar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{self.train_config['epochs']}")
            
            for batch in progress_bar:
                input_ids = batch['input_ids'].to(self.device)
                attention_mask = batch['attention_mask'].to(self.device)
                labels = batch['labels'].to(self.device)
                
                optimizer.zero_grad()
                
                outputs = self.model(
                    input_ids=input_ids,
                    attention_mask=attention_mask
                )
                
                loss = criterion(outputs.logits, labels)
                loss.backward()
                
                # Gradient clipping
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
                
                optimizer.step()
                scheduler.step()
                
                train_loss += loss.item()
                preds = torch.argmax(outputs.logits, dim=1)
                train_preds.extend(preds.cpu().numpy())
                train_true.extend(labels.cpu().numpy())
                
                progress_bar.set_postfix({'loss': loss.item()})
            
            avg_train_loss = train_loss / len(train_loader)
            train_f1 = f1_score(train_true, train_preds, average='macro')
            train_acc = accuracy_score(train_true, train_preds)
            
            # Validation phase
            val_metrics = self.evaluate(val_loader)
            
            epoch_time = time.time() - epoch_start
            
            # Log metrics
            logger.info(
                f"Epoch {epoch+1}: "
                f"Train Loss={avg_train_loss:.4f}, Train F1={train_f1:.4f}, "
                f"Val F1={val_metrics['macro_f1']:.4f}, Val Acc={val_metrics['accuracy']:.4f}, "
                f"Time={epoch_time:.1f}s"
            )
            
            # Track history
            self.training_history.append({
                'epoch': epoch + 1,
                'train_loss': avg_train_loss,
                'train_f1': train_f1,
                'train_acc': train_acc,
                'val_loss': val_metrics.get('loss', 0),
                'val_f1': val_metrics['macro_f1'],
                'val_acc': val_metrics['accuracy'],
                'lr': scheduler.get_last_lr()[0]
            })
            
            # Save best model
            if val_metrics['macro_f1'] > best_val_f1:
                best_val_f1 = val_metrics['macro_f1']
                self.best_val_f1 = best_val_f1
                self.best_model_state = self.model.state_dict().copy()
                patience_counter = 0
                
                # Save checkpoint
                self._save_checkpoint(experiment_name, epoch + 1, best_val_f1)
            else:
                patience_counter += 1
            
            # Early stopping
            if patience_counter >= self.train_config['early_stopping_patience']:
                logger.info(f"Early stopping at epoch {epoch+1}")
                break
        
        self.train_time = time.time() - start_time
        
        # Restore best model
        if self.best_model_state is not None:
            self.model.load_state_dict(self.best_model_state)
        
        logger.info(f"\nTraining complete. Best Val F1: {self.best_val_f1:.4f}")
        logger.info(f"Total training time: {self.train_time:.1f}s")
        
        return {
            'best_val_f1': self.best_val_f1,
            'training_history': self.training_history,
            'train_time': self.train_time
        }
    
    def evaluate(self, data_loader: DataLoader) -> Dict:
        """Evaluate the model."""
        self.model.eval()
        
        all_preds = []
        all_labels = []
        total_loss = 0
        
        criterion = nn.CrossEntropyLoss()
        
        with torch.no_grad():
            for batch in data_loader:
                input_ids = batch['input_ids'].to(self.device)
                attention_mask = batch['attention_mask'].to(self.device)
                labels = batch['labels'].to(self.device)
                
                outputs = self.model(
                    input_ids=input_ids,
                    attention_mask=attention_mask
                )
                
                loss = criterion(outputs.logits, labels)
                total_loss += loss.item()
                
                preds = torch.argmax(outputs.logits, dim=1)
                all_preds.extend(preds.cpu().numpy())
                all_labels.extend(labels.cpu().numpy())
        
        # Calculate metrics
        accuracy = accuracy_score(all_labels, all_preds)
        macro_f1 = f1_score(all_labels, all_preds, average='macro')
        weighted_f1 = f1_score(all_labels, all_preds, average='weighted')
        
        # Per-class metrics
        per_class_f1 = f1_score(all_labels, all_preds, average=None)
        per_class_precision = precision_score(all_labels, all_preds, average=None)
        per_class_recall = recall_score(all_labels, all_preds, average=None)
        
        # Sudan-specific metrics (assuming SD is in label2id)
        sudan_id = self.label2id.get('SD', None)
        sudan_metrics = {}
        if sudan_id is not None and sudan_id < len(per_class_f1):
            sudan_metrics = {
                'precision': per_class_precision[sudan_id],
                'recall': per_class_recall[sudan_id],
                'f1': per_class_f1[sudan_id]
            }
        
        # Confusion matrix
        cm = confusion_matrix(all_labels, all_preds)
        
        return {
            'accuracy': accuracy,
            'macro_f1': macro_f1,
            'weighted_f1': weighted_f1,
            'per_class_f1': per_class_f1.tolist(),
            'per_class_precision': per_class_precision.tolist(),
            'per_class_recall': per_class_recall.tolist(),
            'sudan_metrics': sudan_metrics,
            'confusion_matrix': cm.tolist(),
            'predictions': all_preds,
            'labels': all_labels,
            'loss': total_loss / len(data_loader)
        }
    
    def test(
        self,
        test_texts: List[str],
        test_labels: List[int]
    ) -> Dict:
        """Test the model on test set."""
        logger.info("Evaluating on test set...")
        
        test_dataset = DialectDataset(
            test_texts, test_labels,
            self.tokenizer,
            max_length=self.train_config['max_length']
        )
        
        test_loader = DataLoader(
            test_dataset,
            batch_size=self.train_config['batch_size'] * 2,
            shuffle=False,
            num_workers=4,
            pin_memory=True
        )
        
        return self.evaluate(test_loader)
    
    def _save_checkpoint(self, experiment_name: str, epoch: int, val_f1: float):
        """Save model checkpoint."""
        checkpoint_dir = self.output_dir / experiment_name
        checkpoint_dir.mkdir(parents=True, exist_ok=True)
        
        # Save model
        self.model.save_pretrained(checkpoint_dir / 'best_model')
        self.tokenizer.save_pretrained(checkpoint_dir / 'best_model')
        
        # Save training info
        info = {
            'epoch': epoch,
            'val_f1': val_f1,
            'model_name': self.model_name,
            'num_labels': self.num_labels,
            'label2id': self.label2id,
            'id2label': self.id2label
        }
        
        with open(checkpoint_dir / 'training_info.json', 'w') as f:
            json.dump(info, f, indent=2)
    
    def save_final_results(self, results: Dict, experiment_name: str):
        """Save final experiment results."""
        results_dir = self.output_dir / experiment_name
        results_dir.mkdir(parents=True, exist_ok=True)
        
        # Convert numpy arrays to lists for JSON serialization
        def convert_to_serializable(obj):
            if isinstance(obj, np.ndarray):
                return obj.tolist()
            elif isinstance(obj, np.integer):
                return int(obj)
            elif isinstance(obj, np.floating):
                return float(obj)
            elif isinstance(obj, dict):
                return {k: convert_to_serializable(v) for k, v in obj.items()}
            elif isinstance(obj, list):
                return [convert_to_serializable(item) for item in obj]
            return obj
        
        results = convert_to_serializable(results)
        
        with open(results_dir / 'results.json', 'w') as f:
            json.dump(results, f, indent=2)
        
        logger.info(f"Results saved to {results_dir / 'results.json'}")


# =============================================================================
# Experiment Runner
# =============================================================================

def load_dataset(dataset_path: str) -> Tuple[List[str], List[str]]:
    """Load dataset from JSON file."""
    with open(dataset_path, 'r', encoding='utf-8') as f:
        data = json.load(f)
    
    df = pd.DataFrame(data)
    return df['text'].tolist(), df['label'].tolist()


def run_experiment(
    model_key: str,
    model_config: Dict,
    dataset_name: str,
    dataset_path: str,
    imbalance_strategy: str,
    device: torch.device,
    config: Dict,
    output_dir: str
) -> Dict:
    """Run a single experiment."""
    
    experiment_name = f"{model_key}_{dataset_name}_{imbalance_strategy}"
    logger.info(f"\n{'#'*70}")
    logger.info(f"EXPERIMENT: {experiment_name}")
    logger.info(f"{'#'*70}")
    
    # Load data
    train_path = Path(dataset_path) / 'train.json'
    val_path = Path(dataset_path) / 'val.json'
    test_path = Path(dataset_path) / 'test.json'
    
    train_texts, train_labels = load_dataset(train_path)
    val_texts, val_labels = load_dataset(val_path)
    test_texts, test_labels = load_dataset(test_path)
    
    logger.info(f"Train: {len(train_texts)}, Val: {len(val_texts)}, Test: {len(test_texts)}")
    
    # Create label mappings
    all_labels = list(set(train_labels + val_labels + test_labels))
    all_labels.sort()
    
    label2id = {label: idx for idx, label in enumerate(all_labels)}
    id2label = {idx: label for label, idx in label2id.items()}
    
    # Convert labels to integers
    train_labels_int = [label2id[l] for l in train_labels]
    val_labels_int = [label2id[l] for l in val_labels]
    test_labels_int = [label2id[l] for l in test_labels]
    
    logger.info(f"Number of classes: {len(label2id)}")
    logger.info(f"Labels: {list(label2id.keys())}")
    
    # Initialize trainer
    trainer = BERTTrainer(
        model_name=model_config['model_name'],
        num_labels=len(label2id),
        label2id=label2id,
        id2label=id2label,
        device=device,
        output_dir=output_dir,
        config=config
    )
    
    # Train
    train_results = trainer.train(
        train_texts, train_labels_int,
        val_texts, val_labels_int,
        imbalance_strategy=imbalance_strategy,
        experiment_name=experiment_name
    )
    
    # Test
    test_results = trainer.test(test_texts, test_labels_int)
    
    # Compile results
    results = {
        'experiment_name': experiment_name,
        'model': model_key,
        'model_name': model_config['model_name'],
        'dataset': dataset_name,
        'imbalance_strategy': imbalance_strategy,
        'num_classes': len(label2id),
        'label2id': label2id,
        'id2label': id2label,
        'training': train_results,
        'test': test_results,
        'timestamp': datetime.now().isoformat()
    }
    
    # Save results
    trainer.save_final_results(results, experiment_name)
    
    # Print summary
    logger.info(f"\n{'='*50}")
    logger.info(f"RESULTS: {experiment_name}")
    logger.info(f"{'='*50}")
    logger.info(f"Test Accuracy: {test_results['accuracy']:.4f}")
    logger.info(f"Test Macro F1: {test_results['macro_f1']:.4f}")
    logger.info(f"Test Weighted F1: {test_results['weighted_f1']:.4f}")
    if test_results['sudan_metrics']:
        logger.info(f"Sudan F1: {test_results['sudan_metrics']['f1']:.4f}")
    logger.info(f"Training Time: {train_results['train_time']:.1f}s")
    
    return results


def main():
    """Main function to run all BERT experiments."""
    
    parser = argparse.ArgumentParser(description='Run BERT experiments')
    parser.add_argument('--gpu', type=int, default=0, help='GPU ID to use')
    parser.add_argument('--model', type=str, default='all', 
                       help='Model to run (sudabert, marbert, camelbert, arabert, all)')
    parser.add_argument('--dataset', type=str, default='all',
                       help='Dataset to use (QADI-Original, QADI-Enhanced-Balanced, etc., or all)')
    parser.add_argument('--imbalance', type=str, default='all',
                       help='Imbalance strategy (none, class_weights, focal_loss, all)')
    parser.add_argument('--config', type=str, default='configs/experiment_config.yaml')
    args = parser.parse_args()
    
    # Load configuration
    with open(args.config, 'r') as f:
        config = yaml.safe_load(f)
    
    # Set seed
    set_seed(config['project']['seed'])
    
    # Setup device
    if torch.cuda.is_available():
        device = torch.device(f'cuda:{args.gpu}')
        logger.info(f"Using GPU {args.gpu}: {torch.cuda.get_device_name(args.gpu)}")
    else:
        device = torch.device('cpu')
        logger.info("Using CPU")
    
    # Setup output directory
    output_dir = Path(config['project']['output_dir']) / 'bert_experiments'
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Define experiments
    models = config['models']['bert']
    if args.model != 'all':
        models = {args.model: models[args.model]}
    
    datasets_dir = Path(config['data']['splits_dir'])
    available_datasets = [d.name for d in datasets_dir.iterdir() if d.is_dir()]
    
    if args.dataset != 'all':
        available_datasets = [args.dataset]
    
    imbalance_strategies = ['none', 'class_weights', 'focal_loss']
    if args.imbalance != 'all':
        imbalance_strategies = [args.imbalance]
    
    # Track all results
    all_results = []
    
    # Run experiments
    for model_key, model_config in models.items():
        for dataset_name in available_datasets:
            dataset_path = datasets_dir / dataset_name
            
            if not dataset_path.exists():
                logger.warning(f"Dataset not found: {dataset_path}")
                continue
            
            for strategy in imbalance_strategies:
                try:
                    results = run_experiment(
                        model_key=model_key,
                        model_config=model_config,
                        dataset_name=dataset_name,
                        dataset_path=str(dataset_path),
                        imbalance_strategy=strategy,
                        device=device,
                        config=config,
                        output_dir=str(output_dir)
                    )
                    all_results.append(results)
                    
                except Exception as e:
                    logger.error(f"Error in experiment: {e}")
                    import traceback
                    traceback.print_exc()
    
    # Save summary
    summary_path = output_dir / 'experiment_summary.json'
    
    summary = {
        'total_experiments': len(all_results),
        'completed_at': datetime.now().isoformat(),
        'results': [
            {
                'experiment': r['experiment_name'],
                'test_accuracy': r['test']['accuracy'],
                'test_macro_f1': r['test']['macro_f1'],
                'test_weighted_f1': r['test']['weighted_f1'],
                'sudan_f1': r['test']['sudan_metrics'].get('f1', None) if r['test']['sudan_metrics'] else None,
                'train_time': r['training']['train_time']
            }
            for r in all_results
        ]
    }
    
    with open(summary_path, 'w') as f:
        json.dump(summary, f, indent=2)
    
    logger.info(f"\n{'='*70}")
    logger.info("ALL EXPERIMENTS COMPLETE!")
    logger.info(f"Summary saved to: {summary_path}")
    logger.info(f"{'='*70}")


if __name__ == '__main__':
    main()
