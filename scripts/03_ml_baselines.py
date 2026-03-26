#!/usr/bin/env python3
# =============================================================================
# ML Baseline Experiments for Sudanese Arabic Dialect Classification
# =============================================================================
"""
This script runs ML baseline experiments:
- SVM with TF-IDF
- Logistic Regression
- Multinomial Naive Bayes

With and without class balancing for comparison.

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
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import LinearSVC
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
from sklearn.model_selection import cross_val_score, StratifiedKFold
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    confusion_matrix,
    classification_report
)
from sklearn.utils.class_weight import compute_class_weight
import yaml
from tqdm import tqdm
import joblib

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


# =============================================================================
# Data Loading
# =============================================================================

def load_dataset(dataset_path: str) -> Tuple[List[str], List[str]]:
    """Load dataset from JSON file."""
    with open(dataset_path, 'r', encoding='utf-8') as f:
        data = json.load(f)
    
    df = pd.DataFrame(data)
    return df['text'].tolist(), df['label'].tolist()


# =============================================================================
# ML Models
# =============================================================================

class MLExperiments:
    """Run ML baseline experiments."""
    
    def __init__(self, config: Dict, output_dir: str):
        self.config = config
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
        # TF-IDF config
        self.tfidf_config = config['models']['ml']['tfidf']
        
    def create_tfidf_vectorizer(self) -> TfidfVectorizer:
        """Create TF-IDF vectorizer."""
        return TfidfVectorizer(
            max_features=self.tfidf_config['max_features'],
            ngram_range=tuple(self.tfidf_config['ngram_range']),
            analyzer=self.tfidf_config['analyzer'],
            min_df=self.tfidf_config['min_df'],
            max_df=self.tfidf_config['max_df'],
            sublinear_tf=True
        )
    
    def create_model(self, model_type: str, class_weight: str = None):
        """Create ML model."""
        if model_type == 'svm':
            return LinearSVC(
                C=self.config['models']['ml']['svm']['C'],
                class_weight=class_weight,
                max_iter=10000,
                random_state=self.config['project']['seed']
            )
        elif model_type == 'logistic_regression':
            return LogisticRegression(
                max_iter=self.config['models']['ml']['logistic_regression']['max_iter'],
                class_weight=class_weight,
                solver='lbfgs',
                multi_class='multinomial',
                random_state=self.config['project']['seed'],
                n_jobs=-1
            )
        elif model_type == 'naive_bayes':
            # Note: NB doesn't support class_weight, we'll use sample_weight
            return MultinomialNB(
                alpha=self.config['models']['ml']['naive_bayes']['alpha']
            )
        else:
            raise ValueError(f"Unknown model type: {model_type}")
    
    def train_and_evaluate(
        self,
        train_texts: List[str],
        train_labels: List[str],
        test_texts: List[str],
        test_labels: List[str],
        model_type: str,
        use_class_weight: bool = False,
        experiment_name: str = 'experiment'
    ) -> Dict:
        """Train and evaluate a single model."""
        logger.info(f"\n{'='*60}")
        logger.info(f"Training {model_type} (class_weight={use_class_weight})")
        logger.info(f"{'='*60}")
        
        start_time = time.time()
        
        # Create vectorizer and model
        vectorizer = self.create_tfidf_vectorizer()
        
        class_weight = 'balanced' if use_class_weight else None
        model = self.create_model(model_type, class_weight)
        
        # Fit vectorizer
        logger.info("Fitting TF-IDF vectorizer...")
        X_train = vectorizer.fit_transform(train_texts)
        X_test = vectorizer.transform(test_texts)
        
        logger.info(f"Vocabulary size: {len(vectorizer.vocabulary_)}")
        logger.info(f"Train shape: {X_train.shape}")
        logger.info(f"Test shape: {X_test.shape}")
        
        # For Naive Bayes with class weights, we need sample weights
        if model_type == 'naive_bayes' and use_class_weight:
            classes = np.unique(train_labels)
            weights = compute_class_weight('balanced', classes=classes, y=train_labels)
            weight_dict = dict(zip(classes, weights))
            sample_weights = np.array([weight_dict[l] for l in train_labels])
            logger.info("Training with sample weights...")
            model.fit(X_train, train_labels, sample_weight=sample_weights)
        else:
            logger.info("Training model...")
            model.fit(X_train, train_labels)
        
        train_time = time.time() - start_time
        logger.info(f"Training completed in {train_time:.1f}s")
        
        # Evaluate
        logger.info("Evaluating...")
        
        # Training metrics
        train_preds = model.predict(X_train)
        train_accuracy = accuracy_score(train_labels, train_preds)
        train_f1 = f1_score(train_labels, train_preds, average='macro')
        
        # Test metrics
        test_preds = model.predict(X_test)
        test_accuracy = accuracy_score(test_labels, test_preds)
        test_macro_f1 = f1_score(test_labels, test_preds, average='macro')
        test_weighted_f1 = f1_score(test_labels, test_preds, average='weighted')
        
        # Per-class metrics
        all_labels = sorted(list(set(train_labels + test_labels)))
        per_class_f1 = f1_score(test_labels, test_preds, average=None, labels=all_labels)
        per_class_precision = precision_score(test_labels, test_preds, average=None, labels=all_labels)
        per_class_recall = recall_score(test_labels, test_preds, average=None, labels=all_labels)
        
        # Sudan-specific metrics
        sudan_metrics = {}
        if 'SD' in all_labels:
            sudan_idx = all_labels.index('SD')
            sudan_metrics = {
                'precision': float(per_class_precision[sudan_idx]),
                'recall': float(per_class_recall[sudan_idx]),
                'f1': float(per_class_f1[sudan_idx])
            }
        
        # Confusion matrix
        cm = confusion_matrix(test_labels, test_preds, labels=all_labels)
        
        # Classification report
        class_report = classification_report(test_labels, test_preds, labels=all_labels, output_dict=True)
        
        results = {
            'experiment_name': experiment_name,
            'model_type': model_type,
            'use_class_weight': use_class_weight,
            'training': {
                'accuracy': float(train_accuracy),
                'macro_f1': float(train_f1),
                'train_time': train_time
            },
            'test': {
                'accuracy': float(test_accuracy),
                'macro_f1': float(test_macro_f1),
                'weighted_f1': float(test_weighted_f1),
                'per_class_f1': {label: float(f1) for label, f1 in zip(all_labels, per_class_f1)},
                'per_class_precision': {label: float(p) for label, p in zip(all_labels, per_class_precision)},
                'per_class_recall': {label: float(r) for label, r in zip(all_labels, per_class_recall)},
                'sudan_metrics': sudan_metrics,
                'confusion_matrix': cm.tolist(),
                'classification_report': class_report
            },
            'labels': all_labels,
            'vocabulary_size': len(vectorizer.vocabulary_),
            'timestamp': datetime.now().isoformat()
        }
        
        # Log results
        logger.info(f"\nResults for {experiment_name}:")
        logger.info(f"  Train Accuracy: {train_accuracy:.4f}")
        logger.info(f"  Train F1: {train_f1:.4f}")
        logger.info(f"  Test Accuracy: {test_accuracy:.4f}")
        logger.info(f"  Test Macro F1: {test_macro_f1:.4f}")
        logger.info(f"  Test Weighted F1: {test_weighted_f1:.4f}")
        if sudan_metrics:
            logger.info(f"  Sudan F1: {sudan_metrics['f1']:.4f}")
        
        # Save model and results
        self._save_experiment(model, vectorizer, results, experiment_name)
        
        return results
    
    def run_cross_validation(
        self,
        texts: List[str],
        labels: List[str],
        model_type: str,
        use_class_weight: bool = False,
        n_folds: int = 5
    ) -> Dict:
        """Run cross-validation for a model."""
        logger.info(f"\nRunning {n_folds}-fold CV for {model_type}...")
        
        vectorizer = self.create_tfidf_vectorizer()
        X = vectorizer.fit_transform(texts)
        
        class_weight = 'balanced' if use_class_weight else None
        model = self.create_model(model_type, class_weight)
        
        cv = StratifiedKFold(
            n_splits=n_folds,
            shuffle=True,
            random_state=self.config['project']['seed']
        )
        
        scores = cross_val_score(model, X, labels, cv=cv, scoring='f1_macro', n_jobs=-1)
        
        return {
            'mean_f1': float(np.mean(scores)),
            'std_f1': float(np.std(scores)),
            'fold_scores': scores.tolist()
        }
    
    def _save_experiment(self, model, vectorizer, results: Dict, experiment_name: str):
        """Save model and results."""
        exp_dir = self.output_dir / experiment_name
        exp_dir.mkdir(parents=True, exist_ok=True)
        
        # Save model
        joblib.dump(model, exp_dir / 'model.joblib')
        joblib.dump(vectorizer, exp_dir / 'vectorizer.joblib')
        
        # Save results
        with open(exp_dir / 'results.json', 'w', encoding='utf-8') as f:
            json.dump(results, f, indent=2, ensure_ascii=False)
        
        logger.info(f"Saved experiment to {exp_dir}")


# =============================================================================
# Main
# =============================================================================

def main():
    parser = argparse.ArgumentParser(description='Run ML baseline experiments')
    parser.add_argument('--config', type=str, default='configs/experiment_config.yaml')
    parser.add_argument('--dataset', type=str, default='all',
                       help='Dataset to use (or "all")')
    args = parser.parse_args()
    
    # Load config
    with open(args.config, 'r') as f:
        config = yaml.safe_load(f)
    
    # Output directory
    output_dir = Path(config['project']['output_dir']) / 'ml_baselines'
    
    # Initialize experiments
    ml_exp = MLExperiments(config, str(output_dir))
    
    # Get datasets
    datasets_dir = Path(config['data']['splits_dir'])
    available_datasets = [d.name for d in datasets_dir.iterdir() if d.is_dir()]
    
    if args.dataset != 'all':
        available_datasets = [args.dataset]
    
    # Models to run
    model_types = ['svm', 'logistic_regression', 'naive_bayes']
    
    # Track all results
    all_results = []
    
    # Run experiments
    for dataset_name in available_datasets:
        dataset_path = datasets_dir / dataset_name
        
        if not dataset_path.exists():
            logger.warning(f"Dataset not found: {dataset_path}")
            continue
        
        logger.info(f"\n{'#'*70}")
        logger.info(f"DATASET: {dataset_name}")
        logger.info(f"{'#'*70}")
        
        # Load data
        train_texts, train_labels = load_dataset(dataset_path / 'train.json')
        test_texts, test_labels = load_dataset(dataset_path / 'test.json')
        
        logger.info(f"Train: {len(train_texts)}, Test: {len(test_texts)}")
        
        for model_type in model_types:
            # Without class weight
            exp_name = f"{model_type}_{dataset_name}_no_weight"
            results = ml_exp.train_and_evaluate(
                train_texts, train_labels,
                test_texts, test_labels,
                model_type=model_type,
                use_class_weight=False,
                experiment_name=exp_name
            )
            all_results.append(results)
            
            # With class weight
            exp_name = f"{model_type}_{dataset_name}_balanced"
            results = ml_exp.train_and_evaluate(
                train_texts, train_labels,
                test_texts, test_labels,
                model_type=model_type,
                use_class_weight=True,
                experiment_name=exp_name
            )
            all_results.append(results)
    
    # Save summary
    summary = {
        'total_experiments': len(all_results),
        'completed_at': datetime.now().isoformat(),
        'results': [
            {
                'experiment': r['experiment_name'],
                'model': r['model_type'],
                'balanced': r['use_class_weight'],
                'test_accuracy': r['test']['accuracy'],
                'test_macro_f1': r['test']['macro_f1'],
                'sudan_f1': r['test']['sudan_metrics'].get('f1') if r['test']['sudan_metrics'] else None,
                'train_time': r['training']['train_time']
            }
            for r in all_results
        ]
    }
    
    summary_path = output_dir / 'experiment_summary.json'
    with open(summary_path, 'w') as f:
        json.dump(summary, f, indent=2)
    
    logger.info(f"\n{'='*70}")
    logger.info("ML BASELINE EXPERIMENTS COMPLETE!")
    logger.info(f"Summary saved to: {summary_path}")
    logger.info(f"{'='*70}")
    
    # Print comparison table
    logger.info("\n" + "="*80)
    logger.info("COMPARISON: Without vs With Class Balancing")
    logger.info("="*80)
    
    df = pd.DataFrame(summary['results'])
    comparison = df.pivot_table(
        index=['model', 'experiment'],
        columns='balanced',
        values=['test_macro_f1', 'sudan_f1']
    )
    print(comparison.to_string())


if __name__ == '__main__':
    main()
