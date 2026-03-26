#!/usr/bin/env python3
"""
Error Analysis: Confusion Matrices + LIME Explanations
For SudaBERT vs SudaBERT-v2 vs AraBERT on Sudanese Sentiment
"""

import os
import json
import logging
import argparse
from pathlib import Path
import warnings
warnings.filterwarnings('ignore')

import torch
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix, classification_report
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from tqdm import tqdm

# Setup
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(message)s')
logger = logging.getLogger(__name__)

plt.rcParams['font.family'] = 'DejaVu Sans'
plt.rcParams['figure.figsize'] = (12, 8)

LABEL2ID = {'NEGATIVE': 0, 'POSITIVE': 1, 'OBJECTIVE': 2}
ID2LABEL = {0: 'NEGATIVE', 1: 'POSITIVE', 2: 'OBJECTIVE'}

# =============================================================================
# Helper Functions
# =============================================================================

def load_model_and_tokenizer(model_path):
    """Load fine-tuned model."""
    tokenizer = AutoTokenizer.from_pretrained(model_path)
    model = AutoModelForSequenceClassification.from_pretrained(model_path)
    return model, tokenizer


def predict_batch(model, tokenizer, texts, device, batch_size=32):
    """Get predictions for texts."""
    model.eval()
    model.to(device)
    
    all_preds = []
    all_probs = []
    
    for i in range(0, len(texts), batch_size):
        batch_texts = texts[i:i+batch_size]
        
        inputs = tokenizer(
            batch_texts,
            padding=True,
            truncation=True,
            max_length=128,
            return_tensors='pt'
        ).to(device)
        
        with torch.no_grad():
            outputs = model(**inputs)
            probs = torch.softmax(outputs.logits, dim=-1)
            preds = torch.argmax(probs, dim=-1)
        
        all_preds.extend(preds.cpu().numpy())
        all_probs.extend(probs.cpu().numpy())
    
    return np.array(all_preds), np.array(all_probs)


# =============================================================================
# Confusion Matrix
# =============================================================================

def plot_confusion_matrices(results_dict, output_dir):
    """Plot confusion matrices for all models."""
    
    n_models = len(results_dict)
    fig, axes = plt.subplots(1, n_models, figsize=(6*n_models, 5))
    
    if n_models == 1:
        axes = [axes]
    
    labels = ['NEGATIVE', 'POSITIVE', 'OBJECTIVE']
    
    for idx, (model_name, data) in enumerate(results_dict.items()):
        y_true = data['y_true']
        y_pred = data['y_pred']
        
        cm = confusion_matrix(y_true, y_pred)
        cm_percent = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis] * 100
        
        # Plot
        ax = axes[idx]
        sns.heatmap(
            cm_percent, 
            annot=True, 
            fmt='.1f', 
            cmap='Blues',
            xticklabels=labels,
            yticklabels=labels,
            ax=ax,
            cbar=True,
            annot_kws={'size': 12}
        )
        
        ax.set_xlabel('Predicted', fontsize=12)
        ax.set_ylabel('True', fontsize=12)
        ax.set_title(f'{model_name}\nAccuracy: {data["accuracy"]*100:.1f}%', fontsize=14)
    
    plt.tight_layout()
    plt.savefig(output_dir / 'confusion_matrices.png', dpi=150, bbox_inches='tight')
    plt.close()
    
    logger.info(f"Saved: {output_dir / 'confusion_matrices.png'}")


def plot_error_comparison(results_dict, output_dir):
    """Compare errors between models."""
    
    labels = ['NEGATIVE', 'POSITIVE', 'OBJECTIVE']
    
    # Calculate error rates per class
    error_data = []
    for model_name, data in results_dict.items():
        y_true = np.array(data['y_true'])
        y_pred = np.array(data['y_pred'])
        
        for label_id, label_name in enumerate(labels):
            mask = y_true == label_id
            if mask.sum() > 0:
                error_rate = (y_pred[mask] != y_true[mask]).mean() * 100
                error_data.append({
                    'Model': model_name,
                    'Class': label_name,
                    'Error Rate (%)': error_rate
                })
    
    df = pd.DataFrame(error_data)
    
    # Plot
    fig, ax = plt.subplots(figsize=(10, 6))
    
    x = np.arange(len(labels))
    width = 0.25
    
    models = list(results_dict.keys())
    colors = ['#2ecc71', '#3498db', '#e74c3c']
    
    for i, model in enumerate(models):
        model_data = df[df['Model'] == model]
        errors = [model_data[model_data['Class'] == l]['Error Rate (%)'].values[0] for l in labels]
        ax.bar(x + i*width, errors, width, label=model, color=colors[i])
    
    ax.set_xlabel('Class', fontsize=12)
    ax.set_ylabel('Error Rate (%)', fontsize=12)
    ax.set_title('Error Rate by Class and Model', fontsize=14)
    ax.set_xticks(x + width)
    ax.set_xticklabels(labels)
    ax.legend()
    ax.grid(axis='y', alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(output_dir / 'error_comparison.png', dpi=150, bbox_inches='tight')
    plt.close()
    
    logger.info(f"Saved: {output_dir / 'error_comparison.png'}")


# =============================================================================
# Error Analysis
# =============================================================================

def analyze_errors(results_dict, test_data, output_dir):
    """Detailed error analysis."""
    
    analysis = {}
    
    for model_name, data in results_dict.items():
        y_true = np.array(data['y_true'])
        y_pred = np.array(data['y_pred'])
        texts = data['texts']
        
        # Find errors
        errors = y_pred != y_true
        error_indices = np.where(errors)[0]
        
        # Categorize errors
        error_types = {}
        for idx in error_indices:
            true_label = ID2LABEL[y_true[idx]]
            pred_label = ID2LABEL[y_pred[idx]]
            error_type = f"{true_label} → {pred_label}"
            
            if error_type not in error_types:
                error_types[error_type] = []
            
            error_types[error_type].append({
                'text': texts[idx][:200],
                'true': true_label,
                'pred': pred_label
            })
        
        analysis[model_name] = {
            'total_errors': len(error_indices),
            'error_rate': len(error_indices) / len(y_true) * 100,
            'error_types': {k: len(v) for k, v in error_types.items()},
            'examples': {k: v[:3] for k, v in error_types.items()}  # Top 3 examples
        }
    
    # Save analysis
    with open(output_dir / 'error_analysis.json', 'w', encoding='utf-8') as f:
        json.dump(analysis, f, ensure_ascii=False, indent=2)
    
    # Print summary
    logger.info("\n" + "="*70)
    logger.info("ERROR ANALYSIS SUMMARY")
    logger.info("="*70)
    
    for model_name, data in analysis.items():
        logger.info(f"\n{model_name}:")
        logger.info(f"  Total errors: {data['total_errors']} ({data['error_rate']:.1f}%)")
        logger.info("  Error types:")
        for error_type, count in sorted(data['error_types'].items(), key=lambda x: -x[1]):
            logger.info(f"    {error_type}: {count}")
    
    return analysis


def find_common_errors(results_dict, output_dir):
    """Find samples that all models got wrong."""
    
    models = list(results_dict.keys())
    n_samples = len(results_dict[models[0]]['y_true'])
    
    # Find common errors
    all_wrong = np.ones(n_samples, dtype=bool)
    for model_name, data in results_dict.items():
        y_true = np.array(data['y_true'])
        y_pred = np.array(data['y_pred'])
        all_wrong &= (y_pred != y_true)
    
    common_error_indices = np.where(all_wrong)[0]
    
    # Get details
    common_errors = []
    texts = results_dict[models[0]]['texts']
    y_true = results_dict[models[0]]['y_true']
    
    for idx in common_error_indices:
        error_info = {
            'index': int(idx),
            'text': texts[idx],
            'true_label': ID2LABEL[y_true[idx]],
            'predictions': {}
        }
        for model_name, data in results_dict.items():
            error_info['predictions'][model_name] = ID2LABEL[data['y_pred'][idx]]
        
        common_errors.append(error_info)
    
    # Save
    with open(output_dir / 'common_errors.json', 'w', encoding='utf-8') as f:
        json.dump(common_errors, f, ensure_ascii=False, indent=2)
    
    logger.info(f"\nCommon errors (all models wrong): {len(common_errors)}")
    logger.info(f"Saved to: {output_dir / 'common_errors.json'}")
    
    # Print examples
    logger.info("\nExamples of common errors:")
    for i, error in enumerate(common_errors[:5]):
        logger.info(f"\n{i+1}. True: {error['true_label']}")
        logger.info(f"   Text: {error['text'][:100]}...")
        logger.info(f"   Predictions: {error['predictions']}")
    
    return common_errors


# =============================================================================
# LIME Analysis
# =============================================================================

def lime_analysis(model, tokenizer, texts, labels, model_name, output_dir, device, n_samples=10):
    """LIME explanations for misclassified samples."""
    
    try:
        from lime.lime_text import LimeTextExplainer
    except ImportError:
        logger.warning("LIME not installed. Run: pip install lime")
        return None
    
    logger.info(f"\nLIME Analysis for {model_name}...")
    
    model.eval()
    model.to(device)
    
    # Prediction function for LIME
    def predict_proba(texts_list):
        inputs = tokenizer(
            list(texts_list),
            padding=True,
            truncation=True,
            max_length=128,
            return_tensors='pt'
        ).to(device)
        
        with torch.no_grad():
            outputs = model(**inputs)
            probs = torch.softmax(outputs.logits, dim=-1)
        
        return probs.cpu().numpy()
    
    # Create explainer
    explainer = LimeTextExplainer(
        class_names=['NEGATIVE', 'POSITIVE', 'OBJECTIVE'],
        split_expression=r'\s+',
        random_state=42
    )
    
    # Get predictions
    preds, probs = predict_batch(model, tokenizer, texts, device)
    
    # Find misclassified samples
    true_labels = [LABEL2ID[l] for l in labels]
    errors = np.array(preds) != np.array(true_labels)
    error_indices = np.where(errors)[0]
    
    if len(error_indices) == 0:
        logger.info("No errors to explain!")
        return None
    
    # Sample errors to explain
    sample_indices = error_indices[:min(n_samples, len(error_indices))]
    
    explanations = []
    
    for idx in tqdm(sample_indices, desc="LIME explanations"):
        text = texts[idx]
        true_label = labels[idx]
        pred_label = ID2LABEL[preds[idx]]
        
        try:
            exp = explainer.explain_instance(
                text,
                predict_proba,
                num_features=10,
                num_samples=100
            )
            
            # Get top features
            features = exp.as_list()
            
            explanations.append({
                'text': text[:300],
                'true_label': true_label,
                'pred_label': pred_label,
                'confidence': float(probs[idx].max()),
                'important_words': [
                    {'word': w, 'weight': float(s)} 
                    for w, s in features[:10]
                ]
            })
            
            # Save HTML explanation
            html_path = output_dir / f'lime_{model_name}_{len(explanations)}.html'
            exp.save_to_file(str(html_path))
            
        except Exception as e:
            logger.warning(f"LIME failed for sample {idx}: {e}")
    
    # Save explanations
    with open(output_dir / f'lime_{model_name}.json', 'w', encoding='utf-8') as f:
        json.dump(explanations, f, ensure_ascii=False, indent=2)
    
    logger.info(f"Saved {len(explanations)} LIME explanations for {model_name}")
    
    return explanations


# =============================================================================
# Main
# =============================================================================

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--results_dir', type=str, default='results/sentiment_comparison')
    parser.add_argument('--data_dir', type=str, default='data/splits/Sudanese-Sentiment')
    parser.add_argument('--output_dir', type=str, default='results/error_analysis')
    parser.add_argument('--gpu', type=int, default=0)
    parser.add_argument('--lime', action='store_true', help='Run LIME analysis')
    parser.add_argument('--lime_samples', type=int, default=10)
    args = parser.parse_args()
    
    device = torch.device(f'cuda:{args.gpu}' if torch.cuda.is_available() else 'cpu')
    logger.info(f"Using device: {device}")
    
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    results_dir = Path(args.results_dir)
    data_dir = Path(args.data_dir)
    
    # Load test data
    with open(data_dir / 'test.json', 'r', encoding='utf-8') as f:
        test_data = json.load(f)
    
    texts = [item['text'] for item in test_data]
    labels = [item['label'] for item in test_data]
    true_labels = [LABEL2ID[l] for l in labels]
    
    logger.info(f"Loaded {len(test_data)} test samples")
    
    # Models to analyze
    models = {
        'sudabert': results_dir / 'sudabert' / 'checkpoints',
        'sudabert_v2': results_dir / 'sudabert_v2' / 'checkpoints',
        'arabert': results_dir / 'arabert' / 'checkpoints',
    }
    
    # Get predictions for each model
    results_dict = {}
    
    for model_name, model_path in models.items():
        logger.info(f"\nLoading {model_name}...")
        
        # Find best checkpoint
        checkpoints = list(model_path.glob('checkpoint-*'))
        if not checkpoints:
            logger.warning(f"No checkpoints found for {model_name}")
            continue
        
        best_checkpoint = sorted(checkpoints)[-1]  # Latest checkpoint
        logger.info(f"Using checkpoint: {best_checkpoint}")
        
        model, tokenizer = load_model_and_tokenizer(best_checkpoint)
        preds, probs = predict_batch(model, tokenizer, texts, device)
        
        accuracy = (preds == np.array(true_labels)).mean()
        
        results_dict[model_name] = {
            'y_true': true_labels,
            'y_pred': preds.tolist(),
            'probs': probs.tolist(),
            'texts': texts,
            'accuracy': accuracy,
            'model_path': str(best_checkpoint)
        }
        
        logger.info(f"{model_name} accuracy: {accuracy*100:.2f}%")
    
    # 1. Confusion Matrices
    logger.info("\n" + "="*70)
    logger.info("Creating Confusion Matrices...")
    logger.info("="*70)
    plot_confusion_matrices(results_dict, output_dir)
    
    # 2. Error Comparison
    logger.info("\n" + "="*70)
    logger.info("Creating Error Comparison...")
    logger.info("="*70)
    plot_error_comparison(results_dict, output_dir)
    
    # 3. Error Analysis
    logger.info("\n" + "="*70)
    logger.info("Analyzing Errors...")
    logger.info("="*70)
    analysis = analyze_errors(results_dict, test_data, output_dir)
    
    # 4. Common Errors
    logger.info("\n" + "="*70)
    logger.info("Finding Common Errors...")
    logger.info("="*70)
    common_errors = find_common_errors(results_dict, output_dir)
    
    # 5. LIME Analysis (optional)
    if args.lime:
        logger.info("\n" + "="*70)
        logger.info("Running LIME Analysis...")
        logger.info("="*70)
        
        for model_name, model_path in models.items():
            checkpoints = list(model_path.glob('checkpoint-*'))
            if not checkpoints:
                continue
            
            best_checkpoint = sorted(checkpoints)[-1]
            model, tokenizer = load_model_and_tokenizer(best_checkpoint)
            
            lime_analysis(
                model, tokenizer, texts, labels,
                model_name, output_dir, device,
                n_samples=args.lime_samples
            )
    
    # Summary
    logger.info("\n" + "="*70)
    logger.info("ANALYSIS COMPLETE!")
    logger.info("="*70)
    logger.info(f"\nOutput files in: {output_dir}")
    logger.info("  - confusion_matrices.png")
    logger.info("  - error_comparison.png")
    logger.info("  - error_analysis.json")
    logger.info("  - common_errors.json")
    if args.lime:
        logger.info("  - lime_*.json")
        logger.info("  - lime_*.html")


if __name__ == '__main__':
    main()
