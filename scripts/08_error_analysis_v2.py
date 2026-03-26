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

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(message)s')
logger = logging.getLogger(__name__)

plt.rcParams['font.family'] = 'DejaVu Sans'

LABEL2ID = {'NEGATIVE': 0, 'POSITIVE': 1, 'OBJECTIVE': 2}
ID2LABEL = {0: 'NEGATIVE', 1: 'POSITIVE', 2: 'OBJECTIVE'}

# Model sources for tokenizers
MODEL_SOURCES = {
    'sudabert': 'Enigma-for-AI/bert-base-sudabert',
    'sudabert_v2': 'models/sudabert_v2/sudabert_v2',
    'arabert': 'aubmindlab/bert-base-arabertv02',
}


def load_model_and_tokenizer(checkpoint_path, model_name):
    """Load fine-tuned model with correct tokenizer."""
    # Get tokenizer from original model
    tokenizer_source = MODEL_SOURCES.get(model_name, checkpoint_path)
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_source)
    
    # Get model from checkpoint
    model = AutoModelForSequenceClassification.from_pretrained(checkpoint_path)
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
            annot_kws={'size': 11}
        )
        
        ax.set_xlabel('Predicted', fontsize=11)
        ax.set_ylabel('True', fontsize=11)
        ax.set_title(f'{model_name}\nAcc: {data["accuracy"]*100:.1f}%, F1: {data["macro_f1"]*100:.1f}%', fontsize=12)
    
    plt.tight_layout()
    plt.savefig(output_dir / 'confusion_matrices.png', dpi=150, bbox_inches='tight')
    plt.close()
    logger.info(f"Saved: {output_dir / 'confusion_matrices.png'}")


def plot_error_comparison(results_dict, output_dir):
    """Compare errors between models."""
    
    labels = ['NEGATIVE', 'POSITIVE', 'OBJECTIVE']
    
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
    
    fig, ax = plt.subplots(figsize=(10, 6))
    
    x = np.arange(len(labels))
    width = 0.25
    models = list(results_dict.keys())
    colors = ['#2ecc71', '#3498db', '#e74c3c']
    
    for i, model in enumerate(models):
        model_data = df[df['Model'] == model]
        errors = [model_data[model_data['Class'] == l]['Error Rate (%)'].values[0] for l in labels]
        ax.bar(x + i*width, errors, width, label=model, color=colors[i % len(colors)])
    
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


def analyze_errors(results_dict, output_dir):
    """Detailed error analysis."""
    
    analysis = {}
    
    for model_name, data in results_dict.items():
        y_true = np.array(data['y_true'])
        y_pred = np.array(data['y_pred'])
        texts = data['texts']
        
        errors = y_pred != y_true
        error_indices = np.where(errors)[0]
        
        error_types = {}
        for idx in error_indices:
            true_label = ID2LABEL[y_true[idx]]
            pred_label = ID2LABEL[y_pred[idx]]
            error_type = f"{true_label} -> {pred_label}"
            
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
            'examples': {k: v[:3] for k, v in error_types.items()}
        }
    
    with open(output_dir / 'error_analysis.json', 'w', encoding='utf-8') as f:
        json.dump(analysis, f, ensure_ascii=False, indent=2)
    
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
    
    all_wrong = np.ones(n_samples, dtype=bool)
    for model_name, data in results_dict.items():
        y_true = np.array(data['y_true'])
        y_pred = np.array(data['y_pred'])
        all_wrong &= (y_pred != y_true)
    
    common_error_indices = np.where(all_wrong)[0]
    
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
    
    with open(output_dir / 'common_errors.json', 'w', encoding='utf-8') as f:
        json.dump(common_errors, f, ensure_ascii=False, indent=2)
    
    logger.info(f"\nCommon errors (all models wrong): {len(common_errors)}")
    
    logger.info("\nExamples of common errors:")
    for i, error in enumerate(common_errors[:5]):
        logger.info(f"\n{i+1}. True: {error['true_label']}")
        logger.info(f"   Text: {error['text'][:80]}...")
        logger.info(f"   Predictions: {error['predictions']}")
    
    return common_errors


def lime_analysis(model, tokenizer, texts, labels, preds, model_name, output_dir, device, n_samples=10):
    """LIME explanations for misclassified samples."""
    
    try:
        from lime.lime_text import LimeTextExplainer
    except ImportError:
        logger.warning("LIME not installed.")
        return None
    
    logger.info(f"\nLIME Analysis for {model_name}...")
    
    model.eval()
    model.to(device)
    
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
    
    explainer = LimeTextExplainer(
        class_names=['NEGATIVE', 'POSITIVE', 'OBJECTIVE'],
        split_expression=r'\s+',
        random_state=42
    )
    
    true_labels = [LABEL2ID[l] for l in labels]
    errors = np.array(preds) != np.array(true_labels)
    error_indices = np.where(errors)[0]
    
    if len(error_indices) == 0:
        logger.info("No errors to explain!")
        return None
    
    sample_indices = error_indices[:min(n_samples, len(error_indices))]
    explanations = []
    
    for idx in tqdm(sample_indices, desc="LIME"):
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
            
            features = exp.as_list()
            
            explanations.append({
                'index': int(idx),
                'text': text[:300],
                'true_label': true_label,
                'pred_label': pred_label,
                'important_words': [{'word': w, 'weight': float(s)} for w, s in features[:10]]
            })
            
            html_path = output_dir / f'lime_{model_name}_{len(explanations)}.html'
            exp.save_to_file(str(html_path))
            
        except Exception as e:
            logger.warning(f"LIME failed for sample {idx}: {e}")
    
    with open(output_dir / f'lime_{model_name}.json', 'w', encoding='utf-8') as f:
        json.dump(explanations, f, ensure_ascii=False, indent=2)
    
    logger.info(f"Saved {len(explanations)} LIME explanations")
    return explanations


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--results_dir', type=str, default='results/sentiment_comparison')
    parser.add_argument('--data_dir', type=str, default='data/splits/Sudanese-Sentiment')
    parser.add_argument('--output_dir', type=str, default='results/error_analysis')
    parser.add_argument('--gpu', type=int, default=0)
    parser.add_argument('--lime', action='store_true')
    parser.add_argument('--lime_samples', type=int, default=10)
    args = parser.parse_args()
    
    device = torch.device(f'cuda:{args.gpu}' if torch.cuda.is_available() else 'cpu')
    logger.info(f"Using device: {device}")
    
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    results_dir = Path(args.results_dir)
    data_dir = Path(args.data_dir)
    
    with open(data_dir / 'test.json', 'r', encoding='utf-8') as f:
        test_data = json.load(f)
    
    texts = [item['text'] for item in test_data]
    labels = [item['label'] for item in test_data]
    true_labels = [LABEL2ID[l] for l in labels]
    
    logger.info(f"Loaded {len(test_data)} test samples")
    
    models_config = {
        'sudabert': results_dir / 'sudabert' / 'checkpoints',
        'sudabert_v2': results_dir / 'sudabert_v2' / 'checkpoints',
        'arabert': results_dir / 'arabert' / 'checkpoints',
    }
    
    results_dict = {}
    model_objects = {}
    
    for model_name, checkpoint_dir in models_config.items():
        logger.info(f"\nLoading {model_name}...")
        
        checkpoints = list(checkpoint_dir.glob('checkpoint-*'))
        if not checkpoints:
            logger.warning(f"No checkpoints for {model_name}")
            continue
        
        best_checkpoint = sorted(checkpoints)[-1]
        logger.info(f"Checkpoint: {best_checkpoint}")
        
        try:
            model, tokenizer = load_model_and_tokenizer(best_checkpoint, model_name)
            preds, probs = predict_batch(model, tokenizer, texts, device)
            
            accuracy = (preds == np.array(true_labels)).mean()
            from sklearn.metrics import f1_score
            macro_f1 = f1_score(true_labels, preds, average='macro')
            
            results_dict[model_name] = {
                'y_true': true_labels,
                'y_pred': preds.tolist(),
                'probs': probs.tolist(),
                'texts': texts,
                'accuracy': accuracy,
                'macro_f1': macro_f1,
            }
            
            model_objects[model_name] = (model, tokenizer, preds)
            
            logger.info(f"{model_name}: Acc={accuracy*100:.2f}%, F1={macro_f1*100:.2f}%")
            
        except Exception as e:
            logger.error(f"Error loading {model_name}: {e}")
            import traceback
            traceback.print_exc()
    
    if not results_dict:
        logger.error("No models loaded!")
        return
    
    # 1. Confusion Matrices
    logger.info("\n" + "="*70)
    logger.info("Creating Confusion Matrices...")
    plot_confusion_matrices(results_dict, output_dir)
    
    # 2. Error Comparison
    logger.info("\n" + "="*70)
    logger.info("Creating Error Comparison...")
    plot_error_comparison(results_dict, output_dir)
    
    # 3. Error Analysis
    logger.info("\n" + "="*70)
    logger.info("Analyzing Errors...")
    analyze_errors(results_dict, output_dir)
    
    # 4. Common Errors
    logger.info("\n" + "="*70)
    logger.info("Finding Common Errors...")
    find_common_errors(results_dict, output_dir)
    
    # 5. LIME
    if args.lime:
        logger.info("\n" + "="*70)
        logger.info("Running LIME Analysis...")
        for model_name, (model, tokenizer, preds) in model_objects.items():
            lime_analysis(
                model, tokenizer, texts, labels, preds,
                model_name, output_dir, device, args.lime_samples
            )
    
    logger.info("\n" + "="*70)
    logger.info("DONE!")
    logger.info(f"Results in: {output_dir}")
    logger.info("="*70)


if __name__ == '__main__':
    main()
