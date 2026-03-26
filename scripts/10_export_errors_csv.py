#!/usr/bin/env python3
"""Export all errors to CSV files for analysis"""

import json
import pandas as pd
from pathlib import Path
from collections import defaultdict

output_dir = Path('results/error_analysis')

# Load data
with open('results/error_analysis/common_errors.json', 'r', encoding='utf-8') as f:
    common_errors = json.load(f)

with open('results/error_analysis/error_analysis.json', 'r', encoding='utf-8') as f:
    error_analysis = json.load(f)

with open('data/splits/Sudanese-Sentiment/test.json', 'r', encoding='utf-8') as f:
    test_data = json.load(f)

# Model checkpoints for predictions
import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification
import numpy as np

LABEL2ID = {'NEGATIVE': 0, 'POSITIVE': 1, 'OBJECTIVE': 2}
ID2LABEL = {0: 'NEGATIVE', 1: 'POSITIVE', 2: 'OBJECTIVE'}

MODEL_SOURCES = {
    'sudabert': 'Enigma-for-AI/bert-base-sudabert',
    'sudabert_v2': 'models/sudabert_v2/sudabert_v2',
    'arabert': 'aubmindlab/bert-base-arabertv02',
}

device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
print(f"Using device: {device}")

# Get predictions for all models
results_dir = Path('results/sentiment_comparison')
all_predictions = {}

for model_name in ['sudabert', 'sudabert_v2', 'arabert']:
    checkpoint_dir = results_dir / model_name / 'checkpoints'
    checkpoints = list(checkpoint_dir.glob('checkpoint-*'))
    
    if not checkpoints:
        print(f"No checkpoint for {model_name}")
        continue
    
    best_checkpoint = sorted(checkpoints)[-1]
    print(f"Loading {model_name} from {best_checkpoint}")
    
    tokenizer = AutoTokenizer.from_pretrained(MODEL_SOURCES[model_name])
    model = AutoModelForSequenceClassification.from_pretrained(best_checkpoint)
    model.to(device)
    model.eval()
    
    texts = [item['text'] for item in test_data]
    preds = []
    
    with torch.no_grad():
        for i in range(0, len(texts), 32):
            batch = texts[i:i+32]
            inputs = tokenizer(batch, padding=True, truncation=True, max_length=128, return_tensors='pt').to(device)
            outputs = model(**inputs)
            batch_preds = torch.argmax(outputs.logits, dim=-1).cpu().numpy()
            preds.extend(batch_preds)
    
    all_predictions[model_name] = preds
    print(f"  Got {len(preds)} predictions")

# =============================================================================
# 1. ALL ERRORS - Combined CSV with all samples that any model got wrong
# =============================================================================
print("\n" + "="*70)
print("Creating: all_errors_combined.csv")
print("="*70)

all_errors_data = []

for idx, item in enumerate(test_data):
    true_label = item['label']
    true_id = LABEL2ID[true_label]
    
    # Check each model
    errors = {}
    for model_name, preds in all_predictions.items():
        pred_id = preds[idx]
        pred_label = ID2LABEL[pred_id]
        is_error = pred_id != true_id
        errors[model_name] = {
            'pred': pred_label,
            'is_error': is_error
        }
    
    # If any model got it wrong
    if any(e['is_error'] for e in errors.values()):
        row = {
            'index': idx,
            'text': item['text'],
            'true_label': true_label,
            'sudabert_pred': errors['sudabert']['pred'],
            'sudabert_error': errors['sudabert']['is_error'],
            'sudabert_v2_pred': errors['sudabert_v2']['pred'],
            'sudabert_v2_error': errors['sudabert_v2']['is_error'],
            'arabert_pred': errors['arabert']['pred'],
            'arabert_error': errors['arabert']['is_error'],
            'all_wrong': all(e['is_error'] for e in errors.values()),
        }
        all_errors_data.append(row)

df_all = pd.DataFrame(all_errors_data)
df_all.to_csv(output_dir / 'all_errors_combined.csv', index=False, encoding='utf-8-sig')
print(f"Saved: all_errors_combined.csv ({len(df_all)} rows)")

# =============================================================================
# 2. COMMON ERRORS - Samples ALL models got wrong
# =============================================================================
print("\n" + "="*70)
print("Creating: common_errors_all_wrong.csv")
print("="*70)

df_common = df_all[df_all['all_wrong'] == True].copy()
df_common.to_csv(output_dir / 'common_errors_all_wrong.csv', index=False, encoding='utf-8-sig')
print(f"Saved: common_errors_all_wrong.csv ({len(df_common)} rows)")

# =============================================================================
# 3. UNIQUE ERRORS for each model (errors ONLY this model made)
# =============================================================================
print("\n" + "="*70)
print("Creating unique error files for each model...")
print("="*70)

for model_name in ['sudabert', 'sudabert_v2', 'arabert']:
    other_models = [m for m in ['sudabert', 'sudabert_v2', 'arabert'] if m != model_name]
    
    unique_errors = []
    
    for idx, item in enumerate(test_data):
        true_label = item['label']
        true_id = LABEL2ID[true_label]
        
        # This model got it wrong
        this_model_wrong = all_predictions[model_name][idx] != true_id
        
        # Other models got it right
        others_correct = all(all_predictions[m][idx] == true_id for m in other_models)
        
        if this_model_wrong and others_correct:
            unique_errors.append({
                'index': idx,
                'text': item['text'],
                'true_label': true_label,
                'predicted_label': ID2LABEL[all_predictions[model_name][idx]],
                'error_type': f"{true_label} -> {ID2LABEL[all_predictions[model_name][idx]]}"
            })
    
    df_unique = pd.DataFrame(unique_errors)
    filename = f'unique_errors_{model_name}.csv'
    df_unique.to_csv(output_dir / filename, index=False, encoding='utf-8-sig')
    print(f"Saved: {filename} ({len(df_unique)} rows)")

# =============================================================================
# 4. ERROR SUMMARY for each model
# =============================================================================
print("\n" + "="*70)
print("Creating: errors_by_model.csv (individual model errors)")
print("="*70)

for model_name in ['sudabert', 'sudabert_v2', 'arabert']:
    model_errors = []
    
    for idx, item in enumerate(test_data):
        true_label = item['label']
        true_id = LABEL2ID[true_label]
        pred_id = all_predictions[model_name][idx]
        
        if pred_id != true_id:
            model_errors.append({
                'index': idx,
                'text': item['text'],
                'true_label': true_label,
                'predicted_label': ID2LABEL[pred_id],
                'error_type': f"{true_label} -> {ID2LABEL[pred_id]}"
            })
    
    df_model = pd.DataFrame(model_errors)
    filename = f'all_errors_{model_name}.csv'
    df_model.to_csv(output_dir / filename, index=False, encoding='utf-8-sig')
    print(f"Saved: {filename} ({len(df_model)} rows)")

# =============================================================================
# 5. SUMMARY STATISTICS
# =============================================================================
print("\n" + "="*70)
print("SUMMARY")
print("="*70)

print(f"\nTotal test samples: {len(test_data)}")
print(f"Samples with any error: {len(df_all)}")
print(f"Samples ALL models wrong: {len(df_common)}")

print("\nErrors per model:")
for model_name in ['sudabert', 'sudabert_v2', 'arabert']:
    errors = sum(1 for i, item in enumerate(test_data) if all_predictions[model_name][i] != LABEL2ID[item['label']])
    print(f"  {model_name}: {errors} errors ({100*errors/len(test_data):.1f}%)")

print("\nUnique errors (only this model wrong):")
for model_name in ['sudabert', 'sudabert_v2', 'arabert']:
    df = pd.read_csv(output_dir / f'unique_errors_{model_name}.csv')
    print(f"  {model_name}: {len(df)} unique errors")

print("\n" + "="*70)
print("FILES CREATED:")
print("="*70)
for f in output_dir.glob('*.csv'):
    print(f"  {f.name}")

print("\nDone!")
