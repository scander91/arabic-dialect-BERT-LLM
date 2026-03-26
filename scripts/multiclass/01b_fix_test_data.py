#!/usr/bin/env python3
"""
Fix test data by removing MSA samples (not in training data)
"""

import json
import os
from collections import Counter

def log(msg):
    print(f"[INFO] {msg}")

# Fix both baseline and augmented test sets
for dataset_dir in ["data/splits/Multiclass-Baseline", "data/splits/Multiclass-Augmented"]:
    test_path = os.path.join(dataset_dir, "test.json")
    
    log(f"Processing {test_path}")
    
    with open(test_path, 'r', encoding='utf-8') as f:
        test_data = json.load(f)
    
    original_count = len(test_data)
    original_dist = Counter([x['label'] for x in test_data])
    log(f"  Original: {original_count} samples, MSA={original_dist.get('MSA', 0)}")
    
    # Remove MSA
    test_data_filtered = [x for x in test_data if x['label'] != 'MSA']
    
    new_count = len(test_data_filtered)
    new_dist = Counter([x['label'] for x in test_data_filtered])
    log(f"  After removing MSA: {new_count} samples")
    log(f"  Removed: {original_count - new_count} MSA samples")
    
    # Save
    with open(test_path, 'w', encoding='utf-8') as f:
        json.dump(test_data_filtered, f, ensure_ascii=False, indent=2)
    
    log(f"  Saved to {test_path}")

log("\n=== Verification ===")
for dataset_dir in ["data/splits/Multiclass-Baseline", "data/splits/Multiclass-Augmented"]:
    test_path = os.path.join(dataset_dir, "test.json")
    with open(test_path) as f:
        data = json.load(f)
    labels = set([x['label'] for x in data])
    print(f"{dataset_dir}: {len(data)} samples, {len(labels)} labels")
    if 'MSA' in labels:
        print("  WARNING: MSA still exists!")
    else:
        print("  OK: No MSA")

