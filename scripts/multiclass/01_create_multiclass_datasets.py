#!/usr/bin/env python3
"""
Create Multi-class Datasets for Dialect Classification
- Baseline: QADI Original (18 dialects, SD=1.84%)
- Augmented: QADI + SD augmentation (SD~5.4%)

Author: Research Team
Date: January 2026
"""

import json
import random
import os
from datetime import datetime
from collections import Counter

RANDOM_SEED = 42
random.seed(RANDOM_SEED)

CONFIG = {
    "qadi_train": "data/splits/QADI-Original/train.json",
    "qadi_val": "data/splits/QADI-Original/val.json",
    "qadi_test": "data/splits/QADI-Original/test.json",
    "old_corpus_files": [
        "data/raw/Sudanese_txt_cleaned_all/Sudanese_txt_cleaned_twitter.txt",
        "data/raw/Sudanese_txt_cleaned_all/Sudanese_txt_cleaned_telegram_mukh.txt",
        "data/raw/Sudanese_txt_cleaned_all/Sudanese_txt_cleaned_telegram_yah.txt",
        "data/raw/Sudanese_txt_cleaned_all/Sudanese_txt_cleaned_telegram_nabigh.txt",
    ],
    "new_corpus_file": "data/raw/Sudanese_new_only/sudanese_telegram_ALL_cleaned.txt",
    "output_dir_baseline": "data/splits/Multiclass-Baseline",
    "output_dir_augmented": "data/splits/Multiclass-Augmented",
    "augmentation_size": 8836,  # To reach average
    "sd_source_ratio": {"old": 0.70, "new": 0.30},
}


def log(message, level="INFO"):
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    print(f"[{timestamp}] [{level}] {message}")


def load_json(filepath):
    with open(filepath, 'r', encoding='utf-8') as f:
        data = json.load(f)
    log(f"Loaded {len(data):,} samples from {filepath}")
    return data


def load_corpus_lines(filepaths):
    all_lines = []
    for filepath in filepaths:
        with open(filepath, 'r', encoding='utf-8') as f:
            lines = f.readlines()
        
        start_idx = 0
        if lines and lines[0].strip().lower() == "text":
            start_idx = 1
        
        clean_lines = []
        for line in lines[start_idx:]:
            line = line.strip()
            if line and len(line) > 10:
                clean_lines.append(line)
        
        all_lines.extend(clean_lines)
        log(f"Loaded {len(clean_lines):,} lines from {os.path.basename(filepath)}")
    
    return all_lines


def save_dataset(data, filepath):
    with open(filepath, 'w', encoding='utf-8') as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
    log(f"Saved {len(data):,} samples to {filepath}")


def main():
    log("=" * 70)
    log("MULTI-CLASS DATASET CREATION")
    log("=" * 70)
    
    # ===== PHASE 1: Load QADI data =====
    log("\nPHASE 1: Loading QADI data...")
    
    qadi_train = load_json(CONFIG["qadi_train"])
    qadi_val = load_json(CONFIG["qadi_val"])
    qadi_test = load_json(CONFIG["qadi_test"])
    
    # ===== PHASE 2: Create Baseline Dataset =====
    log("\n" + "=" * 70)
    log("PHASE 2: Creating BASELINE dataset (no augmentation)")
    log("=" * 70)
    
    os.makedirs(CONFIG["output_dir_baseline"], exist_ok=True)
    
    # Copy QADI as-is for baseline
    save_dataset(qadi_train, os.path.join(CONFIG["output_dir_baseline"], "train.json"))
    save_dataset(qadi_val, os.path.join(CONFIG["output_dir_baseline"], "val.json"))
    save_dataset(qadi_test, os.path.join(CONFIG["output_dir_baseline"], "test.json"))
    
    baseline_dist = Counter([x['label'] for x in qadi_train])
    log(f"Baseline SD: {baseline_dist['SD']:,} ({baseline_dist['SD']/len(qadi_train)*100:.2f}%)")
    
    # ===== PHASE 3: Load Sudanese Corpus =====
    log("\n" + "=" * 70)
    log("PHASE 3: Loading Sudanese corpus for augmentation...")
    log("=" * 70)
    
    old_corpus = load_corpus_lines(CONFIG["old_corpus_files"])
    new_corpus = load_corpus_lines([CONFIG["new_corpus_file"]])
    
    log(f"Total old corpus: {len(old_corpus):,}")
    log(f"Total new corpus: {len(new_corpus):,}")
    
    random.shuffle(old_corpus)
    random.shuffle(new_corpus)
    
    # ===== PHASE 4: Create Augmented Dataset =====
    log("\n" + "=" * 70)
    log("PHASE 4: Creating AUGMENTED dataset")
    log("=" * 70)
    
    os.makedirs(CONFIG["output_dir_augmented"], exist_ok=True)
    
    aug_size = CONFIG["augmentation_size"]
    old_needed = int(aug_size * CONFIG["sd_source_ratio"]["old"])
    new_needed = aug_size - old_needed
    
    log(f"Augmentation size: {aug_size:,}")
    log(f"  From old corpus (70%): {old_needed:,}")
    log(f"  From new corpus (30%): {new_needed:,}")
    
    # Create augmentation samples
    aug_samples = []
    
    for i, text in enumerate(old_corpus[:old_needed]):
        aug_samples.append({
            "id": f"aug_sd_old_{i}",
            "text": text,
            "label": "SD",
            "source": "OLD_CORPUS"
        })
    
    for i, text in enumerate(new_corpus[:new_needed]):
        aug_samples.append({
            "id": f"aug_sd_new_{i}",
            "text": text,
            "label": "SD",
            "source": "NEW_CORPUS"
        })
    
    log(f"Created {len(aug_samples):,} augmentation samples")
    
    # Combine with QADI train
    augmented_train = qadi_train + aug_samples
    random.shuffle(augmented_train)
    
    # Save augmented dataset
    save_dataset(augmented_train, os.path.join(CONFIG["output_dir_augmented"], "train.json"))
    save_dataset(qadi_val, os.path.join(CONFIG["output_dir_augmented"], "val.json"))
    save_dataset(qadi_test, os.path.join(CONFIG["output_dir_augmented"], "test.json"))
    
    augmented_dist = Counter([x['label'] for x in augmented_train])
    log(f"Augmented SD: {augmented_dist['SD']:,} ({augmented_dist['SD']/len(augmented_train)*100:.2f}%)")
    
    # ===== PHASE 5: Save Metadata =====
    log("\n" + "=" * 70)
    log("PHASE 5: Saving metadata")
    log("=" * 70)
    
    metadata = {
        "created_at": datetime.now().isoformat(),
        "random_seed": RANDOM_SEED,
        "baseline": {
            "train_size": len(qadi_train),
            "val_size": len(qadi_val),
            "test_size": len(qadi_test),
            "sd_count": baseline_dist['SD'],
            "sd_percentage": baseline_dist['SD'] / len(qadi_train) * 100,
            "num_classes": len(baseline_dist),
        },
        "augmented": {
            "train_size": len(augmented_train),
            "val_size": len(qadi_val),
            "test_size": len(qadi_test),
            "sd_count": augmented_dist['SD'],
            "sd_percentage": augmented_dist['SD'] / len(augmented_train) * 100,
            "augmentation_size": aug_size,
            "num_classes": len(augmented_dist),
        },
        "augmentation_config": CONFIG["sd_source_ratio"],
    }
    
    for output_dir in [CONFIG["output_dir_baseline"], CONFIG["output_dir_augmented"]]:
        with open(os.path.join(output_dir, "metadata.json"), 'w') as f:
            json.dump(metadata, f, indent=2)
    
    # ===== SUMMARY =====
    log("\n" + "=" * 70)
    log("SUMMARY")
    log("=" * 70)
    log(f"{'Dataset':<20} {'Train':>12} {'SD Count':>12} {'SD %':>10}")
    log("-" * 56)
    log(f"{'Baseline':<20} {len(qadi_train):>12,} {baseline_dist['SD']:>12,} {baseline_dist['SD']/len(qadi_train)*100:>9.2f}%")
    log(f"{'Augmented':<20} {len(augmented_train):>12,} {augmented_dist['SD']:>12,} {augmented_dist['SD']/len(augmented_train)*100:>9.2f}%")
    log("-" * 56)
    log(f"Test set (shared):   {len(qadi_test):,} samples, SD={Counter([x['label'] for x in qadi_test])['SD']}")
    log("\n" + "=" * 70)
    log("DATASET CREATION COMPLETE")
    log("=" * 70)


if __name__ == "__main__":
    main()
