#!/usr/bin/env python3
"""
Binary Dialect Classification Dataset Creator
Creates balanced SD vs ARA datasets from QADI, NADI, and Sudanese corpus.

Author: Research Team
Date: January 2026
"""

import json
import random
import os
import sys
from collections import Counter
from datetime import datetime

# Set seed for reproducibility
RANDOM_SEED = 42
random.seed(RANDOM_SEED)

# Configuration
CONFIG = {
    "qadi_train": "data/splits/QADI-Original/train.json",
    "qadi_test": "data/splits/QADI-Original/test.json",
    "nadi_train": "data/splits/NADI-Original/train.json",
    "nadi_test": "data/splits/NADI-Original/test.json",
    "old_corpus_files": [
        "data/raw/Sudanese_txt_cleaned_all/Sudanese_txt_cleaned_twitter.txt",
        "data/raw/Sudanese_txt_cleaned_all/Sudanese_txt_cleaned_telegram_mukh.txt",
        "data/raw/Sudanese_txt_cleaned_all/Sudanese_txt_cleaned_telegram_yah.txt",
        "data/raw/Sudanese_txt_cleaned_all/Sudanese_txt_cleaned_telegram_nabigh.txt",
    ],
    "new_corpus_file": "data/raw/Sudanese_new_only/sudanese_telegram_ALL_cleaned.txt",
    "output_dir": "data/splits/Binary-Classification",
    "sd_source_ratio": {"old": 0.70, "new": 0.30},
}


def log(message, level="INFO"):
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    print(f"[{timestamp}] [{level}] {message}")


def load_json(filepath):
    try:
        with open(filepath, 'r', encoding='utf-8') as f:
            data = json.load(f)
        log(f"Loaded {len(data)} samples from {filepath}")
        return data
    except Exception as e:
        log(f"Error loading {filepath}: {e}", "ERROR")
        sys.exit(1)


def load_corpus_lines(filepaths):
    all_lines = []
    for filepath in filepaths:
        try:
            with open(filepath, 'r', encoding='utf-8') as f:
                lines = f.readlines()
            
            start_idx = 0
            if lines and lines[0].strip().lower() == "text":
                start_idx = 1
                log(f"Skipping header in {filepath}")
            
            clean_lines = []
            for line in lines[start_idx:]:
                line = line.strip()
                if line and len(line) > 10:
                    clean_lines.append(line)
            
            all_lines.extend(clean_lines)
            log(f"Loaded {len(clean_lines)} lines from {os.path.basename(filepath)}")
        except Exception as e:
            log(f"Error loading {filepath}: {e}", "ERROR")
            sys.exit(1)
    
    return all_lines


def main():
    log("=" * 60)
    log("BINARY DIALECT CLASSIFICATION DATASET CREATOR")
    log("=" * 60)
    
    # ===== PHASE 1: Load all data =====
    log("PHASE 1: Loading datasets...")
    
    qadi_train = load_json(CONFIG["qadi_train"])
    qadi_test = load_json(CONFIG["qadi_test"])
    nadi_train = load_json(CONFIG["nadi_train"])
    nadi_test = load_json(CONFIG["nadi_test"])
    
    log("Loading Sudanese corpus...")
    old_corpus = load_corpus_lines(CONFIG["old_corpus_files"])
    new_corpus = load_corpus_lines([CONFIG["new_corpus_file"]])
    
    log(f"Old corpus total: {len(old_corpus)}")
    log(f"New corpus total: {len(new_corpus)}")
    
    # ===== PHASE 2: Analyze distributions =====
    log("=" * 60)
    log("PHASE 2: Analyzing distributions...")
    
    qadi_dist = Counter([x['label'] for x in qadi_train])
    nadi_dist = Counter([x['label'] for x in nadi_train])
    
    log(f"QADI: {len(qadi_dist)} dialects, SD={qadi_dist.get('SD', 0)}")
    log(f"NADI: {len(nadi_dist)} dialects, SD={nadi_dist.get('SD', 0)}")
    
    # Get non-SD countries and minimum
    qadi_non_sd = {k: v for k, v in qadi_dist.items() if k != 'SD'}
    nadi_non_sd = {k: v for k, v in nadi_dist.items() if k != 'SD'}
    
    qadi_min = min(qadi_non_sd.values())
    nadi_min = min(nadi_non_sd.values())
    
    log(f"QADI: {len(qadi_non_sd)} non-SD countries, min={qadi_min}")
    log(f"NADI: {len(nadi_non_sd)} non-SD countries, min={nadi_min}")
    
    # ===== PHASE 3: Create QADI-Binary =====
    log("=" * 60)
    log("PHASE 3: Creating QADI-Binary dataset...")
    
    samples_per_country = qadi_min
    num_countries = len(qadi_non_sd)
    total_ara_needed = samples_per_country * num_countries
    total_sd_needed = total_ara_needed
    
    log(f"  Samples per country: {samples_per_country}")
    log(f"  Number of countries: {num_countries}")
    log(f"  Total ARA needed: {total_ara_needed}")
    log(f"  Total SD needed: {total_sd_needed}")
    
    # Sample ARA from each country
    qadi_ara_samples = []
    for country in qadi_non_sd.keys():
        country_data = [x for x in qadi_train if x['label'] == country]
        sampled = random.sample(country_data, samples_per_country)
        for item in sampled:
            qadi_ara_samples.append({
                "id": item.get("id", ""),
                "text": item["text"],
                "label": "ARA",
                "original_label": item["label"],
                "source": "QADI"
            })
    
    log(f"  Sampled ARA: {len(qadi_ara_samples)}")
    
    # Sample SD from corpus
    old_needed = int(total_sd_needed * CONFIG["sd_source_ratio"]["old"])
    new_needed = total_sd_needed - old_needed
    
    log(f"  SD from old corpus (70%): {old_needed}")
    log(f"  SD from new corpus (30%): {new_needed}")
    
    random.shuffle(old_corpus)
    random.shuffle(new_corpus)
    
    qadi_sd_samples = []
    for i, text in enumerate(old_corpus[:old_needed]):
        qadi_sd_samples.append({
            "id": f"qadi_sd_old_{i}",
            "text": text,
            "label": "SD",
            "original_label": "SD",
            "source": "OLD_CORPUS"
        })
    
    for i, text in enumerate(new_corpus[:new_needed]):
        qadi_sd_samples.append({
            "id": f"qadi_sd_new_{i}",
            "text": text,
            "label": "SD",
            "original_label": "SD",
            "source": "NEW_CORPUS"
        })
    
    log(f"  Sampled SD: {len(qadi_sd_samples)}")
    
    # Combine
    qadi_binary_train = qadi_ara_samples + qadi_sd_samples
    random.shuffle(qadi_binary_train)
    
    # Create test set (re-label only)
    qadi_binary_test = []
    for item in qadi_test:
        qadi_binary_test.append({
            "id": item.get("id", ""),
            "text": item["text"],
            "label": "SD" if item["label"] == "SD" else "ARA",
            "original_label": item["label"],
            "source": "QADI"
        })
    
    qadi_test_dist = Counter([x['label'] for x in qadi_binary_test])
    log(f"  QADI-Binary Train: {len(qadi_binary_train)}")
    log(f"  QADI-Binary Test: {len(qadi_binary_test)} (ARA={qadi_test_dist['ARA']}, SD={qadi_test_dist['SD']})")
    
    # ===== PHASE 4: Create NADI-Binary =====
    log("=" * 60)
    log("PHASE 4: Creating NADI-Binary dataset...")
    
    samples_per_country = nadi_min
    num_countries = len(nadi_non_sd)
    total_ara_needed = samples_per_country * num_countries
    total_sd_needed = total_ara_needed
    
    log(f"  Samples per country: {samples_per_country}")
    log(f"  Number of countries: {num_countries}")
    log(f"  Total ARA needed: {total_ara_needed}")
    log(f"  Total SD needed: {total_sd_needed}")
    
    # Sample ARA from each country
    nadi_ara_samples = []
    for country in nadi_non_sd.keys():
        country_data = [x for x in nadi_train if x['label'] == country]
        sampled = random.sample(country_data, samples_per_country)
        for item in sampled:
            nadi_ara_samples.append({
                "id": item.get("id", ""),
                "text": item["text"],
                "label": "ARA",
                "original_label": item["label"],
                "source": "NADI"
            })
    
    log(f"  Sampled ARA: {len(nadi_ara_samples)}")
    
    # Sample SD from corpus (use different samples)
    old_needed = int(total_sd_needed * CONFIG["sd_source_ratio"]["old"])
    new_needed = total_sd_needed - old_needed
    
    # Use samples AFTER what was used for QADI
    qadi_old_used = int(len(qadi_sd_samples) * CONFIG["sd_source_ratio"]["old"])
    qadi_new_used = len(qadi_sd_samples) - qadi_old_used
    
    nadi_sd_samples = []
    for i, text in enumerate(old_corpus[qadi_old_used:qadi_old_used + old_needed]):
        nadi_sd_samples.append({
            "id": f"nadi_sd_old_{i}",
            "text": text,
            "label": "SD",
            "original_label": "SD",
            "source": "OLD_CORPUS"
        })
    
    for i, text in enumerate(new_corpus[qadi_new_used:qadi_new_used + new_needed]):
        nadi_sd_samples.append({
            "id": f"nadi_sd_new_{i}",
            "text": text,
            "label": "SD",
            "original_label": "SD",
            "source": "NEW_CORPUS"
        })
    
    log(f"  Sampled SD: {len(nadi_sd_samples)}")
    
    # Combine
    nadi_binary_train = nadi_ara_samples + nadi_sd_samples
    random.shuffle(nadi_binary_train)
    
    # Create test set (re-label only)
    nadi_binary_test = []
    for item in nadi_test:
        nadi_binary_test.append({
            "id": item.get("id", ""),
            "text": item["text"],
            "label": "SD" if item["label"] == "SD" else "ARA",
            "original_label": item["label"],
            "source": "NADI"
        })
    
    nadi_test_dist = Counter([x['label'] for x in nadi_binary_test])
    log(f"  NADI-Binary Train: {len(nadi_binary_train)}")
    log(f"  NADI-Binary Test: {len(nadi_binary_test)} (ARA={nadi_test_dist['ARA']}, SD={nadi_test_dist['SD']})")
    
    # ===== PHASE 5: Save datasets =====
    log("=" * 60)
    log("PHASE 5: Saving datasets...")
    
    output_dir = CONFIG["output_dir"]
    os.makedirs(output_dir, exist_ok=True)
    
    datasets = {
        "QADI-Binary_train.json": qadi_binary_train,
        "QADI-Binary_test.json": qadi_binary_test,
        "NADI-Binary_train.json": nadi_binary_train,
        "NADI-Binary_test.json": nadi_binary_test,
    }
    
    for filename, data in datasets.items():
        filepath = os.path.join(output_dir, filename)
        with open(filepath, 'w', encoding='utf-8') as f:
            json.dump(data, f, ensure_ascii=False, indent=2)
        log(f"  Saved {filename}: {len(data)} samples")
    
    # Save metadata
    metadata = {
        "created_at": datetime.now().isoformat(),
        "random_seed": RANDOM_SEED,
        "sd_source_ratio": CONFIG["sd_source_ratio"],
        "qadi_binary": {
            "train_total": len(qadi_binary_train),
            "train_ara": len(qadi_ara_samples),
            "train_sd": len(qadi_sd_samples),
            "test_total": len(qadi_binary_test),
            "test_ara": qadi_test_dist["ARA"],
            "test_sd": qadi_test_dist["SD"],
            "samples_per_country": qadi_min,
            "num_countries": len(qadi_non_sd),
        },
        "nadi_binary": {
            "train_total": len(nadi_binary_train),
            "train_ara": len(nadi_ara_samples),
            "train_sd": len(nadi_sd_samples),
            "test_total": len(nadi_binary_test),
            "test_ara": nadi_test_dist["ARA"],
            "test_sd": nadi_test_dist["SD"],
            "samples_per_country": nadi_min,
            "num_countries": len(nadi_non_sd),
        },
    }
    
    with open(os.path.join(output_dir, "metadata.json"), 'w') as f:
        json.dump(metadata, f, indent=2)
    log(f"  Saved metadata.json")
    
    # ===== PHASE 6: Verify =====
    log("=" * 60)
    log("PHASE 6: Verification...")
    
    for filename, expected in datasets.items():
        filepath = os.path.join(output_dir, filename)
        with open(filepath, 'r', encoding='utf-8') as f:
            loaded = json.load(f)
        if len(loaded) != len(expected):
            log(f"  ERROR: {filename} mismatch!", "ERROR")
            sys.exit(1)
        dist = Counter([x['label'] for x in loaded])
        log(f"  Verified {filename}: {len(loaded)} samples, {dict(dist)}")
    
    # ===== SUMMARY =====
    log("=" * 60)
    log("SUMMARY")
    log("=" * 60)
    log(f"QADI-Binary Train: {len(qadi_binary_train):,} (ARA: {len(qadi_ara_samples):,}, SD: {len(qadi_sd_samples):,})")
    log(f"QADI-Binary Test:  {len(qadi_binary_test):,} (ARA: {qadi_test_dist['ARA']:,}, SD: {qadi_test_dist['SD']:,})")
    log(f"NADI-Binary Train: {len(nadi_binary_train):,} (ARA: {len(nadi_ara_samples):,}, SD: {len(nadi_sd_samples):,})")
    log(f"NADI-Binary Test:  {len(nadi_binary_test):,} (ARA: {nadi_test_dist['ARA']:,}, SD: {nadi_test_dist['SD']:,})")
    log("=" * 60)
    log("DATASET CREATION COMPLETE")
    log("=" * 60)


if __name__ == "__main__":
    main()
