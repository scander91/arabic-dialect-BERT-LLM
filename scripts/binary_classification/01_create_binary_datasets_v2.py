#!/usr/bin/env python3
"""
Binary Dialect Classification Dataset Creator - V2
Creates balanced SD vs ARA datasets (BOTH train AND test) from QADI, NADI, and Sudanese corpus.

Author: Research Team
Date: January 2026
Version: 2 - Balanced test sets
"""

import json
import random
import os
import sys
from collections import Counter
from datetime import datetime

RANDOM_SEED = 42
random.seed(RANDOM_SEED)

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
    "output_dir": "data/splits/Binary-Classification-Balanced",
    "sd_source_ratio": {"old": 0.70, "new": 0.30},
}


def log(message, level="INFO"):
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    print(f"[{timestamp}] [{level}] {message}")


def load_json(filepath):
    with open(filepath, 'r', encoding='utf-8') as f:
        data = json.load(f)
    log(f"Loaded {len(data)} samples from {filepath}")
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
        log(f"Loaded {len(clean_lines)} lines from {os.path.basename(filepath)}")
    
    return all_lines


def main():
    log("=" * 60)
    log("BINARY DATASET CREATOR V2 - BALANCED TRAIN & TEST")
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
    
    # Shuffle corpus
    random.shuffle(old_corpus)
    random.shuffle(new_corpus)
    
    # Track corpus usage
    old_idx = 0
    new_idx = 0
    
    # ===== PHASE 2: Analyze distributions =====
    log("=" * 60)
    log("PHASE 2: Analyzing distributions...")
    
    qadi_train_dist = Counter([x['label'] for x in qadi_train])
    qadi_test_dist = Counter([x['label'] for x in qadi_test])
    nadi_train_dist = Counter([x['label'] for x in nadi_train])
    nadi_test_dist = Counter([x['label'] for x in nadi_test])
    
    log(f"QADI Train: {len(qadi_train_dist)} dialects, SD={qadi_train_dist.get('SD', 0)}")
    log(f"QADI Test:  {len(qadi_test_dist)} dialects, SD={qadi_test_dist.get('SD', 0)}")
    log(f"NADI Train: {len(nadi_train_dist)} dialects, SD={nadi_train_dist.get('SD', 0)}")
    log(f"NADI Test:  {len(nadi_test_dist)} dialects, SD={nadi_test_dist.get('SD', 0)}")
    
    # Get non-SD countries
    qadi_non_sd_train = {k: v for k, v in qadi_train_dist.items() if k != 'SD'}
    qadi_non_sd_test = {k: v for k, v in qadi_test_dist.items() if k != 'SD' and k != 'MSA'}
    nadi_non_sd_train = {k: v for k, v in nadi_train_dist.items() if k != 'SD'}
    nadi_non_sd_test = {k: v for k, v in nadi_test_dist.items() if k != 'SD'}
    
    qadi_train_min = min(qadi_non_sd_train.values())
    qadi_test_min = min(qadi_non_sd_test.values())
    nadi_train_min = min(nadi_non_sd_train.values())
    nadi_test_min = min(nadi_non_sd_test.values())
    
    log(f"QADI Train: {len(qadi_non_sd_train)} non-SD countries, min={qadi_train_min}")
    log(f"QADI Test:  {len(qadi_non_sd_test)} non-SD countries, min={qadi_test_min}")
    log(f"NADI Train: {len(nadi_non_sd_train)} non-SD countries, min={nadi_train_min}")
    log(f"NADI Test:  {len(nadi_non_sd_test)} non-SD countries, min={nadi_test_min}")
    
    # ===== PHASE 3: Create QADI-Binary TRAIN =====
    log("=" * 60)
    log("PHASE 3: Creating QADI-Binary TRAIN (balanced)...")
    
    samples_per_country = qadi_train_min
    num_countries = len(qadi_non_sd_train)
    total_ara = samples_per_country * num_countries
    total_sd = total_ara
    
    log(f"  Samples per country: {samples_per_country}")
    log(f"  Number of countries: {num_countries}")
    log(f"  Total ARA: {total_ara}, Total SD: {total_sd}")
    
    # Sample ARA
    qadi_train_ara = []
    for country in qadi_non_sd_train.keys():
        country_data = [x for x in qadi_train if x['label'] == country]
        sampled = random.sample(country_data, samples_per_country)
        for item in sampled:
            qadi_train_ara.append({
                "id": item.get("id", ""),
                "text": item["text"],
                "label": "ARA",
                "original_label": item["label"],
                "source": "QADI"
            })
    
    # Sample SD from corpus
    old_needed = int(total_sd * CONFIG["sd_source_ratio"]["old"])
    new_needed = total_sd - old_needed
    
    qadi_train_sd = []
    for text in old_corpus[old_idx:old_idx + old_needed]:
        qadi_train_sd.append({
            "id": f"qadi_train_sd_old_{len(qadi_train_sd)}",
            "text": text,
            "label": "SD",
            "original_label": "SD",
            "source": "OLD_CORPUS"
        })
    old_idx += old_needed
    
    for text in new_corpus[new_idx:new_idx + new_needed]:
        qadi_train_sd.append({
            "id": f"qadi_train_sd_new_{len(qadi_train_sd)}",
            "text": text,
            "label": "SD",
            "original_label": "SD",
            "source": "NEW_CORPUS"
        })
    new_idx += new_needed
    
    qadi_binary_train = qadi_train_ara + qadi_train_sd
    random.shuffle(qadi_binary_train)
    log(f"  QADI Train: {len(qadi_binary_train)} (ARA: {len(qadi_train_ara)}, SD: {len(qadi_train_sd)})")
    
    # ===== PHASE 4: Create QADI-Binary TEST (BALANCED) =====
    log("=" * 60)
    log("PHASE 4: Creating QADI-Binary TEST (balanced)...")
    
    samples_per_country_test = qadi_test_min
    num_countries_test = len(qadi_non_sd_test)
    total_ara_test = samples_per_country_test * num_countries_test
    total_sd_test = total_ara_test
    
    log(f"  Samples per country: {samples_per_country_test}")
    log(f"  Number of countries: {num_countries_test}")
    log(f"  Total ARA: {total_ara_test}, Total SD: {total_sd_test}")
    
    # Sample ARA from test
    qadi_test_ara = []
    for country in qadi_non_sd_test.keys():
        country_data = [x for x in qadi_test if x['label'] == country]
        sampled = random.sample(country_data, min(samples_per_country_test, len(country_data)))
        for item in sampled:
            qadi_test_ara.append({
                "id": item.get("id", ""),
                "text": item["text"],
                "label": "ARA",
                "original_label": item["label"],
                "source": "QADI"
            })
    
    # Sample SD from corpus for test
    old_needed_test = int(total_sd_test * CONFIG["sd_source_ratio"]["old"])
    new_needed_test = total_sd_test - old_needed_test
    
    qadi_test_sd = []
    for text in old_corpus[old_idx:old_idx + old_needed_test]:
        qadi_test_sd.append({
            "id": f"qadi_test_sd_old_{len(qadi_test_sd)}",
            "text": text,
            "label": "SD",
            "original_label": "SD",
            "source": "OLD_CORPUS"
        })
    old_idx += old_needed_test
    
    for text in new_corpus[new_idx:new_idx + new_needed_test]:
        qadi_test_sd.append({
            "id": f"qadi_test_sd_new_{len(qadi_test_sd)}",
            "text": text,
            "label": "SD",
            "original_label": "SD",
            "source": "NEW_CORPUS"
        })
    new_idx += new_needed_test
    
    qadi_binary_test = qadi_test_ara + qadi_test_sd
    random.shuffle(qadi_binary_test)
    log(f"  QADI Test: {len(qadi_binary_test)} (ARA: {len(qadi_test_ara)}, SD: {len(qadi_test_sd)})")
    
    # ===== PHASE 5: Create NADI-Binary TRAIN =====
    log("=" * 60)
    log("PHASE 5: Creating NADI-Binary TRAIN (balanced)...")
    
    samples_per_country = nadi_train_min
    num_countries = len(nadi_non_sd_train)
    total_ara = samples_per_country * num_countries
    total_sd = total_ara
    
    log(f"  Samples per country: {samples_per_country}")
    log(f"  Number of countries: {num_countries}")
    log(f"  Total ARA: {total_ara}, Total SD: {total_sd}")
    
    # Sample ARA
    nadi_train_ara = []
    for country in nadi_non_sd_train.keys():
        country_data = [x for x in nadi_train if x['label'] == country]
        sampled = random.sample(country_data, samples_per_country)
        for item in sampled:
            nadi_train_ara.append({
                "id": item.get("id", ""),
                "text": item["text"],
                "label": "ARA",
                "original_label": item["label"],
                "source": "NADI"
            })
    
    # Sample SD
    old_needed = int(total_sd * CONFIG["sd_source_ratio"]["old"])
    new_needed = total_sd - old_needed
    
    nadi_train_sd = []
    for text in old_corpus[old_idx:old_idx + old_needed]:
        nadi_train_sd.append({
            "id": f"nadi_train_sd_old_{len(nadi_train_sd)}",
            "text": text,
            "label": "SD",
            "original_label": "SD",
            "source": "OLD_CORPUS"
        })
    old_idx += old_needed
    
    for text in new_corpus[new_idx:new_idx + new_needed]:
        nadi_train_sd.append({
            "id": f"nadi_train_sd_new_{len(nadi_train_sd)}",
            "text": text,
            "label": "SD",
            "original_label": "SD",
            "source": "NEW_CORPUS"
        })
    new_idx += new_needed
    
    nadi_binary_train = nadi_train_ara + nadi_train_sd
    random.shuffle(nadi_binary_train)
    log(f"  NADI Train: {len(nadi_binary_train)} (ARA: {len(nadi_train_ara)}, SD: {len(nadi_train_sd)})")
    
    # ===== PHASE 6: Create NADI-Binary TEST (BALANCED) =====
    log("=" * 60)
    log("PHASE 6: Creating NADI-Binary TEST (balanced)...")
    
    samples_per_country_test = nadi_test_min
    num_countries_test = len(nadi_non_sd_test)
    total_ara_test = samples_per_country_test * num_countries_test
    total_sd_test = total_ara_test
    
    log(f"  Samples per country: {samples_per_country_test}")
    log(f"  Number of countries: {num_countries_test}")
    log(f"  Total ARA: {total_ara_test}, Total SD: {total_sd_test}")
    
    # Sample ARA from test
    nadi_test_ara = []
    for country in nadi_non_sd_test.keys():
        country_data = [x for x in nadi_test if x['label'] == country]
        sampled = random.sample(country_data, min(samples_per_country_test, len(country_data)))
        for item in sampled:
            nadi_test_ara.append({
                "id": item.get("id", ""),
                "text": item["text"],
                "label": "ARA",
                "original_label": item["label"],
                "source": "NADI"
            })
    
    # Sample SD from corpus
    old_needed_test = int(total_sd_test * CONFIG["sd_source_ratio"]["old"])
    new_needed_test = total_sd_test - old_needed_test
    
    nadi_test_sd = []
    for text in old_corpus[old_idx:old_idx + old_needed_test]:
        nadi_test_sd.append({
            "id": f"nadi_test_sd_old_{len(nadi_test_sd)}",
            "text": text,
            "label": "SD",
            "original_label": "SD",
            "source": "OLD_CORPUS"
        })
    old_idx += old_needed_test
    
    for text in new_corpus[new_idx:new_idx + new_needed_test]:
        nadi_test_sd.append({
            "id": f"nadi_test_sd_new_{len(nadi_test_sd)}",
            "text": text,
            "label": "SD",
            "original_label": "SD",
            "source": "NEW_CORPUS"
        })
    new_idx += new_needed_test
    
    nadi_binary_test = nadi_test_ara + nadi_test_sd
    random.shuffle(nadi_binary_test)
    log(f"  NADI Test: {len(nadi_binary_test)} (ARA: {len(nadi_test_ara)}, SD: {len(nadi_test_sd)})")
    
    # ===== PHASE 7: Save datasets =====
    log("=" * 60)
    log("PHASE 7: Saving datasets...")
    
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
        dist = Counter([x['label'] for x in data])
        log(f"  Saved {filename}: {len(data)} samples, {dict(dist)}")
    
    # Save metadata
    metadata = {
        "created_at": datetime.now().isoformat(),
        "random_seed": RANDOM_SEED,
        "version": "2 - Balanced train AND test",
        "sd_source_ratio": CONFIG["sd_source_ratio"],
        "qadi_binary": {
            "train_total": len(qadi_binary_train),
            "train_ara": len(qadi_train_ara),
            "train_sd": len(qadi_train_sd),
            "test_total": len(qadi_binary_test),
            "test_ara": len(qadi_test_ara),
            "test_sd": len(qadi_test_sd),
        },
        "nadi_binary": {
            "train_total": len(nadi_binary_train),
            "train_ara": len(nadi_train_ara),
            "train_sd": len(nadi_train_sd),
            "test_total": len(nadi_binary_test),
            "test_ara": len(nadi_test_ara),
            "test_sd": len(nadi_test_sd),
        },
        "corpus_usage": {
            "old_corpus_used": old_idx,
            "new_corpus_used": new_idx,
        }
    }
    
    with open(os.path.join(output_dir, "metadata.json"), 'w') as f:
        json.dump(metadata, f, indent=2)
    
    # ===== SUMMARY =====
    log("=" * 60)
    log("SUMMARY - ALL BALANCED")
    log("=" * 60)
    log(f"QADI-Binary Train: {len(qadi_binary_train):,} (ARA: {len(qadi_train_ara):,}, SD: {len(qadi_train_sd):,})")
    log(f"QADI-Binary Test:  {len(qadi_binary_test):,} (ARA: {len(qadi_test_ara):,}, SD: {len(qadi_test_sd):,})")
    log(f"NADI-Binary Train: {len(nadi_binary_train):,} (ARA: {len(nadi_train_ara):,}, SD: {len(nadi_train_sd):,})")
    log(f"NADI-Binary Test:  {len(nadi_binary_test):,} (ARA: {len(nadi_test_ara):,}, SD: {len(nadi_test_sd):,})")
    log(f"Corpus used: Old={old_idx:,}, New={new_idx:,}")
    log("=" * 60)
    log("DATASET CREATION COMPLETE")
    log("=" * 60)


if __name__ == "__main__":
    main()
