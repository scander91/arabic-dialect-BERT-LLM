#!/usr/bin/env python3
"""
Dataset Token Analysis
Counts tokens in collected and combined datasets.
"""

import json
import os
from collections import Counter
from datetime import datetime

def print_header(title):
    print("\n" + "=" * 70)
    print(f" {title}")
    print("=" * 70)

def count_tokens_simple(text):
    """Simple whitespace tokenization"""
    return len(text.split())

def analyze_json_dataset(filepath, name):
    """Analyze a JSON dataset file"""
    if not os.path.exists(filepath):
        return None
    
    with open(filepath, 'r', encoding='utf-8') as f:
        data = json.load(f)
    
    total_samples = len(data)
    total_tokens = 0
    total_chars = 0
    label_counts = Counter()
    tokens_per_sample = []
    
    for item in data:
        text = item.get('text', item.get('sentence', ''))
        label = item.get('label', item.get('dialect', 'unknown'))
        
        tokens = count_tokens_simple(text)
        total_tokens += tokens
        total_chars += len(text)
        tokens_per_sample.append(tokens)
        label_counts[label] += 1
    
    avg_tokens = total_tokens / total_samples if total_samples > 0 else 0
    
    return {
        'name': name,
        'filepath': filepath,
        'total_samples': total_samples,
        'total_tokens': total_tokens,
        'total_chars': total_chars,
        'avg_tokens_per_sample': avg_tokens,
        'min_tokens': min(tokens_per_sample) if tokens_per_sample else 0,
        'max_tokens': max(tokens_per_sample) if tokens_per_sample else 0,
        'label_distribution': dict(label_counts)
    }

def analyze_txt_file(filepath, name):
    """Analyze a plain text file (one sentence per line)"""
    if not os.path.exists(filepath):
        return None
    
    with open(filepath, 'r', encoding='utf-8') as f:
        lines = f.readlines()
    
    total_samples = len(lines)
    total_tokens = 0
    total_chars = 0
    tokens_per_sample = []
    
    for line in lines:
        line = line.strip()
        if line:
            tokens = count_tokens_simple(line)
            total_tokens += tokens
            total_chars += len(line)
            tokens_per_sample.append(tokens)
    
    avg_tokens = total_tokens / total_samples if total_samples > 0 else 0
    
    return {
        'name': name,
        'filepath': filepath,
        'total_samples': total_samples,
        'total_tokens': total_tokens,
        'total_chars': total_chars,
        'avg_tokens_per_sample': avg_tokens,
        'min_tokens': min(tokens_per_sample) if tokens_per_sample else 0,
        'max_tokens': max(tokens_per_sample) if tokens_per_sample else 0,
    }

def print_dataset_stats(stats):
    """Print statistics for a dataset"""
    if stats is None:
        return
    
    print(f"\n  📁 {stats['name']}")
    print(f"     File: {stats['filepath']}")
    print(f"     Samples:     {stats['total_samples']:,}")
    print(f"     Total Tokens: {stats['total_tokens']:,}")
    print(f"     Total Chars:  {stats['total_chars']:,}")
    print(f"     Avg Tokens/Sample: {stats['avg_tokens_per_sample']:.1f}")
    print(f"     Min/Max Tokens: {stats['min_tokens']} / {stats['max_tokens']}")
    
    if 'label_distribution' in stats:
        print(f"     Labels: {stats['label_distribution']}")

def main():
    print("\n" + "=" * 70)
    print(" SUDANESE ARABIC DATASET - TOKEN ANALYSIS")
    print(f" Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print("=" * 70)
    
    # ============================================
    # 1. ORIGINAL/OLD DATASETS
    # ============================================
    print_header("1. ORIGINAL DATASETS (QADI & NADI)")
    
    # Check for original QADI/NADI data
    qadi_paths = [
        "data/QADI/QADI_train.txt",
        "data/QADI/train.txt",
        "data/raw/QADI_train.txt",
        "data/QADI_train.json",
    ]
    
    nadi_paths = [
        "data/NADI/NADI_train.txt", 
        "data/NADI/train.txt",
        "data/raw/NADI_train.txt",
        "data/NADI_train.json",
    ]
    
    for path in qadi_paths:
        if os.path.exists(path):
            if path.endswith('.json'):
                stats = analyze_json_dataset(path, "QADI Original")
            else:
                stats = analyze_txt_file(path, "QADI Original")
            print_dataset_stats(stats)
            break
    
    for path in nadi_paths:
        if os.path.exists(path):
            if path.endswith('.json'):
                stats = analyze_json_dataset(path, "NADI Original")
            else:
                stats = analyze_txt_file(path, "NADI Original")
            print_dataset_stats(stats)
            break

    # ============================================
    # 2. COLLECTED SUDANESE CORPUS (NEW)
    # ============================================
    print_header("2. COLLECTED SUDANESE CORPUS (War Period 2023-2025)")
    
    new_corpus_paths = [
        "data/sudanese_corpus/sudanese_tweets.json",
        "data/sudanese_corpus/collected_data.json",
        "data/sudanese_corpus/war_period_corpus.json",
        "data/collected/sudanese_data.json",
        "data/new_sudanese_corpus.json",
        "models/sudabert_v2/training_data.json",
        "data/sudabert_v2_corpus.json",
        "data/sudanese_war_corpus.txt",
        "data/raw/sudanese_collected.json",
    ]
    
    found_new = False
    for path in new_corpus_paths:
        if os.path.exists(path):
            found_new = True
            if path.endswith('.json'):
                stats = analyze_json_dataset(path, "New Sudanese Corpus (2023-2025)")
            else:
                stats = analyze_txt_file(path, "New Sudanese Corpus (2023-2025)")
            print_dataset_stats(stats)
    
    if not found_new:
        print("\n  ⚠️  New corpus file not found. Checking SudaBERT-v2 model info...")
        
        # Check for model metadata
        metadata_paths = [
            "models/sudabert_v2/config.json",
            "models/sudabert_v2/training_info.json",
        ]
        for path in metadata_paths:
            if os.path.exists(path):
                data = json.load(open(path))
                print(f"\n  Found metadata: {path}")
                print(f"  {json.dumps(data, indent=2)[:500]}")

    # ============================================
    # 3. BINARY CLASSIFICATION DATASETS
    # ============================================
    print_header("3. BINARY CLASSIFICATION DATASETS (SD vs ARA)")
    
    binary_datasets = [
        ("QADI-Binary Train", "data/splits/Binary-Classification-Balanced/QADI-Binary_train.json"),
        ("QADI-Binary Test", "data/splits/Binary-Classification-Balanced/QADI-Binary_test.json"),
        ("NADI-Binary Train", "data/splits/Binary-Classification-Balanced/NADI-Binary_train.json"),
        ("NADI-Binary Test", "data/splits/Binary-Classification-Balanced/NADI-Binary_test.json"),
    ]
    
    binary_total_tokens = 0
    binary_total_samples = 0
    
    for name, path in binary_datasets:
        stats = analyze_json_dataset(path, name)
        if stats:
            print_dataset_stats(stats)
            binary_total_tokens += stats['total_tokens']
            binary_total_samples += stats['total_samples']
    
    if binary_total_samples > 0:
        print(f"\n  📊 BINARY TOTAL: {binary_total_samples:,} samples, {binary_total_tokens:,} tokens")

    # ============================================
    # 4. MULTI-CLASS DATASETS
    # ============================================
    print_header("4. MULTI-CLASS DATASETS (18 Dialects)")
    
    multiclass_datasets = [
        ("Baseline Train", "data/splits/Multiclass-Baseline/train.json"),
        ("Baseline Val", "data/splits/Multiclass-Baseline/val.json"),
        ("Baseline Test", "data/splits/Multiclass-Baseline/test.json"),
        ("Augmented Train", "data/splits/Multiclass-Augmented/train.json"),
        ("Augmented Val", "data/splits/Multiclass-Augmented/val.json"),
        ("Augmented Test", "data/splits/Multiclass-Augmented/test.json"),
    ]
    
    baseline_tokens = 0
    baseline_samples = 0
    augmented_tokens = 0
    augmented_samples = 0
    
    for name, path in multiclass_datasets:
        stats = analyze_json_dataset(path, name)
        if stats:
            print_dataset_stats(stats)
            if "Baseline" in name:
                baseline_tokens += stats['total_tokens']
                baseline_samples += stats['total_samples']
            else:
                augmented_tokens += stats['total_tokens']
                augmented_samples += stats['total_samples']
    
    print(f"\n  📊 BASELINE TOTAL: {baseline_samples:,} samples, {baseline_tokens:,} tokens")
    print(f"  📊 AUGMENTED TOTAL: {augmented_samples:,} samples, {augmented_tokens:,} tokens")
    print(f"  📊 AUGMENTATION ADDED: {augmented_samples - baseline_samples:,} samples, {augmented_tokens - baseline_tokens:,} tokens")

    # ============================================
    # 5. SENTIMENT DATASET
    # ============================================
    print_header("5. SENTIMENT ANALYSIS DATASET")
    
    sentiment_paths = [
        ("Sentiment Train", "data/sentiment/train.json"),
        ("Sentiment Test", "data/sentiment/test.json"),
        ("Sentiment Data", "data/sentiment_data.json"),
        ("SemEval Train", "data/SemEval/train.json"),
    ]
    
    for name, path in sentiment_paths:
        stats = analyze_json_dataset(path, name)
        if stats:
            print_dataset_stats(stats)

    # ============================================
    # 6. SUMMARY
    # ============================================
    print_header("SUMMARY - ALL DATASETS")
    
    print("""
  📌 FROM HANDOVER DOCUMENTS:
  
  • Original SudaBERT corpus: ~1M tokens (estimated)
  • New collected corpus (2023-2025 war period): 460,000 sentences
  • Vocabulary overlap with sentiment data: 9.72%
  
  • QADI dataset: ~145K samples
  • NADI dataset: ~21K samples
  
  • Multiclass Baseline: 237,823 train + 31,710 val + 3,303 test
  • Multiclass Augmented: 246,659 train + 31,710 val + 3,303 test
  • Augmentation added: 8,836 samples
  
  • SD percentage in Baseline: 1.84%
  • SD percentage in Augmented: 5.36%
""")

    # ============================================
    # 7. FIND ALL DATA FILES
    # ============================================
    print_header("ALL DATA FILES IN PROJECT")
    
    data_dirs = ["data", "data/raw", "data/splits", "data/sentiment", "data/QADI", "data/NADI"]
    
    print("\n  Searching for data files...\n")
    
    for data_dir in data_dirs:
        if os.path.exists(data_dir):
            for root, dirs, files in os.walk(data_dir):
                for f in files:
                    if f.endswith(('.json', '.txt', '.csv', '.tsv')):
                        filepath = os.path.join(root, f)
                        size = os.path.getsize(filepath)
                        size_str = f"{size/1024/1024:.2f} MB" if size > 1024*1024 else f"{size/1024:.1f} KB"
                        print(f"  {filepath}: {size_str}")

    print("\n" + "=" * 70)
    print(" END OF TOKEN ANALYSIS")
    print("=" * 70 + "\n")

if __name__ == "__main__":
    main()
