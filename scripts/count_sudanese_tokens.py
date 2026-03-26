#!/usr/bin/env python3
"""
Count Sudanese Tokens in Raw Collected Corpus
"""

import os

def count_file_stats(filepath):
    """Count lines, tokens, and chars in a text file"""
    if not os.path.exists(filepath):
        return None
    
    total_lines = 0
    total_tokens = 0
    total_chars = 0
    
    with open(filepath, 'r', encoding='utf-8', errors='ignore') as f:
        for line in f:
            line = line.strip()
            if line:
                total_lines += 1
                total_tokens += len(line.split())
                total_chars += len(line)
    
    return {
        'lines': total_lines,
        'tokens': total_tokens,
        'chars': total_chars
    }

def main():
    print("\n" + "=" * 70)
    print(" SUDANESE CORPUS - COMPLETE TOKEN COUNT")
    print("=" * 70)
    
    # Raw collected files
    raw_files = [
        ("Twitter", "data/raw/Sudanese_txt_cleaned_all/Sudanese_txt_cleaned_twitter.txt"),
        ("Telegram Mukh", "data/raw/Sudanese_txt_cleaned_all/Sudanese_txt_cleaned_telegram_mukh.txt"),
        ("Telegram Yah", "data/raw/Sudanese_txt_cleaned_all/Sudanese_txt_cleaned_telegram_yah.txt"),
        ("Telegram Nabigh", "data/raw/Sudanese_txt_cleaned_all/Sudanese_txt_cleaned_telegram_nabigh.txt"),
        ("Telegram ALL", "data/raw/sudanese_telegram_ALL_cleaned.txt"),
    ]
    
    print("\n" + "-" * 70)
    print(" 1. RAW COLLECTED SUDANESE CORPUS")
    print("-" * 70)
    
    total_lines = 0
    total_tokens = 0
    total_chars = 0
    
    print(f"\n  {'Source':<20} {'Lines':>15} {'Tokens':>15} {'Chars':>15}")
    print(f"  {'-'*65}")
    
    for name, path in raw_files:
        stats = count_file_stats(path)
        if stats:
            print(f"  {name:<20} {stats['lines']:>15,} {stats['tokens']:>15,} {stats['chars']:>15,}")
            total_lines += stats['lines']
            total_tokens += stats['tokens']
            total_chars += stats['chars']
        else:
            print(f"  {name:<20} {'NOT FOUND':>15}")
    
    print(f"  {'-'*65}")
    print(f"  {'RAW TOTAL':<20} {total_lines:>15,} {total_tokens:>15,} {total_chars:>15,}")
    
    raw_total_lines = total_lines
    raw_total_tokens = total_tokens
    
    # Check for duplicates (Telegram ALL might be subset of others)
    print("\n  ⚠️  Note: 'Telegram ALL' may overlap with individual Telegram files")
    print("     Calculating unique total (excluding Telegram ALL)...")
    
    unique_total_tokens = 0
    unique_total_lines = 0
    for name, path in raw_files:
        if "Telegram ALL" not in name:
            stats = count_file_stats(path)
            if stats:
                unique_total_tokens += stats['tokens']
                unique_total_lines += stats['lines']
    
    print(f"\n  UNIQUE TOTAL (excl. Telegram ALL): {unique_total_lines:,} lines, {unique_total_tokens:,} tokens")
    
    # SudaBERT-v2 training data
    print("\n" + "-" * 70)
    print(" 2. SUDABERT-V2 TRAINING DATA")
    print("-" * 70)
    
    print("\n  From training_info.json: 452,410 training texts")
    print("  (This is a subset of the raw corpus, cleaned and filtered)")
    
    # Sentiment data (Sudanese)
    print("\n" + "-" * 70)
    print(" 3. SUDANESE SENTIMENT DATA")
    print("-" * 70)
    
    import json
    
    sentiment_files = [
        ("Sentiment Train", "data/splits/Sudanese-Sentiment/train.json"),
        ("Sentiment Test", "data/splits/Sudanese-Sentiment/test.json"),
        ("Raw Sentiment Train", "data/raw/sudanese_sentiment_train.json"),
        ("Raw Sentiment Test", "data/raw/sudanese_sentiment_test.json"),
    ]
    
    sentiment_total_samples = 0
    sentiment_total_tokens = 0
    
    for name, path in sentiment_files:
        if os.path.exists(path):
            with open(path, 'r') as f:
                data = json.load(f)
            
            samples = len(data)
            tokens = sum(len(item.get('text', item.get('sentence', '')).split()) for item in data)
            
            print(f"  {name:<20} {samples:>10,} samples, {tokens:>12,} tokens")
            
            if "Raw" not in name:  # Avoid double counting
                sentiment_total_samples += samples
                sentiment_total_tokens += tokens
    
    print(f"\n  SENTIMENT TOTAL: {sentiment_total_samples:,} samples, {sentiment_total_tokens:,} tokens")
    
    # Binary SD data
    print("\n" + "-" * 70)
    print(" 4. BINARY CLASSIFICATION - SD SAMPLES ONLY")
    print("-" * 70)
    
    binary_files = [
        ("QADI-Binary Train", "data/splits/Binary-Classification-Balanced/QADI-Binary_train.json"),
        ("QADI-Binary Test", "data/splits/Binary-Classification-Balanced/QADI-Binary_test.json"),
        ("NADI-Binary Train", "data/splits/Binary-Classification-Balanced/NADI-Binary_train.json"),
        ("NADI-Binary Test", "data/splits/Binary-Classification-Balanced/NADI-Binary_test.json"),
    ]
    
    binary_sd_samples = 0
    binary_sd_tokens = 0
    
    for name, path in binary_files:
        if os.path.exists(path):
            with open(path, 'r') as f:
                data = json.load(f)
            
            sd_data = [item for item in data if item.get('label') == 'SD']
            samples = len(sd_data)
            tokens = sum(len(item.get('text', '').split()) for item in sd_data)
            
            print(f"  {name:<20} {samples:>10,} SD samples, {tokens:>12,} tokens")
            binary_sd_samples += samples
            binary_sd_tokens += tokens
    
    print(f"\n  BINARY SD TOTAL: {binary_sd_samples:,} samples, {binary_sd_tokens:,} tokens")
    
    # Multiclass SD data
    print("\n" + "-" * 70)
    print(" 5. MULTICLASS - SD SAMPLES ONLY")
    print("-" * 70)
    
    multiclass_files = [
        ("Baseline Train", "data/splits/Multiclass-Baseline/train.json"),
        ("Baseline Val", "data/splits/Multiclass-Baseline/val.json"),
        ("Baseline Test", "data/splits/Multiclass-Baseline/test.json"),
        ("Augmented Train", "data/splits/Multiclass-Augmented/train.json"),
    ]
    
    baseline_sd_samples = 0
    baseline_sd_tokens = 0
    augmented_sd_samples = 0
    augmented_sd_tokens = 0
    
    for name, path in multiclass_files:
        if os.path.exists(path):
            with open(path, 'r') as f:
                data = json.load(f)
            
            sd_data = [item for item in data if item.get('label') == 'SD']
            samples = len(sd_data)
            tokens = sum(len(item.get('text', '').split()) for item in sd_data)
            
            print(f"  {name:<20} {samples:>10,} SD samples, {tokens:>12,} tokens")
            
            if "Augmented" in name:
                augmented_sd_samples += samples
                augmented_sd_tokens += tokens
            else:
                baseline_sd_samples += samples
                baseline_sd_tokens += tokens
    
    print(f"\n  BASELINE SD TOTAL: {baseline_sd_samples:,} samples, {baseline_sd_tokens:,} tokens")
    print(f"  AUGMENTED SD TOTAL: {augmented_sd_samples:,} samples, {augmented_sd_tokens:,} tokens")
    
    # Grand Summary
    print("\n" + "=" * 70)
    print(" GRAND SUMMARY - ALL SUDANESE DATA")
    print("=" * 70)
    
    print(f"""
  ┌─────────────────────────────────────────────────────────────────┐
  │ CORPUS                          │   SAMPLES/LINES │     TOKENS │
  ├─────────────────────────────────────────────────────────────────┤
  │ Raw Collected (unique)          │  {unique_total_lines:>14,} │ {unique_total_tokens:>10,} │
  │ SudaBERT-v2 Training            │         452,410 │        N/A │
  │ Sentiment (SD)                  │  {sentiment_total_samples:>14,} │ {sentiment_total_tokens:>10,} │
  │ Binary Classification (SD)      │  {binary_sd_samples:>14,} │ {binary_sd_tokens:>10,} │
  │ Multiclass Baseline (SD)        │  {baseline_sd_samples:>14,} │ {baseline_sd_tokens:>10,} │
  │ Multiclass Augmented (SD)       │  {augmented_sd_samples:>14,} │ {augmented_sd_tokens:>10,} │
  └─────────────────────────────────────────────────────────────────┘
  
  📌 KEY NUMBERS:
  
  • Raw Collected Sudanese Corpus:  {unique_total_lines:,} lines, {unique_total_tokens:,} tokens
  • SudaBERT-v2 was trained on:     452,410 texts (subset of raw)
  • Total SD in classification:     {binary_sd_samples + augmented_sd_samples:,} samples
  
  • Estimated TOTAL SUDANESE TOKENS: ~{unique_total_tokens:,} (from raw corpus)
""")

if __name__ == "__main__":
    main()
