#!/usr/bin/env python3
"""
Analyze QADI dataset distribution for multi-class classification.
"""

import json
from collections import Counter

print("=" * 70)
print("QADI MULTI-CLASS DATASET ANALYSIS")
print("=" * 70)

# Load data
with open("data/splits/QADI-Original/train.json") as f:
    train = json.load(f)
with open("data/splits/QADI-Original/test.json") as f:
    test = json.load(f)
with open("data/splits/QADI-Original/val.json") as f:
    val = json.load(f)

print(f"\nDataset sizes:")
print(f"  Train: {len(train):,}")
print(f"  Val:   {len(val):,}")
print(f"  Test:  {len(test):,}")
print(f"  Total: {len(train) + len(val) + len(test):,}")

# Distribution
train_dist = Counter([x['label'] for x in train])
test_dist = Counter([x['label'] for x in test])

print(f"\n{'='*70}")
print("TRAIN DISTRIBUTION (18 dialects)")
print("=" * 70)
print(f"{'Dialect':<8} {'Count':>10} {'Percentage':>12}")
print("-" * 32)

total = sum(train_dist.values())
for dialect, count in train_dist.most_common():
    pct = count / total * 100
    marker = " ← SD (target)" if dialect == "SD" else ""
    print(f"{dialect:<8} {count:>10,} {pct:>11.2f}%{marker}")

print("-" * 32)
print(f"{'TOTAL':<8} {total:>10,} {100:>11.2f}%")

# SD statistics
sd_count = train_dist.get('SD', 0)
avg_count = total / len(train_dist)

print(f"\n{'='*70}")
print("SUDANESE (SD) ANALYSIS")
print("=" * 70)
print(f"  Current SD samples:    {sd_count:,}")
print(f"  Current SD percentage: {sd_count/total*100:.2f}%")
print(f"  Average per dialect:   {avg_count:,.0f}")
print(f"  Gap to average:        {avg_count - sd_count:,.0f} samples needed")

# Augmentation plan
target_pct = 7.5
new_total_needed = sd_count / (target_pct / 100)  # if SD should be 7.5%
aug_needed = int(avg_count - sd_count)

print(f"\n{'='*70}")
print("AUGMENTATION PLAN")
print("=" * 70)
print(f"  Target SD percentage:  ~7.5% (close to average)")
print(f"  Augmentation needed:   ~{aug_needed:,} samples")
print(f"  After augmentation:")
print(f"    SD samples:          {sd_count + aug_needed:,}")
print(f"    SD percentage:       ~{(sd_count + aug_needed)/(total + aug_needed)*100:.2f}%")

print(f"\n{'='*70}")
print("TEST DISTRIBUTION")
print("=" * 70)
for dialect, count in test_dist.most_common():
    print(f"  {dialect}: {count}")
print(f"  SD in test: {test_dist.get('SD', 0)}")

