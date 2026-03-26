#!/usr/bin/env python3
"""Visualize common errors across all models"""

import json
import matplotlib.pyplot as plt
import numpy as np
from collections import Counter
from pathlib import Path

# Load data
with open('results/error_analysis/common_errors.json', 'r', encoding='utf-8') as f:
    common_errors = json.load(f)

with open('results/error_analysis/error_analysis.json', 'r', encoding='utf-8') as f:
    error_analysis = json.load(f)

output_dir = Path('results/error_analysis')

# 1. Common Errors by True Label
true_labels = [e['true_label'] for e in common_errors]
label_counts = Counter(true_labels)

fig, ax = plt.subplots(figsize=(8, 5))
labels = list(label_counts.keys())
counts = list(label_counts.values())
colors = ['#e74c3c', '#2ecc71', '#3498db']

bars = ax.bar(labels, counts, color=colors[:len(labels)])
ax.set_xlabel('True Label', fontsize=12)
ax.set_ylabel('Number of Common Errors', fontsize=12)
ax.set_title(f'Common Errors by True Label\n(Samples ALL 3 models got wrong: {len(common_errors)})', fontsize=14)

for bar, count in zip(bars, counts):
    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 1, 
            str(count), ha='center', va='bottom', fontsize=12)

plt.tight_layout()
plt.savefig(output_dir / 'common_errors_by_label.png', dpi=150)
plt.close()
print(f"Saved: common_errors_by_label.png")

# 2. Print Summary
print("\n" + "="*70)
print("COMMON ERRORS SUMMARY")
print("="*70)
print(f"\nTotal common errors (all models wrong): {len(common_errors)}")
print(f"\nBy true label:")
for label, count in label_counts.most_common():
    print(f"  {label}: {count}")

print("\n" + "="*70)
print("SAMPLE COMMON ERRORS (first 10)")
print("="*70)
for i, e in enumerate(common_errors[:10]):
    print(f"\n{i+1}. TRUE: {e['true_label']}")
    print(f"   TEXT: {e['text'][:80]}...")
    print(f"   PREDS: {e['predictions']}")

print("\nDone!")
