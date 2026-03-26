#!/usr/bin/env python3
"""
Fix Arabic Text Rendering in Similarity Analysis Figures
=========================================================
Uses arabic_reshaper + bidi for correct Arabic display in matplotlib
"""

import json
import random
import re
import os
import numpy as np
from collections import Counter
from pathlib import Path
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use('Agg')
import seaborn as sns
from tqdm import tqdm
import warnings
warnings.filterwarnings('ignore')

# For Arabic text rendering
import arabic_reshaper
from bidi.algorithm import get_display

print("="*70)
print("FIXING ARABIC TEXT IN SIMILARITY FIGURES")
print("="*70)

# =============================================================================
# CONFIGURATION
# =============================================================================
OLD_CORPUS_DIR = "data/raw/Sudanese_txt_cleaned_all/"
NEW_CORPUS_PATH = "data/raw/Sudanese_new_only/sudanese_telegram_ALL_cleaned.txt"

OUTPUT_DIR = Path("results/similarity_analysis/temporal_shift_fixed")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

SAMPLE_SIZE = 10000
RANDOM_SEED = 42
random.seed(RANDOM_SEED)
np.random.seed(RANDOM_SEED)

def fix_arabic(text):
    """Fix Arabic text for matplotlib display"""
    reshaped = arabic_reshaper.reshape(text)
    return get_display(reshaped)

# =============================================================================
# 1. LOAD DATA
# =============================================================================
print("\n" + "="*70)
print("STEP 1: LOADING DATA")
print("="*70)

# Load New Corpus (2023-2025)
new_corpus_texts = []
if os.path.exists(NEW_CORPUS_PATH):
    with open(NEW_CORPUS_PATH, 'r', encoding='utf-8') as f:
        new_corpus_texts = [line.strip() for line in f if line.strip()]
print(f"New Corpus (2023-2025): {len(new_corpus_texts)} samples")

# Load Old Corpus (2015-2020)
old_corpus_texts = []
print("Loading Old Corpus...")
for filename in os.listdir(OLD_CORPUS_DIR):
    if filename.endswith('.txt'):
        filepath = os.path.join(OLD_CORPUS_DIR, filename)
        with open(filepath, 'r', encoding='utf-8') as f:
            count = 0
            for line in f:
                line = line.strip()
                if line and len(line) > 10:
                    old_corpus_texts.append(line)
                    count += 1
                    if len(old_corpus_texts) >= 500000:
                        break
        if len(old_corpus_texts) >= 500000:
            break

print(f"Old Corpus (2015-2020): {len(old_corpus_texts)} samples loaded")

# Sample
new_corpus_sample = random.sample(new_corpus_texts, min(SAMPLE_SIZE, len(new_corpus_texts)))
old_corpus_sample = random.sample(old_corpus_texts, min(SAMPLE_SIZE, len(old_corpus_texts)))

# =============================================================================
# 2. TOKENIZE AND ANALYZE
# =============================================================================
print("\n" + "="*70)
print("STEP 2: VOCABULARY ANALYSIS")
print("="*70)

def simple_tokenize(text):
    text = re.sub(r'[^\u0600-\u06FF\s]', ' ', text)
    tokens = text.split()
    tokens = [t for t in tokens if len(t) > 1]
    return tokens

# Tokenize
print("Tokenizing...")
old_tokens = []
for text in tqdm(old_corpus_sample, desc="Old Corpus"):
    old_tokens.extend(simple_tokenize(text))

new_tokens = []
for text in tqdm(new_corpus_sample, desc="New Corpus"):
    new_tokens.extend(simple_tokenize(text))

# Get vocabularies and frequencies
old_vocab = set(old_tokens)
new_vocab = set(new_tokens)
old_freq = Counter(old_tokens)
new_freq = Counter(new_tokens)

# Unique words
only_in_old = old_vocab - new_vocab
only_in_new = new_vocab - old_vocab

# Get top unique words
old_unique_freq = {w: old_freq[w] for w in only_in_old}
new_unique_freq = {w: new_freq[w] for w in only_in_new}

top_old_unique = sorted(old_unique_freq.items(), key=lambda x: -x[1])[:20]
top_new_unique = sorted(new_unique_freq.items(), key=lambda x: -x[1])[:20]

print(f"\nTop words only in OLD corpus:")
for word, freq in top_old_unique[:5]:
    print(f"  {word}: {freq}")

print(f"\nTop words only in NEW corpus:")
for word, freq in top_new_unique[:5]:
    print(f"  {word}: {freq}")

# =============================================================================
# 3. VISUALIZATION 1: UNIQUE WORDS COMPARISON (FIXED)
# =============================================================================
print("\n" + "="*70)
print("STEP 3: CREATING FIXED VISUALIZATIONS")
print("="*70)

# Set font that supports Arabic
plt.rcParams['font.family'] = 'DejaVu Sans'

fig, axes = plt.subplots(1, 2, figsize=(16, 10))

# Old corpus unique words
ax1 = axes[0]
words_old = [fix_arabic(w) for w, f in top_old_unique[:20]]
freqs_old = [f for w, f in top_old_unique[:20]]
y_pos = np.arange(len(words_old))
ax1.barh(y_pos, freqs_old, color='#2ecc71', edgecolor='black')
ax1.set_yticks(y_pos)
ax1.set_yticklabels(words_old, fontsize=12)
ax1.invert_yaxis()
ax1.set_xlabel('Frequency', fontsize=12)
ax1.set_title('Top 20 Words ONLY in Old Corpus\n(2015-2020, Pre-War)', fontsize=13, fontweight='bold')

# New corpus unique words
ax2 = axes[1]
words_new = [fix_arabic(w) for w, f in top_new_unique[:20]]
freqs_new = [f for w, f in top_new_unique[:20]]
y_pos = np.arange(len(words_new))
ax2.barh(y_pos, freqs_new, color='#e74c3c', edgecolor='black')
ax2.set_yticks(y_pos)
ax2.set_yticklabels(words_new, fontsize=12)
ax2.invert_yaxis()
ax2.set_xlabel('Frequency', fontsize=12)
ax2.set_title('Top 20 Words ONLY in New Corpus\n(2023-2025, War Period)', fontsize=13, fontweight='bold')

plt.tight_layout()
plt.savefig(OUTPUT_DIR / "unique_words_comparison_fixed.png", dpi=150, bbox_inches='tight')
plt.close()
print(f"Saved: unique_words_comparison_fixed.png")

# =============================================================================
# 4. VISUALIZATION 2: FREQUENCY SHIFT (FIXED)
# =============================================================================

# Normalize frequencies
total_old = sum(old_freq.values())
total_new = sum(new_freq.values())

old_freq_norm = {w: f/total_old for w, f in old_freq.items()}
new_freq_norm = {w: f/total_new for w, f in new_freq.items()}

# Find words with biggest frequency changes
shared_vocab = old_vocab & new_vocab
freq_changes = []
for word in shared_vocab:
    old_f = old_freq_norm.get(word, 0)
    new_f = new_freq_norm.get(word, 0)
    if old_f > 0.0001 or new_f > 0.0001:
        freq_changes.append({
            'word': word,
            'old_freq': old_f,
            'new_freq': new_f,
            'abs_change': new_f - old_f
        })

increased = sorted(freq_changes, key=lambda x: -x['abs_change'])[:15]
decreased = sorted(freq_changes, key=lambda x: x['abs_change'])[:15]

fig, axes = plt.subplots(1, 2, figsize=(16, 10))

# Increased words
ax1 = axes[0]
words_inc = [fix_arabic(item['word']) for item in increased]
old_freqs = [item['old_freq']*10000 for item in increased]
new_freqs = [item['new_freq']*10000 for item in increased]

x = np.arange(len(words_inc))
width = 0.35

bars1 = ax1.barh(x - width/2, old_freqs, width, label='Old (2015-2020)', color='#2ecc71', edgecolor='black')
bars2 = ax1.barh(x + width/2, new_freqs, width, label='New (2023-2025)', color='#e74c3c', edgecolor='black')

ax1.set_yticks(x)
ax1.set_yticklabels(words_inc, fontsize=11)
ax1.invert_yaxis()
ax1.set_xlabel('Frequency (per 10,000 words)', fontsize=12)
ax1.set_title('Words that INCREASED in War Period', fontsize=13, fontweight='bold')
ax1.legend(loc='lower right')

# Decreased words
ax2 = axes[1]
words_dec = [fix_arabic(item['word']) for item in decreased]
old_freqs_d = [item['old_freq']*10000 for item in decreased]
new_freqs_d = [item['new_freq']*10000 for item in decreased]

x = np.arange(len(words_dec))

bars1 = ax2.barh(x - width/2, old_freqs_d, width, label='Old (2015-2020)', color='#2ecc71', edgecolor='black')
bars2 = ax2.barh(x + width/2, new_freqs_d, width, label='New (2023-2025)', color='#e74c3c', edgecolor='black')

ax2.set_yticks(x)
ax2.set_yticklabels(words_dec, fontsize=11)
ax2.invert_yaxis()
ax2.set_xlabel('Frequency (per 10,000 words)', fontsize=12)
ax2.set_title('Words that DECREASED in War Period', fontsize=13, fontweight='bold')
ax2.legend(loc='lower right')

plt.tight_layout()
plt.savefig(OUTPUT_DIR / "frequency_shift_comparison_fixed.png", dpi=150, bbox_inches='tight')
plt.close()
print(f"Saved: frequency_shift_comparison_fixed.png")

# =============================================================================
# 5. VISUALIZATION 3: TOPIC DISTRIBUTION (FIXED)
# =============================================================================
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.decomposition import LatentDirichletAllocation

print("Running topic modeling...")

vectorizer = CountVectorizer(
    max_features=5000,
    min_df=5,
    max_df=0.95,
    token_pattern=r'[\u0600-\u06FF]+'
)

all_texts = old_corpus_sample + new_corpus_sample
doc_term_matrix = vectorizer.fit_transform(all_texts)
feature_names = vectorizer.get_feature_names_out()

n_topics = 10
lda = LatentDirichletAllocation(
    n_components=n_topics,
    random_state=RANDOM_SEED,
    max_iter=20,
    learning_method='online'
)
doc_topics = lda.fit_transform(doc_term_matrix)

old_topics = doc_topics[:len(old_corpus_sample)].mean(axis=0)
new_topics = doc_topics[len(old_corpus_sample):].mean(axis=0)

# Get top words for each topic
def get_top_words(model, feature_names, n_top_words=5):
    topics = {}
    for topic_idx, topic in enumerate(model.components_):
        top_indices = topic.argsort()[:-n_top_words-1:-1]
        top_words = [feature_names[i] for i in top_indices]
        topics[topic_idx] = top_words
    return topics

topic_words = get_top_words(lda, feature_names)

# Jensen-Shannon divergence
from scipy.spatial.distance import jensenshannon
js_div = jensenshannon(old_topics, new_topics)

# Plot topic distribution
fig, ax = plt.subplots(figsize=(14, 6))

x = np.arange(n_topics)
width = 0.35

bars1 = ax.bar(x - width/2, old_topics, width, label='Old Corpus (2015-2020)', color='#2ecc71', edgecolor='black')
bars2 = ax.bar(x + width/2, new_topics, width, label='New Corpus (2023-2025)', color='#e74c3c', edgecolor='black')

ax.set_xlabel('Topic', fontsize=12)
ax.set_ylabel('Average Topic Proportion', fontsize=12)
ax.set_title(f'Topic Distribution: Old vs New Corpus\n(Jensen-Shannon Divergence: {js_div:.4f})', fontsize=14, fontweight='bold')
ax.set_xticks(x)
ax.set_xticklabels([f'Topic {i}' for i in range(n_topics)], rotation=45, ha='right')
ax.legend()
ax.grid(axis='y', alpha=0.3)

plt.tight_layout()
plt.savefig(OUTPUT_DIR / "topic_distribution_old_vs_new_fixed.png", dpi=150, bbox_inches='tight')
plt.close()
print(f"Saved: topic_distribution_old_vs_new_fixed.png")

# Topic heatmap with Arabic labels
fig, ax = plt.subplots(figsize=(16, 5))

topic_matrix = np.vstack([old_topics, new_topics])

# Create labels with top words (fixed Arabic)
topic_labels = []
for i in range(n_topics):
    words = topic_words[i][:3]
    fixed_words = [fix_arabic(w) for w in words]
    topic_labels.append(f"T{i}: " + ", ".join(fixed_words))

sns.heatmap(
    topic_matrix,
    annot=True,
    fmt='.3f',
    cmap='YlOrRd',
    xticklabels=topic_labels,
    yticklabels=['Old Corpus\n(2015-2020)', 'New Corpus\n(2023-2025)'],
    ax=ax
)
ax.set_title('Topic Distribution Heatmap: Temporal Comparison', fontsize=14, fontweight='bold')
plt.xticks(rotation=45, ha='right', fontsize=10)
plt.tight_layout()
plt.savefig(OUTPUT_DIR / "topic_heatmap_old_vs_new_fixed.png", dpi=150, bbox_inches='tight')
plt.close()
print(f"Saved: topic_heatmap_old_vs_new_fixed.png")

# =============================================================================
# 6. SUMMARY
# =============================================================================
print("\n" + "="*70)
print("FIXED FIGURES GENERATED")
print("="*70)
print(f"\nAll fixed figures saved to: {OUTPUT_DIR}")
print("\nFiles generated:")
for f in sorted(OUTPUT_DIR.glob("*.png")):
    print(f"  - {f.name}")

print("\n" + "="*70)
print("COMPLETE - Arabic text should now display correctly!")
print("="*70)
