#!/usr/bin/env python3
"""
Temporal Language Shift Analysis: Old vs New Sudanese Corpus
=============================================================
Compares:
- Old Corpus (2015-2020): Pre-war Sudanese Arabic
- New Corpus (2023-2025): War-period Sudanese Arabic

This analysis shows how Sudanese Arabic changed due to the conflict.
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

# For embeddings
import torch
from transformers import AutoTokenizer, AutoModel

# For dimensionality reduction
from sklearn.manifold import TSNE
from sklearn.decomposition import PCA

# For topic modeling
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.decomposition import LatentDirichletAllocation

print("="*70)
print("TEMPORAL LANGUAGE SHIFT ANALYSIS")
print("Old Corpus (2015-2020) vs New Corpus (2023-2025)")
print("="*70)

# =============================================================================
# CONFIGURATION
# =============================================================================
OLD_CORPUS_DIR = "data/raw/Sudanese_txt_cleaned_all/"
NEW_CORPUS_PATH = "data/raw/Sudanese_new_only/sudanese_telegram_ALL_cleaned.txt"

OUTPUT_DIR = Path("results/similarity_analysis/temporal_shift")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

SAMPLE_SIZE = 10000  # Larger sample for better topic modeling
EMBED_SAMPLE_SIZE = 2000
RANDOM_SEED = 42
random.seed(RANDOM_SEED)
np.random.seed(RANDOM_SEED)
torch.manual_seed(RANDOM_SEED)

DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Using device: {DEVICE}")

# =============================================================================
# 1. LOAD DATA
# =============================================================================
print("\n" + "="*70)
print("STEP 1: LOADING DATA")
print("="*70)

# --- Load New Corpus (2023-2025) ---
new_corpus_texts = []
if os.path.exists(NEW_CORPUS_PATH):
    with open(NEW_CORPUS_PATH, 'r', encoding='utf-8') as f:
        new_corpus_texts = [line.strip() for line in f if line.strip()]
print(f"New Corpus (2023-2025): {len(new_corpus_texts)} samples")

# --- Load Old Corpus (2015-2020) ---
old_corpus_texts = []
print("Loading Old Corpus...")
for filename in os.listdir(OLD_CORPUS_DIR):
    if filename.endswith('.txt'):
        filepath = os.path.join(OLD_CORPUS_DIR, filename)
        print(f"  Loading {filename}...")
        with open(filepath, 'r', encoding='utf-8') as f:
            count = 0
            for line in f:
                line = line.strip()
                if line and len(line) > 10:
                    old_corpus_texts.append(line)
                    count += 1
                    if len(old_corpus_texts) >= 500000:
                        break
            print(f"    Loaded {count} lines")
        if len(old_corpus_texts) >= 500000:
            break

print(f"Old Corpus (2015-2020): {len(old_corpus_texts)} samples loaded")

# --- Sample from each corpus ---
new_corpus_sample = random.sample(new_corpus_texts, min(SAMPLE_SIZE, len(new_corpus_texts)))
old_corpus_sample = random.sample(old_corpus_texts, min(SAMPLE_SIZE, len(old_corpus_texts)))

print(f"\nSampled: {len(old_corpus_sample)} old, {len(new_corpus_sample)} new")

# =============================================================================
# 2. VOCABULARY ANALYSIS - UNIQUE WORDS
# =============================================================================
print("\n" + "="*70)
print("STEP 2: UNIQUE VOCABULARY ANALYSIS")
print("="*70)

def simple_tokenize(text):
    """Simple Arabic-aware tokenization"""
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
shared_vocab = old_vocab & new_vocab

print(f"\nVocabulary Analysis:")
print(f"  Old corpus vocabulary: {len(old_vocab):,}")
print(f"  New corpus vocabulary: {len(new_vocab):,}")
print(f"  Shared vocabulary: {len(shared_vocab):,}")
print(f"  Only in OLD (pre-war): {len(only_in_old):,}")
print(f"  Only in NEW (war-period): {len(only_in_new):,}")

# Get top unique words by frequency
old_unique_freq = {w: old_freq[w] for w in only_in_old}
new_unique_freq = {w: new_freq[w] for w in only_in_new}

top_old_unique = sorted(old_unique_freq.items(), key=lambda x: -x[1])[:50]
top_new_unique = sorted(new_unique_freq.items(), key=lambda x: -x[1])[:50]

print(f"\n📜 TOP 20 WORDS ONLY IN OLD CORPUS (2015-2020):")
print("-"*50)
for i, (word, freq) in enumerate(top_old_unique[:20], 1):
    print(f"  {i:2}. {word}: {freq}")

print(f"\n🆕 TOP 20 WORDS ONLY IN NEW CORPUS (2023-2025):")
print("-"*50)
for i, (word, freq) in enumerate(top_new_unique[:20], 1):
    print(f"  {i:2}. {word}: {freq}")

# Save unique words
unique_words_analysis = {
    "old_corpus_vocab_size": len(old_vocab),
    "new_corpus_vocab_size": len(new_vocab),
    "shared_vocab_size": len(shared_vocab),
    "only_in_old_count": len(only_in_old),
    "only_in_new_count": len(only_in_new),
    "top_50_only_in_old": top_old_unique,
    "top_50_only_in_new": top_new_unique
}

with open(OUTPUT_DIR / "unique_words_old_vs_new.json", 'w', encoding='utf-8') as f:
    json.dump(unique_words_analysis, f, indent=2, ensure_ascii=False)
print(f"\nSaved: unique_words_old_vs_new.json")

# --- Visualization: Top Unique Words Bar Chart ---
fig, axes = plt.subplots(1, 2, figsize=(16, 10))

# Old corpus unique words
ax1 = axes[0]
words_old = [w for w, f in top_old_unique[:20]]
freqs_old = [f for w, f in top_old_unique[:20]]
y_pos = np.arange(len(words_old))
ax1.barh(y_pos, freqs_old, color='#2ecc71', edgecolor='black')
ax1.set_yticks(y_pos)
ax1.set_yticklabels(words_old, fontsize=11)
ax1.invert_yaxis()
ax1.set_xlabel('Frequency', fontsize=12)
ax1.set_title('Top 20 Words ONLY in Old Corpus\n(2015-2020, Pre-War)', fontsize=13, fontweight='bold')

# New corpus unique words
ax2 = axes[1]
words_new = [w for w, f in top_new_unique[:20]]
freqs_new = [f for w, f in top_new_unique[:20]]
y_pos = np.arange(len(words_new))
ax2.barh(y_pos, freqs_new, color='#e74c3c', edgecolor='black')
ax2.set_yticks(y_pos)
ax2.set_yticklabels(words_new, fontsize=11)
ax2.invert_yaxis()
ax2.set_xlabel('Frequency', fontsize=12)
ax2.set_title('Top 20 Words ONLY in New Corpus\n(2023-2025, War Period)', fontsize=13, fontweight='bold')

plt.tight_layout()
plt.savefig(OUTPUT_DIR / "unique_words_comparison.png", dpi=150, bbox_inches='tight')
plt.close()
print(f"Saved: unique_words_comparison.png")

# =============================================================================
# 3. FREQUENCY SHIFT ANALYSIS
# =============================================================================
print("\n" + "="*70)
print("STEP 3: WORD FREQUENCY SHIFT ANALYSIS")
print("="*70)

# Normalize frequencies
total_old = sum(old_freq.values())
total_new = sum(new_freq.values())

old_freq_norm = {w: f/total_old for w, f in old_freq.items()}
new_freq_norm = {w: f/total_new for w, f in new_freq.items()}

# Find words with biggest frequency changes (in shared vocabulary)
freq_changes = []
for word in shared_vocab:
    old_f = old_freq_norm.get(word, 0)
    new_f = new_freq_norm.get(word, 0)
    if old_f > 0.0001 or new_f > 0.0001:  # Filter very rare words
        change = (new_f - old_f) / max(old_f, 0.0001)
        freq_changes.append({
            'word': word,
            'old_freq': old_f,
            'new_freq': new_f,
            'change_ratio': change,
            'abs_change': new_f - old_f
        })

# Sort by absolute change
freq_changes_sorted = sorted(freq_changes, key=lambda x: -abs(x['abs_change']))

# Words that increased most in new corpus
increased = sorted(freq_changes, key=lambda x: -x['abs_change'])[:20]
# Words that decreased most in new corpus
decreased = sorted(freq_changes, key=lambda x: x['abs_change'])[:20]

print(f"\n📈 TOP 15 WORDS THAT INCREASED IN WAR PERIOD:")
print("-"*60)
print(f"{'Word':<20} {'Old Freq':<12} {'New Freq':<12} {'Change':<10}")
print("-"*60)
for item in increased[:15]:
    change_pct = item['abs_change'] * 10000  # Scale for readability
    print(f"{item['word']:<20} {item['old_freq']*10000:.2f}‱      {item['new_freq']*10000:.2f}‱      +{change_pct:.2f}‱")

print(f"\n📉 TOP 15 WORDS THAT DECREASED IN WAR PERIOD:")
print("-"*60)
print(f"{'Word':<20} {'Old Freq':<12} {'New Freq':<12} {'Change':<10}")
print("-"*60)
for item in decreased[:15]:
    change_pct = item['abs_change'] * 10000
    print(f"{item['word']:<20} {item['old_freq']*10000:.2f}‱      {item['new_freq']*10000:.2f}‱      {change_pct:.2f}‱")

# Save frequency changes
freq_shift_data = {
    "most_increased": increased[:30],
    "most_decreased": decreased[:30]
}
with open(OUTPUT_DIR / "frequency_shift.json", 'w', encoding='utf-8') as f:
    json.dump(freq_shift_data, f, indent=2, ensure_ascii=False)

# --- Visualization: Frequency Shift ---
fig, axes = plt.subplots(1, 2, figsize=(16, 10))

# Increased words
ax1 = axes[0]
words_inc = [item['word'] for item in increased[:15]]
old_freqs = [item['old_freq']*10000 for item in increased[:15]]
new_freqs = [item['new_freq']*10000 for item in increased[:15]]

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
words_dec = [item['word'] for item in decreased[:15]]
old_freqs_d = [item['old_freq']*10000 for item in decreased[:15]]
new_freqs_d = [item['new_freq']*10000 for item in decreased[:15]]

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
plt.savefig(OUTPUT_DIR / "frequency_shift_comparison.png", dpi=150, bbox_inches='tight')
plt.close()
print(f"\nSaved: frequency_shift_comparison.png")

# =============================================================================
# 4. TOPIC MODELING COMPARISON
# =============================================================================
print("\n" + "="*70)
print("STEP 4: TOPIC MODELING COMPARISON")
print("="*70)

# Vectorize
print("Vectorizing for topic modeling...")
vectorizer = CountVectorizer(
    max_features=5000,
    min_df=5,
    max_df=0.95,
    token_pattern=r'[\u0600-\u06FF]+'
)

try:
    # Combine texts with labels
    all_texts = old_corpus_sample + new_corpus_sample
    doc_term_matrix = vectorizer.fit_transform(all_texts)
    feature_names = vectorizer.get_feature_names_out()
    
    # Fit LDA
    n_topics = 10
    print(f"Fitting LDA with {n_topics} topics...")
    lda = LatentDirichletAllocation(
        n_components=n_topics,
        random_state=RANDOM_SEED,
        max_iter=20,
        learning_method='online'
    )
    doc_topics = lda.fit_transform(doc_term_matrix)
    
    # Split back
    old_topics = doc_topics[:len(old_corpus_sample)].mean(axis=0)
    new_topics = doc_topics[len(old_corpus_sample):].mean(axis=0)
    
    # Get top words for each topic
    def get_top_words(model, feature_names, n_top_words=10):
        topics = {}
        for topic_idx, topic in enumerate(model.components_):
            top_indices = topic.argsort()[:-n_top_words-1:-1]
            top_words = [feature_names[i] for i in top_indices]
            topics[f"Topic {topic_idx}"] = top_words
        return topics
    
    topic_words = get_top_words(lda, feature_names)
    
    # Identify dominant topics for each corpus
    old_dominant = np.argsort(old_topics)[::-1][:3]
    new_dominant = np.argsort(new_topics)[::-1][:3]
    
    print(f"\n📜 OLD CORPUS (2015-2020) - Top 3 Topics:")
    for i, topic_idx in enumerate(old_dominant):
        words = ', '.join(topic_words[f'Topic {topic_idx}'][:7])
        print(f"  {i+1}. Topic {topic_idx} ({old_topics[topic_idx]:.3f}): {words}")
    
    print(f"\n🆕 NEW CORPUS (2023-2025) - Top 3 Topics:")
    for i, topic_idx in enumerate(new_dominant):
        words = ', '.join(topic_words[f'Topic {topic_idx}'][:7])
        print(f"  {i+1}. Topic {topic_idx} ({new_topics[topic_idx]:.3f}): {words}")
    
    # Calculate Jensen-Shannon divergence
    from scipy.spatial.distance import jensenshannon
    js_div = jensenshannon(old_topics, new_topics)
    print(f"\n📊 Topic Distribution Divergence (JS): {js_div:.4f}")
    
    # Save topic analysis
    topic_analysis = {
        "n_topics": n_topics,
        "topic_words": topic_words,
        "old_corpus_distribution": old_topics.tolist(),
        "new_corpus_distribution": new_topics.tolist(),
        "old_dominant_topics": old_dominant.tolist(),
        "new_dominant_topics": new_dominant.tolist(),
        "jensen_shannon_divergence": float(js_div)
    }
    with open(OUTPUT_DIR / "topic_analysis_old_vs_new.json", 'w', encoding='utf-8') as f:
        json.dump(topic_analysis, f, indent=2, ensure_ascii=False)
    
    # --- Visualization: Topic Distribution ---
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
    plt.savefig(OUTPUT_DIR / "topic_distribution_old_vs_new.png", dpi=150, bbox_inches='tight')
    plt.close()
    print(f"\nSaved: topic_distribution_old_vs_new.png")
    
    # --- Heatmap ---
    fig, ax = plt.subplots(figsize=(14, 5))
    
    topic_matrix = np.vstack([old_topics, new_topics])
    
    # Create labels with top words
    topic_labels = [f"T{i}: {', '.join(topic_words[f'Topic {i}'][:3])}" for i in range(n_topics)]
    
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
    plt.xticks(rotation=45, ha='right')
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "topic_heatmap_old_vs_new.png", dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Saved: topic_heatmap_old_vs_new.png")
    
    LDA_SUCCESS = True
except Exception as e:
    print(f"Error in topic modeling: {e}")
    LDA_SUCCESS = False

# =============================================================================
# 5. EMBEDDING VISUALIZATION
# =============================================================================
print("\n" + "="*70)
print("STEP 5: EMBEDDING VISUALIZATION (Old vs New)")
print("="*70)

def get_bert_embeddings(texts, model, tokenizer, batch_size=32, desc="Embedding"):
    embeddings = []
    model.eval()
    with torch.no_grad():
        for i in tqdm(range(0, len(texts), batch_size), desc=desc):
            batch = texts[i:i+batch_size]
            inputs = tokenizer(batch, padding=True, truncation=True, max_length=128, return_tensors='pt').to(DEVICE)
            outputs = model(**inputs)
            attention_mask = inputs['attention_mask']
            token_embeddings = outputs.last_hidden_state
            input_mask_expanded = attention_mask.unsqueeze(-1).expand(token_embeddings.size()).float()
            sum_embeddings = torch.sum(token_embeddings * input_mask_expanded, 1)
            sum_mask = torch.clamp(input_mask_expanded.sum(1), min=1e-9)
            mean_embeddings = sum_embeddings / sum_mask
            embeddings.append(mean_embeddings.cpu().numpy())
    return np.vstack(embeddings)

try:
    print("Loading SudaBERT...")
    sudabert_tokenizer = AutoTokenizer.from_pretrained("Enigma-for-AI/bert-base-sudabert")
    sudabert_model = AutoModel.from_pretrained("Enigma-for-AI/bert-base-sudabert").to(DEVICE)
    
    # Sample for embeddings
    old_embed_sample = random.sample(old_corpus_sample, EMBED_SAMPLE_SIZE)
    new_embed_sample = random.sample(new_corpus_sample, EMBED_SAMPLE_SIZE)
    
    print(f"Computing embeddings ({EMBED_SAMPLE_SIZE} samples each)...")
    old_emb = get_bert_embeddings(old_embed_sample, sudabert_model, sudabert_tokenizer, desc="Old Corpus")
    new_emb = get_bert_embeddings(new_embed_sample, sudabert_model, sudabert_tokenizer, desc="New Corpus")
    
    # t-SNE visualization
    print("Creating t-SNE visualization...")
    combined_emb = np.vstack([old_emb, new_emb])
    labels = ['Old Corpus (2015-2020)'] * len(old_emb) + ['New Corpus (2023-2025)'] * len(new_emb)
    
    pca = PCA(n_components=50)
    combined_pca = pca.fit_transform(combined_emb)
    
    tsne = TSNE(n_components=2, random_state=RANDOM_SEED, perplexity=30, max_iter=1000)
    combined_tsne = tsne.fit_transform(combined_pca)
    
    # Plot
    fig, ax = plt.subplots(figsize=(12, 10))
    
    colors = {'Old Corpus (2015-2020)': '#2ecc71', 'New Corpus (2023-2025)': '#e74c3c'}
    
    for label in ['Old Corpus (2015-2020)', 'New Corpus (2023-2025)']:
        mask = np.array(labels) == label
        ax.scatter(combined_tsne[mask, 0], combined_tsne[mask, 1], c=colors[label], label=label, alpha=0.5, s=20)
    
    ax.set_xlabel('t-SNE Dimension 1', fontsize=12)
    ax.set_ylabel('t-SNE Dimension 2', fontsize=12)
    ax.set_title('t-SNE: Temporal Language Shift in SudaBERT Space\n(2015-2020 vs 2023-2025)', fontsize=14, fontweight='bold')
    ax.legend(fontsize=12)
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "tsne_old_vs_new.png", dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Saved: tsne_old_vs_new.png")
    
    EMBED_SUCCESS = True
except Exception as e:
    print(f"Error: {e}")
    EMBED_SUCCESS = False

# =============================================================================
# 6. SUMMARY
# =============================================================================
print("\n" + "="*70)
print("SUMMARY: TEMPORAL LANGUAGE SHIFT (2015-2020 → 2023-2025)")
print("="*70)

print(f"\n📊 VOCABULARY CHANGES:")
print(f"   Words only in OLD corpus (disappeared): {len(only_in_old):,}")
print(f"   Words only in NEW corpus (emerged): {len(only_in_new):,}")
print(f"   Shared vocabulary: {len(shared_vocab):,}")

print(f"\n📈 KEY EMERGED WORDS (War Period):")
for word, freq in top_new_unique[:10]:
    print(f"   • {word} ({freq} occurrences)")

print(f"\n📉 KEY DISAPPEARED WORDS (Pre-War):")
for word, freq in top_old_unique[:10]:
    print(f"   • {word} ({freq} occurrences)")

if LDA_SUCCESS:
    print(f"\n📊 TOPIC SHIFT:")
    print(f"   Jensen-Shannon Divergence: {js_div:.4f}")
    print(f"   (Higher = more different topic distributions)")

print(f"\n📁 All results saved to: {OUTPUT_DIR}")
print("\nFiles generated:")
for f in sorted(OUTPUT_DIR.glob("*")):
    print(f"  - {f.name}")

print("\n" + "="*70)
print("ANALYSIS COMPLETE")
print("="*70)
