#!/usr/bin/env python3
"""
Three-Way Corpus Similarity Analysis
=====================================
Compares:
1. Old SudaBERT Corpus (2015-2020) - 6.3M sentences
2. New Telegram Corpus (2023-2025) - 460K sentences  
3. Sudanese Sentiment Dataset (2013-2015) - 5.3K sentences

This will answer:
- Was the original SudaBERT training data aligned with sentiment task?
- How did Sudanese Arabic change over time?
- Why did SudaBERT-v2 not improve on sentiment?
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
from matplotlib_venn import venn3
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

print("="*70)
print("THREE-WAY CORPUS SIMILARITY ANALYSIS")
print("="*70)

# =============================================================================
# CONFIGURATION
# =============================================================================
OLD_CORPUS_DIR = "data/raw/Sudanese_txt_cleaned_all/"
NEW_CORPUS_PATH = "data/raw/Sudanese_new_only/sudanese_telegram_ALL_cleaned.txt"
SENTIMENT_TRAIN_PATH = "data/splits/Sudanese-Sentiment/train.json"
SENTIMENT_TEST_PATH = "data/splits/Sudanese-Sentiment/test.json"

OUTPUT_DIR = Path("results/similarity_analysis")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

SAMPLE_SIZE = 5000  # Sample size for each corpus (for fair comparison)
EMBED_SAMPLE_SIZE = 1500  # Smaller sample for embeddings (speed)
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

# --- Load Sentiment Dataset ---
sentiment_texts = []
if os.path.exists(SENTIMENT_TRAIN_PATH):
    with open(SENTIMENT_TRAIN_PATH, 'r', encoding='utf-8') as f:
        train_data = json.load(f)
        sentiment_texts.extend([item['text'] for item in train_data])
if os.path.exists(SENTIMENT_TEST_PATH):
    with open(SENTIMENT_TEST_PATH, 'r', encoding='utf-8') as f:
        test_data = json.load(f)
        sentiment_texts.extend([item['text'] for item in test_data])
print(f"Sentiment Dataset (2013-2015): {len(sentiment_texts)} samples")

# --- Load New Corpus (2023-2025) ---
new_corpus_texts = []
if os.path.exists(NEW_CORPUS_PATH):
    with open(NEW_CORPUS_PATH, 'r', encoding='utf-8') as f:
        new_corpus_texts = [line.strip() for line in f if line.strip()]
print(f"New Corpus (2023-2025): {len(new_corpus_texts)} samples")

# --- Load Old Corpus (2015-2020) ---
old_corpus_texts = []
print("Loading Old Corpus (this may take a moment)...")
for filename in os.listdir(OLD_CORPUS_DIR):
    if filename.endswith('.txt'):
        filepath = os.path.join(OLD_CORPUS_DIR, filename)
        print(f"  Loading {filename}...")
        with open(filepath, 'r', encoding='utf-8') as f:
            # Read in chunks to avoid memory issues
            count = 0
            for line in f:
                line = line.strip()
                if line and len(line) > 10:  # Filter very short lines
                    old_corpus_texts.append(line)
                    count += 1
                    # Stop early if we have enough for sampling
                    if len(old_corpus_texts) >= 500000:  # Keep 500K for sampling
                        break
            print(f"    Loaded {count} lines")
        if len(old_corpus_texts) >= 500000:
            break

print(f"Old Corpus (2015-2020): {len(old_corpus_texts)} samples loaded")

# --- Sample from each corpus ---
print("\nSampling from each corpus...")
sentiment_sample = sentiment_texts  # Use all (only 5345)
new_corpus_sample = random.sample(new_corpus_texts, min(SAMPLE_SIZE, len(new_corpus_texts)))
old_corpus_sample = random.sample(old_corpus_texts, min(SAMPLE_SIZE, len(old_corpus_texts)))

print(f"  Sentiment sample: {len(sentiment_sample)}")
print(f"  New corpus sample: {len(new_corpus_sample)}")
print(f"  Old corpus sample: {len(old_corpus_sample)}")

# =============================================================================
# 2. VOCABULARY ANALYSIS
# =============================================================================
print("\n" + "="*70)
print("STEP 2: VOCABULARY ANALYSIS (Three-Way)")
print("="*70)

def simple_tokenize(text):
    """Simple Arabic-aware tokenization"""
    text = re.sub(r'[^\u0600-\u06FF\s]', ' ', text)
    tokens = text.split()
    tokens = [t for t in tokens if len(t) > 1]
    return tokens

# Tokenize all datasets
print("Tokenizing datasets...")
sentiment_tokens = []
for text in tqdm(sentiment_sample, desc="Sentiment"):
    sentiment_tokens.extend(simple_tokenize(text))

new_corpus_tokens = []
for text in tqdm(new_corpus_sample, desc="New Corpus"):
    new_corpus_tokens.extend(simple_tokenize(text))

old_corpus_tokens = []
for text in tqdm(old_corpus_sample, desc="Old Corpus"):
    old_corpus_tokens.extend(simple_tokenize(text))

# Get unique vocabularies
sentiment_vocab = set(sentiment_tokens)
new_corpus_vocab = set(new_corpus_tokens)
old_corpus_vocab = set(old_corpus_tokens)

print(f"\nVocabulary sizes:")
print(f"  Sentiment: {len(sentiment_vocab):,}")
print(f"  New Corpus: {len(new_corpus_vocab):,}")
print(f"  Old Corpus: {len(old_corpus_vocab):,}")

# Calculate pairwise overlaps
def jaccard(set1, set2):
    intersection = len(set1 & set2)
    union = len(set1 | set2)
    return intersection / union if union > 0 else 0

def coverage(set1, set2):
    """What percentage of set1 appears in set2"""
    intersection = len(set1 & set2)
    return intersection / len(set1) if len(set1) > 0 else 0

# Pairwise Jaccard similarities
jaccard_sent_new = jaccard(sentiment_vocab, new_corpus_vocab)
jaccard_sent_old = jaccard(sentiment_vocab, old_corpus_vocab)
jaccard_old_new = jaccard(old_corpus_vocab, new_corpus_vocab)

# Coverage metrics
sent_in_old = coverage(sentiment_vocab, old_corpus_vocab)
sent_in_new = coverage(sentiment_vocab, new_corpus_vocab)
old_in_new = coverage(old_corpus_vocab, new_corpus_vocab)

print(f"\nPairwise Jaccard Similarities:")
print(f"  Sentiment vs Old Corpus:  {jaccard_sent_old:.4f} ({jaccard_sent_old*100:.2f}%)")
print(f"  Sentiment vs New Corpus:  {jaccard_sent_new:.4f} ({jaccard_sent_new*100:.2f}%)")
print(f"  Old Corpus vs New Corpus: {jaccard_old_new:.4f} ({jaccard_old_new*100:.2f}%)")

print(f"\nCoverage (what % of vocab A appears in B):")
print(f"  Sentiment vocab in Old Corpus: {sent_in_old:.4f} ({sent_in_old*100:.2f}%)")
print(f"  Sentiment vocab in New Corpus: {sent_in_new:.4f} ({sent_in_new*100:.2f}%)")
print(f"  Old Corpus vocab in New Corpus: {old_in_new:.4f} ({old_in_new*100:.2f}%)")

# Save vocabulary stats
vocab_stats_3way = {
    "vocabulary_sizes": {
        "sentiment": len(sentiment_vocab),
        "new_corpus": len(new_corpus_vocab),
        "old_corpus": len(old_corpus_vocab)
    },
    "jaccard_similarities": {
        "sentiment_vs_old": jaccard_sent_old,
        "sentiment_vs_new": jaccard_sent_new,
        "old_vs_new": jaccard_old_new
    },
    "coverage": {
        "sentiment_in_old": sent_in_old,
        "sentiment_in_new": sent_in_new,
        "old_in_new": old_in_new
    }
}

with open(OUTPUT_DIR / "vocabulary_stats_3way.json", 'w', encoding='utf-8') as f:
    json.dump(vocab_stats_3way, f, indent=2)

# --- Visualization 1: Three-Way Venn Diagram ---
print("\nCreating Venn diagram...")

# Calculate set sizes for Venn diagram
only_sentiment = len(sentiment_vocab - new_corpus_vocab - old_corpus_vocab)
only_new = len(new_corpus_vocab - sentiment_vocab - old_corpus_vocab)
only_old = len(old_corpus_vocab - sentiment_vocab - new_corpus_vocab)
sent_new_only = len((sentiment_vocab & new_corpus_vocab) - old_corpus_vocab)
sent_old_only = len((sentiment_vocab & old_corpus_vocab) - new_corpus_vocab)
old_new_only = len((old_corpus_vocab & new_corpus_vocab) - sentiment_vocab)
all_three = len(sentiment_vocab & new_corpus_vocab & old_corpus_vocab)

fig, ax = plt.subplots(figsize=(12, 10))
venn = venn3(
    subsets=(only_sentiment, only_new, sent_new_only, only_old, sent_old_only, old_new_only, all_three),
    set_labels=('Sentiment\n(2013-2015)', 'New Corpus\n(2023-2025)', 'Old Corpus\n(2015-2020)'),
    ax=ax
)

# Customize colors
colors = ['#3498db', '#e74c3c', '#2ecc71']
for i, patch_id in enumerate(['100', '010', '001']):
    if venn.get_patch_by_id(patch_id):
        venn.get_patch_by_id(patch_id).set_color(colors[i])
        venn.get_patch_by_id(patch_id).set_alpha(0.5)

ax.set_title('Three-Way Vocabulary Overlap Analysis', fontsize=14, fontweight='bold')
plt.tight_layout()
plt.savefig(OUTPUT_DIR / "vocab_venn_3way.png", dpi=150, bbox_inches='tight')
plt.close()
print(f"  Saved: vocab_venn_3way.png")

# --- Visualization 2: Similarity Comparison Bar Chart ---
fig, axes = plt.subplots(1, 2, figsize=(14, 5))

# Jaccard similarities
ax1 = axes[0]
comparisons = ['Sentiment\nvs Old', 'Sentiment\nvs New', 'Old vs New']
jaccard_values = [jaccard_sent_old * 100, jaccard_sent_new * 100, jaccard_old_new * 100]
colors = ['#2ecc71', '#e74c3c', '#9b59b6']
bars = ax1.bar(comparisons, jaccard_values, color=colors, edgecolor='black', linewidth=1.2)
for bar, val in zip(bars, jaccard_values):
    ax1.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.5, 
             f'{val:.1f}%', ha='center', va='bottom', fontsize=12, fontweight='bold')
ax1.set_ylabel('Jaccard Similarity (%)', fontsize=12)
ax1.set_title('Vocabulary Overlap (Jaccard Similarity)', fontsize=13, fontweight='bold')
ax1.set_ylim(0, max(jaccard_values) + 5)

# Coverage (sentiment vocab in other corpora)
ax2 = axes[1]
coverage_labels = ['Sentiment vocab\nin Old Corpus', 'Sentiment vocab\nin New Corpus']
coverage_values = [sent_in_old * 100, sent_in_new * 100]
colors2 = ['#2ecc71', '#e74c3c']
bars2 = ax2.bar(coverage_labels, coverage_values, color=colors2, edgecolor='black', linewidth=1.2)
for bar, val in zip(bars2, coverage_values):
    ax2.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 1, 
             f'{val:.1f}%', ha='center', va='bottom', fontsize=12, fontweight='bold')
ax2.set_ylabel('Coverage (%)', fontsize=12)
ax2.set_title('How Much Sentiment Vocabulary Appears in Each Corpus', fontsize=13, fontweight='bold')
ax2.set_ylim(0, max(coverage_values) + 10)

plt.tight_layout()
plt.savefig(OUTPUT_DIR / "vocab_comparison_3way.png", dpi=150, bbox_inches='tight')
plt.close()
print(f"  Saved: vocab_comparison_3way.png")

# =============================================================================
# 3. EMBEDDING ANALYSIS (Three-Way)
# =============================================================================
print("\n" + "="*70)
print("STEP 3: EMBEDDING ANALYSIS (Three-Way)")
print("="*70)

def get_bert_embeddings(texts, model, tokenizer, batch_size=32, desc="Embedding"):
    """Get sentence embeddings using mean pooling"""
    embeddings = []
    model.eval()
    
    with torch.no_grad():
        for i in tqdm(range(0, len(texts), batch_size), desc=desc):
            batch = texts[i:i+batch_size]
            inputs = tokenizer(
                batch, 
                padding=True, 
                truncation=True, 
                max_length=128, 
                return_tensors='pt'
            ).to(DEVICE)
            
            outputs = model(**inputs)
            attention_mask = inputs['attention_mask']
            token_embeddings = outputs.last_hidden_state
            input_mask_expanded = attention_mask.unsqueeze(-1).expand(token_embeddings.size()).float()
            sum_embeddings = torch.sum(token_embeddings * input_mask_expanded, 1)
            sum_mask = torch.clamp(input_mask_expanded.sum(1), min=1e-9)
            mean_embeddings = sum_embeddings / sum_mask
            
            embeddings.append(mean_embeddings.cpu().numpy())
    
    return np.vstack(embeddings)

# Load SudaBERT
print("Loading SudaBERT...")
try:
    sudabert_tokenizer = AutoTokenizer.from_pretrained("Enigma-for-AI/bert-base-sudabert")
    sudabert_model = AutoModel.from_pretrained("Enigma-for-AI/bert-base-sudabert").to(DEVICE)
    
    # Sample for embeddings
    sentiment_embed = random.sample(sentiment_sample, min(EMBED_SAMPLE_SIZE, len(sentiment_sample)))
    new_corpus_embed = random.sample(new_corpus_sample, EMBED_SAMPLE_SIZE)
    old_corpus_embed = random.sample(old_corpus_sample, EMBED_SAMPLE_SIZE)
    
    print(f"\nComputing embeddings ({EMBED_SAMPLE_SIZE} samples each)...")
    sentiment_emb = get_bert_embeddings(sentiment_embed, sudabert_model, sudabert_tokenizer, desc="Sentiment")
    new_corpus_emb = get_bert_embeddings(new_corpus_embed, sudabert_model, sudabert_tokenizer, desc="New Corpus")
    old_corpus_emb = get_bert_embeddings(old_corpus_embed, sudabert_model, sudabert_tokenizer, desc="Old Corpus")
    
    EMBED_SUCCESS = True
except Exception as e:
    print(f"Error: {e}")
    EMBED_SUCCESS = False

if EMBED_SUCCESS:
    # Calculate pairwise centroid similarities
    from sklearn.metrics.pairwise import cosine_similarity
    
    centroid_sentiment = sentiment_emb.mean(axis=0)
    centroid_new = new_corpus_emb.mean(axis=0)
    centroid_old = old_corpus_emb.mean(axis=0)
    
    sim_sent_old = cosine_similarity([centroid_sentiment], [centroid_old])[0][0]
    sim_sent_new = cosine_similarity([centroid_sentiment], [centroid_new])[0][0]
    sim_old_new = cosine_similarity([centroid_old], [centroid_new])[0][0]
    
    print(f"\nSudaBERT Centroid Cosine Similarities:")
    print(f"  Sentiment vs Old Corpus:  {sim_sent_old:.4f}")
    print(f"  Sentiment vs New Corpus:  {sim_sent_new:.4f}")
    print(f"  Old Corpus vs New Corpus: {sim_old_new:.4f}")
    
    embedding_stats_3way = {
        "centroid_similarities": {
            "sentiment_vs_old": float(sim_sent_old),
            "sentiment_vs_new": float(sim_sent_new),
            "old_vs_new": float(sim_old_new)
        }
    }
    
    with open(OUTPUT_DIR / "embedding_stats_3way.json", 'w', encoding='utf-8') as f:
        json.dump(embedding_stats_3way, f, indent=2)
    
    # --- Visualization 3: t-SNE of all three corpora ---
    print("\nCreating t-SNE visualization...")
    
    # Combine all embeddings
    combined_emb = np.vstack([sentiment_emb, new_corpus_emb, old_corpus_emb])
    labels = (['Sentiment (2013-2015)'] * len(sentiment_emb) + 
              ['New Corpus (2023-2025)'] * len(new_corpus_emb) + 
              ['Old Corpus (2015-2020)'] * len(old_corpus_emb))
    
    # PCA first
    print("  Applying PCA...")
    pca = PCA(n_components=50)
    combined_pca = pca.fit_transform(combined_emb)
    
    # t-SNE
    print("  Applying t-SNE...")
    tsne = TSNE(n_components=2, random_state=RANDOM_SEED, perplexity=30, max_iter=1000)
    combined_tsne = tsne.fit_transform(combined_pca)
    
    # Plot
    fig, ax = plt.subplots(figsize=(14, 10))
    
    colors = {
        'Sentiment (2013-2015)': '#3498db',
        'New Corpus (2023-2025)': '#e74c3c',
        'Old Corpus (2015-2020)': '#2ecc71'
    }
    
    for label in ['Sentiment (2013-2015)', 'Old Corpus (2015-2020)', 'New Corpus (2023-2025)']:
        mask = np.array(labels) == label
        ax.scatter(
            combined_tsne[mask, 0], 
            combined_tsne[mask, 1], 
            c=colors[label], 
            label=label, 
            alpha=0.6, 
            s=25
        )
    
    ax.set_xlabel('t-SNE Dimension 1', fontsize=12)
    ax.set_ylabel('t-SNE Dimension 2', fontsize=12)
    ax.set_title('t-SNE: Three-Way Corpus Comparison in SudaBERT Embedding Space', fontsize=14, fontweight='bold')
    ax.legend(fontsize=12, loc='best')
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "tsne_3way.png", dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  Saved: tsne_3way.png")
    
    # --- Visualization 4: Similarity Heatmap ---
    fig, ax = plt.subplots(figsize=(8, 6))
    
    sim_matrix = np.array([
        [1.0, sim_sent_old, sim_sent_new],
        [sim_sent_old, 1.0, sim_old_new],
        [sim_sent_new, sim_old_new, 1.0]
    ])
    
    labels_short = ['Sentiment\n(2013-2015)', 'Old Corpus\n(2015-2020)', 'New Corpus\n(2023-2025)']
    
    sns.heatmap(
        sim_matrix,
        annot=True,
        fmt='.3f',
        cmap='RdYlGn',
        xticklabels=labels_short,
        yticklabels=labels_short,
        ax=ax,
        vmin=0.5,
        vmax=1.0,
        square=True
    )
    ax.set_title('SudaBERT Embedding Centroid Similarities', fontsize=14, fontweight='bold')
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "similarity_heatmap_3way.png", dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  Saved: similarity_heatmap_3way.png")

# =============================================================================
# 4. SUMMARY
# =============================================================================
print("\n" + "="*70)
print("SUMMARY OF THREE-WAY COMPARISON")
print("="*70)

print("\n📊 VOCABULARY OVERLAP (Jaccard Similarity):")
print(f"   Sentiment vs Old Corpus:  {jaccard_sent_old*100:.2f}%  {'✅ Higher' if jaccard_sent_old > jaccard_sent_new else '❌ Lower'}")
print(f"   Sentiment vs New Corpus:  {jaccard_sent_new*100:.2f}%  {'✅ Higher' if jaccard_sent_new > jaccard_sent_old else '❌ Lower'}")
print(f"   Old vs New Corpus:        {jaccard_old_new*100:.2f}%")

print("\n📊 SENTIMENT VOCABULARY COVERAGE:")
print(f"   In Old Corpus: {sent_in_old*100:.2f}%  {'✅ Higher' if sent_in_old > sent_in_new else '❌ Lower'}")
print(f"   In New Corpus: {sent_in_new*100:.2f}%  {'✅ Higher' if sent_in_new > sent_in_old else '❌ Lower'}")

if EMBED_SUCCESS:
    print("\n📊 SUDABERT EMBEDDING SIMILARITY:")
    print(f"   Sentiment vs Old Corpus:  {sim_sent_old:.4f}  {'✅ Higher' if sim_sent_old > sim_sent_new else '❌ Lower'}")
    print(f"   Sentiment vs New Corpus:  {sim_sent_new:.4f}  {'✅ Higher' if sim_sent_new > sim_sent_old else '❌ Lower'}")
    print(f"   Old vs New Corpus:        {sim_old_new:.4f}")

print("\n" + "="*70)
print("KEY FINDING:")
print("="*70)
if jaccard_sent_old > jaccard_sent_new and sent_in_old > sent_in_new:
    print("✅ The OLD corpus (2015-2020) is MORE SIMILAR to the Sentiment dataset")
    print("   than the NEW corpus (2023-2025).")
    print("\n   This explains why SudaBERT (trained on old data) works well on sentiment,")
    print("   but SudaBERT-v2 (trained on new data) does not improve.")
else:
    print("⚠️ Results show mixed patterns - check the visualizations for details.")

print(f"\n📁 All results saved to: {OUTPUT_DIR}")
print("\nFiles generated:")
for f in sorted(OUTPUT_DIR.glob("*3way*")):
    print(f"  - {f.name}")

print("\n" + "="*70)
print("ANALYSIS COMPLETE")
print("="*70)# Copy the entire script content from above
