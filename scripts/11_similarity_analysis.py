#!/usr/bin/env python3
"""
Dataset Similarity Analysis
===========================
Compares Sudanese Sentiment Dataset (2013-2015) with New Telegram Corpus (2023-2025)

Three levels of analysis:
1. Vocabulary/Word-Level Similarity
2. Semantic/Embedding-Level Similarity (SudaBERT + Sentence-Transformers)
3. Topic-Level Similarity (LDA)

Output: Visualizations + quantitative metrics
"""

import json
import random
import re
import os
import numpy as np
import pandas as pd
from collections import Counter
from pathlib import Path
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use('Agg')  # Non-interactive backend
from matplotlib_venn import venn2
import seaborn as sns
from tqdm import tqdm
import warnings
warnings.filterwarnings('ignore')

# For embeddings
import torch
from transformers import AutoTokenizer, AutoModel
from sentence_transformers import SentenceTransformer

# For dimensionality reduction
from sklearn.manifold import TSNE
from sklearn.decomposition import PCA

# For topic modeling
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.decomposition import LatentDirichletAllocation

# For UMAP (better than t-SNE for cluster separation)
try:
    import umap
    UMAP_AVAILABLE = True
except ImportError:
    UMAP_AVAILABLE = False
    print("UMAP not available, will use t-SNE only")

print("="*70)
print("DATASET SIMILARITY ANALYSIS")
print("="*70)

# =============================================================================
# CONFIGURATION
# =============================================================================
SENTIMENT_DATA_PATH = "data/splits/Sudanese-Sentiment/train.json"
SENTIMENT_TEST_PATH = "data/splits/Sudanese-Sentiment/test.json"
NEW_CORPUS_PATH = "data/raw/Sudanese_new_only/sudanese_telegram_ALL_cleaned.txt"
OUTPUT_DIR = Path("results/similarity_analysis")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

SAMPLE_SIZE = 5345  # Match sentiment dataset size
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

# Load Sentiment Dataset (combine train + test for full picture)
sentiment_texts = []

if os.path.exists(SENTIMENT_DATA_PATH):
    with open(SENTIMENT_DATA_PATH, 'r', encoding='utf-8') as f:
        train_data = json.load(f)
        sentiment_texts.extend([item['text'] for item in train_data])
        
if os.path.exists(SENTIMENT_TEST_PATH):
    with open(SENTIMENT_TEST_PATH, 'r', encoding='utf-8') as f:
        test_data = json.load(f)
        sentiment_texts.extend([item['text'] for item in test_data])

print(f"Sentiment Dataset: {len(sentiment_texts)} samples")

# Load New Corpus
new_corpus_texts = []
if os.path.exists(NEW_CORPUS_PATH):
    with open(NEW_CORPUS_PATH, 'r', encoding='utf-8') as f:
        new_corpus_texts = [line.strip() for line in f if line.strip()]
else:
    # Try alternative path
    alt_path = "data/raw/sudanese_telegram_ALL_cleaned.txt"
    if os.path.exists(alt_path):
        with open(alt_path, 'r', encoding='utf-8') as f:
            new_corpus_texts = [line.strip() for line in f if line.strip()]

print(f"New Corpus (full): {len(new_corpus_texts)} samples")

# Sample from new corpus to match sentiment size
if len(new_corpus_texts) > SAMPLE_SIZE:
    new_corpus_sample = random.sample(new_corpus_texts, SAMPLE_SIZE)
else:
    new_corpus_sample = new_corpus_texts
    
print(f"New Corpus (sampled): {len(new_corpus_sample)} samples")

# =============================================================================
# 2. VOCABULARY ANALYSIS
# =============================================================================
print("\n" + "="*70)
print("STEP 2: VOCABULARY ANALYSIS")
print("="*70)

def simple_tokenize(text):
    """Simple Arabic-aware tokenization"""
    # Remove non-Arabic characters except spaces
    text = re.sub(r'[^\u0600-\u06FF\s]', ' ', text)
    # Split on whitespace
    tokens = text.split()
    # Remove very short tokens
    tokens = [t for t in tokens if len(t) > 1]
    return tokens

# Tokenize both datasets
print("Tokenizing datasets...")
sentiment_tokens = []
for text in tqdm(sentiment_texts, desc="Tokenizing sentiment"):
    sentiment_tokens.extend(simple_tokenize(text))

new_corpus_tokens = []
for text in tqdm(new_corpus_sample, desc="Tokenizing new corpus"):
    new_corpus_tokens.extend(simple_tokenize(text))

# Get unique vocabularies
sentiment_vocab = set(sentiment_tokens)
new_corpus_vocab = set(new_corpus_tokens)

# Calculate overlap
intersection = sentiment_vocab & new_corpus_vocab
union = sentiment_vocab | new_corpus_vocab

jaccard_similarity = len(intersection) / len(union) if union else 0
sentiment_coverage = len(intersection) / len(sentiment_vocab) if sentiment_vocab else 0
new_corpus_coverage = len(intersection) / len(new_corpus_vocab) if new_corpus_vocab else 0

print(f"\nVocabulary Statistics:")
print(f"  Sentiment vocabulary size: {len(sentiment_vocab):,}")
print(f"  New corpus vocabulary size: {len(new_corpus_vocab):,}")
print(f"  Overlap (intersection): {len(intersection):,}")
print(f"  Union: {len(union):,}")
print(f"\nSimilarity Metrics:")
print(f"  Jaccard Similarity: {jaccard_similarity:.4f} ({jaccard_similarity*100:.2f}%)")
print(f"  Sentiment vocab in new corpus: {sentiment_coverage:.4f} ({sentiment_coverage*100:.2f}%)")
print(f"  New corpus vocab in sentiment: {new_corpus_coverage:.4f} ({new_corpus_coverage*100:.2f}%)")

# Save vocabulary stats
vocab_stats = {
    "sentiment_vocab_size": len(sentiment_vocab),
    "new_corpus_vocab_size": len(new_corpus_vocab),
    "intersection_size": len(intersection),
    "union_size": len(union),
    "jaccard_similarity": jaccard_similarity,
    "sentiment_coverage": sentiment_coverage,
    "new_corpus_coverage": new_corpus_coverage
}

with open(OUTPUT_DIR / "vocabulary_stats.json", 'w', encoding='utf-8') as f:
    json.dump(vocab_stats, f, indent=2)

# --- Visualization 1: Venn Diagram ---
print("\nCreating Venn diagram...")
fig, ax = plt.subplots(figsize=(10, 8))
venn = venn2(
    subsets=(
        len(sentiment_vocab - new_corpus_vocab),  # Only in sentiment
        len(new_corpus_vocab - sentiment_vocab),  # Only in new corpus
        len(intersection)  # In both
    ),
    set_labels=('Sentiment Dataset\n(2013-2015)', 'New Corpus\n(2023-2025)'),
    ax=ax
)

# Customize colors
if venn.get_patch_by_id('10'):
    venn.get_patch_by_id('10').set_color('#3498db')
    venn.get_patch_by_id('10').set_alpha(0.6)
if venn.get_patch_by_id('01'):
    venn.get_patch_by_id('01').set_color('#e74c3c')
    venn.get_patch_by_id('01').set_alpha(0.6)
if venn.get_patch_by_id('11'):
    venn.get_patch_by_id('11').set_color('#9b59b6')
    venn.get_patch_by_id('11').set_alpha(0.6)

ax.set_title(f'Vocabulary Overlap Analysis\nJaccard Similarity: {jaccard_similarity*100:.2f}%', fontsize=14, fontweight='bold')
plt.tight_layout()
plt.savefig(OUTPUT_DIR / "vocab_venn_diagram.png", dpi=150, bbox_inches='tight')
plt.close()
print(f"  Saved: vocab_venn_diagram.png")

# --- Visualization 2: Bar Chart ---
fig, ax = plt.subplots(figsize=(10, 6))
metrics = ['Jaccard\nSimilarity', 'Sentiment Vocab\nin New Corpus', 'New Corpus Vocab\nin Sentiment']
values = [jaccard_similarity * 100, sentiment_coverage * 100, new_corpus_coverage * 100]
colors = ['#3498db', '#2ecc71', '#e74c3c']

bars = ax.bar(metrics, values, color=colors, edgecolor='black', linewidth=1.2)

for bar, val in zip(bars, values):
    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 1, 
            f'{val:.1f}%', ha='center', va='bottom', fontsize=12, fontweight='bold')

ax.set_ylabel('Percentage (%)', fontsize=12)
ax.set_title('Vocabulary Similarity Metrics', fontsize=14, fontweight='bold')
ax.set_ylim(0, max(values) + 15)
ax.axhline(y=50, color='gray', linestyle='--', alpha=0.5, label='50% threshold')
ax.legend()
plt.tight_layout()
plt.savefig(OUTPUT_DIR / "vocab_similarity_bars.png", dpi=150, bbox_inches='tight')
plt.close()
print(f"  Saved: vocab_similarity_bars.png")

# --- Top unique words in each dataset ---
sentiment_only = sentiment_vocab - new_corpus_vocab
new_corpus_only = new_corpus_vocab - sentiment_vocab

# Get frequency of unique words
sentiment_token_freq = Counter(sentiment_tokens)
new_corpus_token_freq = Counter(new_corpus_tokens)

sentiment_unique_freq = {w: sentiment_token_freq[w] for w in sentiment_only}
new_corpus_unique_freq = {w: new_corpus_token_freq[w] for w in new_corpus_only}

top_sentiment_unique = sorted(sentiment_unique_freq.items(), key=lambda x: -x[1])[:20]
top_new_corpus_unique = sorted(new_corpus_unique_freq.items(), key=lambda x: -x[1])[:20]

print(f"\nTop 20 words ONLY in Sentiment Dataset:")
for word, freq in top_sentiment_unique[:10]:
    print(f"  {word}: {freq}")

print(f"\nTop 20 words ONLY in New Corpus:")
for word, freq in top_new_corpus_unique[:10]:
    print(f"  {word}: {freq}")

# Save unique words
unique_words = {
    "sentiment_only_top20": top_sentiment_unique,
    "new_corpus_only_top20": top_new_corpus_unique
}
with open(OUTPUT_DIR / "unique_words.json", 'w', encoding='utf-8') as f:
    json.dump(unique_words, f, indent=2, ensure_ascii=False)

# =============================================================================
# 3. EMBEDDING ANALYSIS
# =============================================================================
print("\n" + "="*70)
print("STEP 3: EMBEDDING ANALYSIS")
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
            # Mean pooling over sequence length
            attention_mask = inputs['attention_mask']
            token_embeddings = outputs.last_hidden_state
            input_mask_expanded = attention_mask.unsqueeze(-1).expand(token_embeddings.size()).float()
            sum_embeddings = torch.sum(token_embeddings * input_mask_expanded, 1)
            sum_mask = torch.clamp(input_mask_expanded.sum(1), min=1e-9)
            mean_embeddings = sum_embeddings / sum_mask
            
            embeddings.append(mean_embeddings.cpu().numpy())
    
    return np.vstack(embeddings)

# --- 3.1 SudaBERT Embeddings ---
print("\n3.1 Computing SudaBERT embeddings...")
try:
    sudabert_tokenizer = AutoTokenizer.from_pretrained("Enigma-for-AI/bert-base-sudabert")
    sudabert_model = AutoModel.from_pretrained("Enigma-for-AI/bert-base-sudabert").to(DEVICE)
    
    # Use smaller sample for embedding (faster)
    embed_sample_size = min(2000, len(sentiment_texts), len(new_corpus_sample))
    sentiment_embed_sample = random.sample(sentiment_texts, embed_sample_size)
    new_corpus_embed_sample = random.sample(new_corpus_sample, embed_sample_size)
    
    sentiment_sudabert_emb = get_bert_embeddings(
        sentiment_embed_sample, sudabert_model, sudabert_tokenizer, desc="SudaBERT Sentiment"
    )
    new_corpus_sudabert_emb = get_bert_embeddings(
        new_corpus_embed_sample, sudabert_model, sudabert_tokenizer, desc="SudaBERT New Corpus"
    )
    
    print(f"  Sentiment embeddings shape: {sentiment_sudabert_emb.shape}")
    print(f"  New corpus embeddings shape: {new_corpus_sudabert_emb.shape}")
    
    SUDABERT_SUCCESS = True
except Exception as e:
    print(f"  Error loading SudaBERT: {e}")
    SUDABERT_SUCCESS = False

# --- 3.2 Sentence-Transformers Embeddings ---
print("\n3.2 Computing Sentence-Transformers embeddings...")
try:
    # Use multilingual model
    st_model = SentenceTransformer('sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2')
    
    sentiment_st_emb = st_model.encode(
        sentiment_embed_sample, 
        show_progress_bar=True, 
        batch_size=64
    )
    new_corpus_st_emb = st_model.encode(
        new_corpus_embed_sample, 
        show_progress_bar=True, 
        batch_size=64
    )
    
    print(f"  Sentiment embeddings shape: {sentiment_st_emb.shape}")
    print(f"  New corpus embeddings shape: {new_corpus_st_emb.shape}")
    
    ST_SUCCESS = True
except Exception as e:
    print(f"  Error with Sentence-Transformers: {e}")
    ST_SUCCESS = False

# --- 3.3 Calculate Embedding Similarities ---
print("\n3.3 Calculating embedding similarities...")

def calculate_embedding_metrics(emb1, emb2, name):
    """Calculate various similarity metrics between two embedding sets"""
    from sklearn.metrics.pairwise import cosine_similarity
    
    # Centroid similarity
    centroid1 = emb1.mean(axis=0)
    centroid2 = emb2.mean(axis=0)
    centroid_sim = cosine_similarity([centroid1], [centroid2])[0][0]
    
    # Average pairwise similarity (sample for speed)
    sample_size = min(500, len(emb1), len(emb2))
    idx1 = random.sample(range(len(emb1)), sample_size)
    idx2 = random.sample(range(len(emb2)), sample_size)
    
    pairwise_sims = cosine_similarity(emb1[idx1], emb2[idx2])
    avg_pairwise = pairwise_sims.mean()
    
    # Within-dataset similarity (cohesion)
    within1 = cosine_similarity(emb1[idx1]).mean()
    within2 = cosine_similarity(emb2[idx2]).mean()
    
    print(f"\n{name} Embedding Metrics:")
    print(f"  Centroid Cosine Similarity: {centroid_sim:.4f}")
    print(f"  Average Pairwise Similarity: {avg_pairwise:.4f}")
    print(f"  Sentiment Within-Dataset Similarity: {within1:.4f}")
    print(f"  New Corpus Within-Dataset Similarity: {within2:.4f}")
    
    return {
        "centroid_similarity": float(centroid_sim),
        "avg_pairwise_similarity": float(avg_pairwise),
        "sentiment_cohesion": float(within1),
        "new_corpus_cohesion": float(within2)
    }

embedding_metrics = {}

if SUDABERT_SUCCESS:
    embedding_metrics['sudabert'] = calculate_embedding_metrics(
        sentiment_sudabert_emb, new_corpus_sudabert_emb, "SudaBERT"
    )

if ST_SUCCESS:
    embedding_metrics['sentence_transformers'] = calculate_embedding_metrics(
        sentiment_st_emb, new_corpus_st_emb, "Sentence-Transformers"
    )

with open(OUTPUT_DIR / "embedding_metrics.json", 'w', encoding='utf-8') as f:
    json.dump(embedding_metrics, f, indent=2)

# --- 3.4 t-SNE and UMAP Visualization ---
print("\n3.4 Creating t-SNE and UMAP visualizations...")

def create_embedding_visualization(emb1, emb2, method_name, output_prefix):
    """Create t-SNE and UMAP visualizations"""
    # Combine embeddings
    combined = np.vstack([emb1, emb2])
    labels = ['Sentiment (2013-2015)'] * len(emb1) + ['New Corpus (2023-2025)'] * len(emb2)
    
    # PCA first for dimensionality reduction (speeds up t-SNE)
    print(f"  Applying PCA...")
    pca = PCA(n_components=50)
    combined_pca = pca.fit_transform(combined)
    
    # t-SNE
    print(f"  Applying t-SNE...")
    tsne = TSNE(n_components=2, random_state=RANDOM_SEED, perplexity=30, max_iter=1000)
    combined_tsne = tsne.fit_transform(combined_pca)
    
    # Plot t-SNE
    fig, ax = plt.subplots(figsize=(12, 10))
    
    colors = {'Sentiment (2013-2015)': '#3498db', 'New Corpus (2023-2025)': '#e74c3c'}
    
    for label in ['Sentiment (2013-2015)', 'New Corpus (2023-2025)']:
        mask = np.array(labels) == label
        ax.scatter(
            combined_tsne[mask, 0], 
            combined_tsne[mask, 1], 
            c=colors[label], 
            label=label, 
            alpha=0.6, 
            s=20
        )
    
    ax.set_xlabel('t-SNE Dimension 1', fontsize=12)
    ax.set_ylabel('t-SNE Dimension 2', fontsize=12)
    ax.set_title(f't-SNE Visualization of {method_name} Embeddings\nDataset Domain Comparison', fontsize=14, fontweight='bold')
    ax.legend(fontsize=11, loc='best')
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / f"{output_prefix}_tsne.png", dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  Saved: {output_prefix}_tsne.png")
    
    # UMAP (if available)
    if UMAP_AVAILABLE:
        print(f"  Applying UMAP...")
        reducer = umap.UMAP(n_components=2, random_state=RANDOM_SEED, n_neighbors=15, min_dist=0.1)
        combined_umap = reducer.fit_transform(combined_pca)
        
        fig, ax = plt.subplots(figsize=(12, 10))
        
        for label in ['Sentiment (2013-2015)', 'New Corpus (2023-2025)']:
            mask = np.array(labels) == label
            ax.scatter(
                combined_umap[mask, 0], 
                combined_umap[mask, 1], 
                c=colors[label], 
                label=label, 
                alpha=0.6, 
                s=20
            )
        
        ax.set_xlabel('UMAP Dimension 1', fontsize=12)
        ax.set_ylabel('UMAP Dimension 2', fontsize=12)
        ax.set_title(f'UMAP Visualization of {method_name} Embeddings\nDataset Domain Comparison', fontsize=14, fontweight='bold')
        ax.legend(fontsize=11, loc='best')
        plt.tight_layout()
        plt.savefig(OUTPUT_DIR / f"{output_prefix}_umap.png", dpi=150, bbox_inches='tight')
        plt.close()
        print(f"  Saved: {output_prefix}_umap.png")

if SUDABERT_SUCCESS:
    create_embedding_visualization(
        sentiment_sudabert_emb, new_corpus_sudabert_emb, 
        "SudaBERT", "sudabert"
    )

if ST_SUCCESS:
    create_embedding_visualization(
        sentiment_st_emb, new_corpus_st_emb, 
        "Sentence-Transformers", "sentence_transformers"
    )

# =============================================================================
# 4. TOPIC ANALYSIS
# =============================================================================
print("\n" + "="*70)
print("STEP 4: TOPIC ANALYSIS (LDA)")
print("="*70)

# Prepare texts for LDA
print("Preparing texts for topic modeling...")
all_texts = sentiment_texts + new_corpus_sample
text_labels = ['Sentiment'] * len(sentiment_texts) + ['New Corpus'] * len(new_corpus_sample)

# Vectorize with CountVectorizer
print("Vectorizing texts...")
vectorizer = CountVectorizer(
    max_features=5000,
    min_df=5,
    max_df=0.95,
    token_pattern=r'[\u0600-\u06FF]+',  # Arabic characters only
)

try:
    doc_term_matrix = vectorizer.fit_transform(all_texts)
    feature_names = vectorizer.get_feature_names_out()
    print(f"  Document-term matrix shape: {doc_term_matrix.shape}")
    
    # Fit LDA
    n_topics = 10
    print(f"  Fitting LDA with {n_topics} topics...")
    lda = LatentDirichletAllocation(
        n_components=n_topics,
        random_state=RANDOM_SEED,
        max_iter=20,
        learning_method='online'
    )
    doc_topics = lda.fit_transform(doc_term_matrix)
    
    # Get top words for each topic
    def get_top_words(model, feature_names, n_top_words=10):
        topics = {}
        for topic_idx, topic in enumerate(model.components_):
            top_indices = topic.argsort()[:-n_top_words-1:-1]
            top_words = [feature_names[i] for i in top_indices]
            topics[f"Topic {topic_idx}"] = top_words
        return topics
    
    topic_words = get_top_words(lda, feature_names)
    
    print("\nTop words per topic:")
    for topic, words in topic_words.items():
        print(f"  {topic}: {', '.join(words[:5])}")
    
    # Calculate topic distribution per dataset
    sentiment_topics = doc_topics[:len(sentiment_texts)].mean(axis=0)
    new_corpus_topics = doc_topics[len(sentiment_texts):].mean(axis=0)
    
    print(f"\nTopic distribution comparison:")
    for i in range(n_topics):
        print(f"  Topic {i}: Sentiment={sentiment_topics[i]:.3f}, New Corpus={new_corpus_topics[i]:.3f}")
    
    # Save topic info
    topic_stats = {
        "n_topics": n_topics,
        "topic_words": topic_words,
        "sentiment_distribution": sentiment_topics.tolist(),
        "new_corpus_distribution": new_corpus_topics.tolist()
    }
    with open(OUTPUT_DIR / "topic_stats.json", 'w', encoding='utf-8') as f:
        json.dump(topic_stats, f, indent=2, ensure_ascii=False)
    
    # --- Visualization: Topic Distribution Comparison ---
    fig, ax = plt.subplots(figsize=(14, 6))
    
    x = np.arange(n_topics)
    width = 0.35
    
    bars1 = ax.bar(x - width/2, sentiment_topics, width, label='Sentiment (2013-2015)', color='#3498db', edgecolor='black')
    bars2 = ax.bar(x + width/2, new_corpus_topics, width, label='New Corpus (2023-2025)', color='#e74c3c', edgecolor='black')
    
    ax.set_xlabel('Topic', fontsize=12)
    ax.set_ylabel('Average Topic Proportion', fontsize=12)
    ax.set_title('Topic Distribution Comparison Between Datasets', fontsize=14, fontweight='bold')
    ax.set_xticks(x)
    ax.set_xticklabels([f'Topic {i}' for i in range(n_topics)], rotation=45, ha='right')
    ax.legend()
    ax.grid(axis='y', alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "topic_distribution.png", dpi=150, bbox_inches='tight')
    plt.close()
    print(f"\n  Saved: topic_distribution.png")
    
    # --- Heatmap of topic distributions ---
    fig, ax = plt.subplots(figsize=(12, 4))
    
    topic_matrix = np.vstack([sentiment_topics, new_corpus_topics])
    
    sns.heatmap(
        topic_matrix,
        annot=True,
        fmt='.3f',
        cmap='YlOrRd',
        xticklabels=[f'Topic {i}' for i in range(n_topics)],
        yticklabels=['Sentiment\n(2013-2015)', 'New Corpus\n(2023-2025)'],
        ax=ax
    )
    ax.set_title('Topic Distribution Heatmap', fontsize=14, fontweight='bold')
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "topic_heatmap.png", dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  Saved: topic_heatmap.png")
    
    # Calculate topic distribution distance (Jensen-Shannon divergence)
    from scipy.spatial.distance import jensenshannon
    js_divergence = jensenshannon(sentiment_topics, new_corpus_topics)
    print(f"\n  Jensen-Shannon Divergence (topic distributions): {js_divergence:.4f}")
    print(f"  (0 = identical distributions, 1 = completely different)")
    
    topic_stats['jensen_shannon_divergence'] = float(js_divergence)
    with open(OUTPUT_DIR / "topic_stats.json", 'w', encoding='utf-8') as f:
        json.dump(topic_stats, f, indent=2, ensure_ascii=False)
    
    LDA_SUCCESS = True
    
except Exception as e:
    print(f"  Error in topic modeling: {e}")
    LDA_SUCCESS = False

# =============================================================================
# 5. SUMMARY REPORT
# =============================================================================
print("\n" + "="*70)
print("STEP 5: GENERATING SUMMARY REPORT")
print("="*70)

summary = {
    "analysis_date": "2026-01-18",
    "datasets": {
        "sentiment": {
            "name": "Sudanese Sentiment Dataset",
            "period": "2013-2015",
            "domain": "Telecom customer reviews",
            "samples": len(sentiment_texts)
        },
        "new_corpus": {
            "name": "Telegram Corpus",
            "period": "2023-2025",
            "domain": "War-period social media",
            "samples": len(new_corpus_sample)
        }
    },
    "vocabulary_analysis": vocab_stats,
    "embedding_analysis": embedding_metrics,
    "topic_analysis": topic_stats if LDA_SUCCESS else None,
    "conclusions": []
}

# Add conclusions based on results
if jaccard_similarity < 0.3:
    summary["conclusions"].append(f"LOW vocabulary overlap ({jaccard_similarity*100:.1f}%) confirms domain mismatch")
else:
    summary["conclusions"].append(f"Moderate vocabulary overlap ({jaccard_similarity*100:.1f}%)")

if SUDABERT_SUCCESS and embedding_metrics.get('sudabert', {}).get('centroid_similarity', 1) < 0.7:
    summary["conclusions"].append(f"LOW embedding similarity in SudaBERT space ({embedding_metrics['sudabert']['centroid_similarity']:.2f}) - datasets occupy different regions")

if LDA_SUCCESS and topic_stats.get('jensen_shannon_divergence', 0) > 0.3:
    summary["conclusions"].append(f"HIGH topic divergence (JS={topic_stats['jensen_shannon_divergence']:.2f}) - different content themes")

with open(OUTPUT_DIR / "summary_report.json", 'w', encoding='utf-8') as f:
    json.dump(summary, f, indent=2, ensure_ascii=False)

# Print final summary
print("\n" + "="*70)
print("FINAL SUMMARY")
print("="*70)
print(f"\n1. VOCABULARY ANALYSIS:")
print(f"   - Jaccard Similarity: {jaccard_similarity*100:.2f}%")
print(f"   - Sentiment vocab coverage: {sentiment_coverage*100:.2f}%")

if SUDABERT_SUCCESS:
    print(f"\n2. SUDABERT EMBEDDING ANALYSIS:")
    print(f"   - Centroid Similarity: {embedding_metrics['sudabert']['centroid_similarity']:.4f}")
    print(f"   - Avg Pairwise Similarity: {embedding_metrics['sudabert']['avg_pairwise_similarity']:.4f}")

if ST_SUCCESS:
    print(f"\n3. SENTENCE-TRANSFORMERS EMBEDDING ANALYSIS:")
    print(f"   - Centroid Similarity: {embedding_metrics['sentence_transformers']['centroid_similarity']:.4f}")
    print(f"   - Avg Pairwise Similarity: {embedding_metrics['sentence_transformers']['avg_pairwise_similarity']:.4f}")

if LDA_SUCCESS:
    print(f"\n4. TOPIC ANALYSIS:")
    print(f"   - Jensen-Shannon Divergence: {topic_stats['jensen_shannon_divergence']:.4f}")

print(f"\nAll results saved to: {OUTPUT_DIR}")
print("\nFiles generated:")
for f in OUTPUT_DIR.glob("*"):
    print(f"  - {f.name}")

print("\n" + "="*70)
print("ANALYSIS COMPLETE")
print("="*70)
