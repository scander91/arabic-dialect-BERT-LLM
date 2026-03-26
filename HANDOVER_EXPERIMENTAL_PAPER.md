# ══════════════════════════════════════════════════════════════════════════════
# COMPREHENSIVE HANDOVER: SUDANESE ARABIC DIALECT CLASSIFICATION
# For Paper Experimental Section Writing
# ══════════════════════════════════════════════════════════════════════════════
# Generated: February 2026
# Server: apl13.maas (Gdańsk University of Technology)
# Project Path: ~/sudanese_dialect_project
# ══════════════════════════════════════════════════════════════════════════════

# TABLE OF CONTENTS
# ─────────────────
# 1. PROJECT OVERVIEW
# 2. DATA SOURCES AND CORPORA
# 3. PREPROCESSING METHODOLOGY
# 4. DATASET CREATION
# 5. MODEL CONFIGURATIONS
# 6. EXPERIMENTAL RESULTS (VERIFIED)
# 7. KNOWN ISSUES AND LIMITATIONS
# 8. FILE LOCATIONS
# 9. VERIFICATION COMMANDS
# 10. INSTRUCTIONS FOR NEXT CHAT

# ══════════════════════════════════════════════════════════════════════════════
# 1. PROJECT OVERVIEW
# ══════════════════════════════════════════════════════════════════════════════

## Research Question
Comparing fine-tuned BERT models vs zero-shot/few-shot LLMs for Arabic dialect 
identification, with special focus on Sudanese dialect (SD).

## Experiments Conducted
1. Binary Classification: Sudanese (SD) vs Other Arabic (ARA)
2. Multiclass Classification: 18 Arabic dialects
3. Cross-corpus Evaluation: Generalization testing
4. Similarity Analysis: Corpus domain comparison
5. Sentiment Analysis: Preliminary BERT vs LLM comparison

## Key Finding
**BERT >> LLM by 40-50% F1 gap** for Arabic dialect classification tasks.

# ══════════════════════════════════════════════════════════════════════════════
# 2. DATA SOURCES AND CORPORA
# ══════════════════════════════════════════════════════════════════════════════

## 2.1 External Datasets (Public)

### QADI Dataset (Qatar Arabic Dialect Identification)
- Source: Public benchmark dataset
- Total Samples: ~237,695 (train) + test
- Dialects: 18 Arabic countries + MSA
- Sudanese (SD): 4,376 samples (1.84%)
- Domain: Twitter

### NADI Dataset (Nuanced Arabic Dialect Identification)
- Source: NADI Shared Task
- Total Samples: ~21,000 (train) + test
- Dialects: 21 regions
- Sudanese (SD): ~208 samples (0.99%)
- Domain: Twitter

## 2.2 Sudanese Corpus (Collected - NOT PUBLIC)

### Old Corpus (2015-2020)
Location: data/raw/Sudanese_txt_cleaned_all/

| File | Lines | Source |
|------|-------|--------|
| Sudanese_txt_cleaned_telegram_mukh.txt | 2,271,187 | Telegram |
| Sudanese_txt_cleaned_telegram_nabigh.txt | 829,830 | Telegram |
| Sudanese_txt_cleaned_telegram_yah.txt | 1,748,262 | Telegram |
| Sudanese_txt_cleaned_twitter.txt | 1,446,696 | Twitter |
| **TOTAL** | **6,295,975** | |

### New Corpus (2023-2025 War Period)
- Location: data/raw/Sudanese_new_only/sudanese_telegram_ALL_cleaned.txt
- Lines: 459,980
- Source: Telegram
- Period: Sudan war period (2023-2025)

### ⚠️ IMPORTANT: Corpus Collection Methodology
The exact collection methodology (API used, channels scraped, filtering applied)
is NOT documented in the current project files. This information should be 
obtained from the original data collector before writing the paper.

## 2.3 Sentiment Dataset
- Location: data/splits/Sudanese-Sentiment/
- Total: 5,345 samples
- Classes: NEGATIVE, OBJECTIVE, POSITIVE
- Domain: Telecom reviews (Zain, MTN, Sudani)
- Period: 2013-2015

# ══════════════════════════════════════════════════════════════════════════════
# 3. PREPROCESSING METHODOLOGY
# ══════════════════════════════════════════════════════════════════════════════

## 3.1 Configuration File
Location: configs/experiment_config.yaml

## 3.2 Preprocessing Settings (VERIFIED)

### Arabic Normalization
| Setting | Value | Reason |
|---------|-------|--------|
| normalize_alef | TRUE | أ إ آ ا → ا (standard normalization) |
| normalize_taa_marbuta | FALSE | Keep ة (dialect marker!) |
| normalize_alef_maksura | FALSE | Keep ى (dialect marker!) |
| remove_diacritics | TRUE | Remove تشكيل (harakat) |
| remove_tatweel | TRUE | Remove ـــ (elongation character) |

### Text Cleaning
| Setting | Value | Reason |
|---------|-------|--------|
| remove_urls | TRUE | Clean social media noise |
| remove_mentions | TRUE | Remove @username |
| remove_hashtags | FALSE | Keep (may contain dialect info) |
| remove_emojis | TRUE | Remove emoji characters |
| remove_english | FALSE | Keep code-switching |

### Filtering
| Setting | Value |
|---------|-------|
| min_length | 10 characters |
| max_length | 512 characters |
| remove_duplicates | TRUE |

## 3.3 Implementation Code
Location: scripts/01_data_preparation.py

Key Design Decision (from code comment):
> "IMPORTANT: We are careful NOT to over-normalize, as this can remove
> dialect-specific features that are crucial for classification."

## 3.4 Regex Patterns Used
```python
url_pattern = re.compile(r'https?://\S+|www\.\S+')
mention_pattern = re.compile(r'@[\w\u0600-\u06FF]+')
hashtag_pattern = re.compile(r'#[\w\u0600-\u06FF]+')
diacritics_pattern = re.compile(r'[\u064B-\u0652\u0670]')
tatweel_pattern = re.compile(r'\u0640+')
```

# ══════════════════════════════════════════════════════════════════════════════
# 4. DATASET CREATION
# ══════════════════════════════════════════════════════════════════════════════

## 4.1 Multiclass Datasets (18 Dialects)

### Dialect Labels
AE=UAE, BH=Bahrain, DZ=Algeria, EG=Egypt, IQ=Iraq, JO=Jordan, 
KW=Kuwait, LB=Lebanon, LY=Libya, MA=Morocco, OM=Oman, PL=Palestine, 
QA=Qatar, SA=Saudi Arabia, SD=Sudan, SY=Syria, TN=Tunisia, YE=Yemen

Note: MSA (Modern Standard Arabic) was REMOVED from test set.

### Baseline Dataset
Location: data/splits/Multiclass-Baseline/
| Split | Samples |
|-------|---------|
| Train | 237,823 |
| Val | 31,710 |
| Test | 3,303 |
| SD % in Train | 1.84% |

### Augmented Dataset (with extra Sudanese samples)
Location: data/splits/Multiclass-Augmented/
| Split | Samples |
|-------|---------|
| Train | 246,659 |
| Val | 31,710 |
| Test | 3,303 |
| SD % in Train | 5.36% |
| Added SD Samples | +8,836 (from Sudanese corpus) |

## 4.2 Binary Datasets (SD vs ARA)

### QADI-Binary
Location: data/splits/Binary-Classification-Balanced/QADI-Binary_*.json
| Split | Total | SD | ARA | Balance |
|-------|-------|-----|-----|---------|
| Train | 115,396 | 57,698 | 57,698 | 50/50 |
| Test | 5,236 | 2,618 | 2,618 | 50/50 |

### NADI-Binary
Location: data/splits/Binary-Classification-Balanced/NADI-Binary_*.json
| Split | Total | SD | ARA | Balance |
|-------|-------|-----|-----|---------|
| Train | 8,360 | 4,180 | 4,180 | 50/50 |
| Test | 320 | 160 | 160 | 50/50 |

### SD Source for Binary Datasets
- 70% from Old Corpus (2015-2020)
- 30% from New Corpus (2023-2025)

# ══════════════════════════════════════════════════════════════════════════════
# 5. MODEL CONFIGURATIONS
# ══════════════════════════════════════════════════════════════════════════════

## 5.1 BERT Models Tested (6 Models)

| Model | HuggingFace ID | Parameters | Type |
|-------|----------------|------------|------|
| MARBERT | UBC-NLP/MARBERT | 163M | Arabic Twitter |
| MARBERTv2 | UBC-NLP/MARBERTv2 | 163M | Arabic Twitter v2 |
| CAMeLBERT-DA | CAMeL-Lab/bert-base-arabic-camelbert-da | 110M | Dialectal Arabic |
| AraBERT | aubmindlab/bert-base-arabertv02 | 135M | General Arabic |
| SudaBERT | Enigma-for-AI/bert-base-sudabert | 110M | Sudanese (old corpus) |
| SudaBERT-v2 | models/sudabert_v2/sudabert_v2 | 110M | Sudanese (new corpus) |

## 5.2 BERT Training Configuration (VERIFIED)
Location: configs/experiment_config.yaml
```yaml
max_length: 128
batch_size: 32
learning_rate: 2e-5
num_epochs: 5
warmup_ratio: 0.1
weight_decay: 0.01
early_stopping_patience: 2
fp16: true
```

## 5.3 LLM Models Tested (6 Models)

| Model | HuggingFace ID | Parameters | Type |
|-------|----------------|------------|------|
| Qwen2.5-7B | Qwen/Qwen2.5-7B-Instruct | 7B | Multilingual |
| Mistral-7B | mistralai/Mistral-7B-Instruct-v0.2 | 7B | General |
| AceGPT-7B | FreedomIntelligence/AceGPT-7B-chat | 7B | Arabic-adapted |
| BLOOMZ-7B | bigscience/bloomz-7b1 | 7B | Multilingual |
| Jais-13B | core42/jais-13b-chat | 13B | Arabic-native |
| ALLaM-7B | humain-ai/ALLaM-7B-Instruct-preview | 7B | Arabic (Saudi) |

## 5.4 LLM Configuration (VERIFIED)

### Quantization (4-bit)
```python
BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_compute_dtype=torch.float16,
    bnb_4bit_use_double_quant=True,
    bnb_4bit_quant_type="nf4"
)
```

### Generation Settings
```python
model.generate(
    max_new_tokens=10,
    do_sample=False,
    pad_token_id=tokenizer.eos_token_id
)
```

## 5.5 LLM Prompts Used

### Zero-Shot Prompt (English - Qwen/Mistral/BLOOMZ)
```
You are an Arabic dialect classifier. Classify the following Arabic text 
into one of these 18 dialect codes:
AE, BH, DZ, EG, IQ, JO, KW, LB, LY, MA, OM, PL, QA, SA, SD, SY, TN, YE

Where: AE=UAE, BH=Bahrain, DZ=Algeria, EG=Egypt, IQ=Iraq, JO=Jordan, 
KW=Kuwait, LB=Lebanon, LY=Libya, MA=Morocco, OM=Oman, PL=Palestine, 
QA=Qatar, SA=Saudi Arabia, SD=Sudan, SY=Syria, TN=Tunisia, YE=Yemen

Text: {text}

Respond with ONLY the two-letter dialect code (e.g., EG, SD, SA).
Answer:
```

### Zero-Shot Prompt (Arabic - Jais/ALLaM)
```
صنف النص التالي إلى إحدى اللهجات العربية التالية:
AE, BH, DZ, EG, IQ, JO, KW, LB, LY, MA, OM, PL, QA, SA, SD, SY, TN, YE

النص: {text}

أجب برمز اللهجة فقط (حرفين). مثال: EG أو SA أو SD
الجواب:
```

### Few-Shot Prompt
Same header + 18 examples (one per dialect) + query text
For binary: 6 examples (3 SD, 3 ARA)

# ══════════════════════════════════════════════════════════════════════════════
# 6. EXPERIMENTAL RESULTS (VERIFIED FROM JSON FILES)
# ══════════════════════════════════════════════════════════════════════════════

## 6.1 BERT Multiclass Results (18 Dialects)

### Baseline Dataset (Train: 237,823, Test: 3,303)
| Model | Accuracy | F1_SD | Rank (F1_SD) |
|-------|----------|-------|--------------|
| MARBERT | 67.70% | **83.23%** | 🥇 1 |
| MARBERTv2 | 68.24% | 82.63% | 2 |
| SudaBERT-v2 | 63.67% | 81.61% | 3 |
| CAMeLBERT-DA | 65.30% | 80.72% | 4 |
| SudaBERT | 64.18% | 80.23% | 5 |
| AraBERT | 61.07% | 75.69% | 6 |

### Augmented Dataset (Train: 246,659, Test: 3,303, +8,836 SD)
| Model | Accuracy | F1_SD | Δ vs Baseline |
|-------|----------|-------|---------------|
| MARBERTv2 | **69.03%** | **83.43%** | +0.80% 🔺 |
| MARBERT | 67.91% | 81.94% | -1.29% 🔻 |
| SudaBERT | 61.94% | 79.27% | -0.96% 🔻 |
| SudaBERT-v2 | 61.19% | 77.69% | -3.92% 🔻 |
| AraBERT | 62.13% | 74.59% | -1.10% 🔻 |
| CAMeLBERT-DA | 64.37% | 71.57% | **-9.15%** 🔻🔻 |

**Key Finding:** Augmentation helped MARBERTv2 but HURT most other models, 
especially CAMeLBERT-DA (-9.15%).

## 6.2 BERT Binary Results (SD vs ARA)

### QADI-Binary (Train: 115,396, Test: 5,236)
| Model | Accuracy | F1_SD | F1_ARA |
|-------|----------|-------|--------|
| MARBERTv2 | **95.21%** | **95.20%** | 95.22% |
| CAMeLBERT-DA | 94.67% | 94.73% | 94.62% |
| AraBERT | 94.52% | 94.50% | 94.54% |
| MARBERT | 94.40% | 94.43% | 94.37% |
| SudaBERT | 93.33% | 93.47% | 93.20% |
| SudaBERT-v2 | 92.74% | 92.95% | 92.54% |

### NADI-Binary (Train: 8,360, Test: 320)
| Model | Accuracy | F1_SD | F1_ARA |
|-------|----------|-------|--------|
| MARBERT | **90.31%** | **90.28%** | 90.34% |
| MARBERTv2 | 90.00% | 89.74% | 90.24% |
| AraBERT | 89.69% | 89.78% | 89.60% |
| CAMeLBERT-DA | 88.75% | 88.89% | 88.61% |
| SudaBERT-v2 | 88.44% | 88.62% | 88.25% |
| SudaBERT | 87.19% | 87.76% | 86.57% |

## 6.3 LLM Multiclass Results (18 Dialects)

### Zero-Shot Results (Baseline Dataset)
| Model | Accuracy | F1_SD | Parse Rate | Notes |
|-------|----------|-------|------------|-------|
| ALLaM-7B | **16.38%** | 11.06% | 98.0% | Highest accuracy |
| Qwen2.5-7B | 13.35% | **22.54%** | 99.7% | Highest F1_SD |
| Mistral-7B | 10.87% | 18.18% | 63.4% | Poor parse rate |
| Jais-13B | 7.87% | 11.33% | 99.5% | Arabic-native |
| BLOOMZ-7B | 6.48% | 3.14% | 98.9% | |
| AceGPT-7B | 6.06% | 0.00% | 100% | Predicts only SA |

### Few-Shot Results (18 examples)
| Model | Accuracy | F1_SD | Parse Rate | Notes |
|-------|----------|-------|------------|-------|
| Qwen2.5-7B | **14.93%** | **23.96%** | 99.1% | Best overall |
| Jais-13B | 6.75% | 0.00% | **27.2%** | ⚠️ FAILED |
| Mistral-7B | 6.06% | 0.00% | **0.0%** | ⚠️ FAILED |
| AceGPT-7B | 6.06% | 0.00% | **0.0%** | ⚠️ FAILED |

**⚠️ CRITICAL ISSUE:** Few-shot with long prompts causes many models to fail 
(output explanations instead of codes).

## 6.4 LLM Binary Results (SD vs ARA)

### QADI-Binary (Test: 5,236)
| Model | Method | Accuracy | F1_SD | Parse Rate |
|-------|--------|----------|-------|------------|
| Jais-13B | zero-shot | 50.10% | **66.56%** | 99.5% |
| ALLaM-7B | zero-shot | 56.15% | 36.68% | **100%** |
| ALLaM-7B | few-shot | 55.33% | 38.59% | **100%** |
| AceGPT-7B | few-shot | 52.69% | 43.15% | 99.9% |
| Qwen2.5-7B | zero-shot | 48.91% | 21.53% | 99.7% |
| BLOOMZ-7B | zero-shot | 52.60% | 17.16% | 98.9% |

### NADI-Binary (Test: 320)
| Model | Method | Accuracy | F1_SD | Parse Rate |
|-------|--------|----------|-------|------------|
| Jais-13B | zero-shot | 50.94% | **66.95%** | 99.1% |
| ALLaM-7B | zero-shot | **59.69%** | 40.00% | **100%** |
| BLOOMZ-7B | few-shot | 45.94% | 48.05% | 84.7% |
| Mistral-7B | few-shot | 54.38% | 29.13% | 91.6% |
| Qwen2.5-7B | zero-shot | 50.31% | 16.75% | 99.7% |

## 6.5 Cross-Corpus Evaluation

### QADI-trained → NADI-test
| Model | Accuracy | F1_SD | F1_ARA |
|-------|----------|-------|--------|
| AraBERT | **75.62%** | **79.37%** | 70.23% |
| MARBERTv2 | 75.31% | 79.48% | 69.02% |
| MARBERT | 75.31% | 79.69% | 68.53% |
| SudaBERT-v2 | 75.31% | 79.69% | 68.53% |
| CAMeLBERT-DA | 75.31% | 79.69% | 68.53% |
| SudaBERT | 75.00% | 79.49% | 68.00% |

### NADI-trained → QADI-test
| Model | Accuracy | F1_SD | F1_ARA |
|-------|----------|-------|--------|
| MARBERTv2 | **92.30%** | **91.88%** | 92.69% |
| MARBERT | 92.11% | 91.71% | 92.48% |
| SudaBERT-v2 | 90.43% | 90.31% | 90.55% |
| AraBERT | 90.49% | 90.27% | 90.70% |
| CAMeLBERT-DA | 90.07% | 89.94% | 90.20% |
| SudaBERT | 89.86% | 89.87% | 89.85% |

**Key Finding:** NADI models generalize better to QADI (92.30%) than 
QADI models to NADI (75.62%). This suggests NADI training data is 
more representative despite being smaller.

## 6.6 Similarity Analysis Results

### Vocabulary Statistics
| Corpus | Unique Words |
|--------|--------------|
| Sentiment Data | 13,189 |
| New Corpus (war) | 19,437 |
| Old Corpus | 23,409 |

### Jaccard Similarity (Vocabulary Overlap)
| Comparison | Jaccard |
|------------|---------|
| Sentiment vs Old Corpus | 10.58% |
| Sentiment vs New Corpus | 9.76% |
| Old vs New Corpus | 16.84% |

### Embedding Similarity (Cosine)
| Comparison | Cosine Similarity |
|------------|-------------------|
| Sentiment vs Old Corpus | 0.7785 |
| Sentiment vs New Corpus | 0.6843 |
| Old vs New Corpus | 0.7562 |

**Key Finding:** New corpus (war period) has LOWER similarity to sentiment 
data (0.6843) than old corpus (0.7785). This explains why SudaBERT-v2 
didn't improve on sentiment tasks.

## 6.7 Sentiment Analysis Results (Preliminary)

### BERT Models on Sentiment (3-class: NEG/OBJ/POS)
| Model | Accuracy | Macro F1 | F1_NEG | F1_OBJ | F1_POS |
|-------|----------|----------|--------|--------|--------|
| MARBERT | **75.68%** | **64.21%** | 85.77% | 43.96% | 62.89% |
| MARBERTv2 | 75.02% | 63.98% | 84.93% | 42.20% | 64.80% |

### LLM on Sentiment (from earlier experiments)
| Model | Method | Accuracy | Macro F1 |
|-------|--------|----------|----------|
| Qwen2.5-7B | few-shot | 62.58% | 51.06% |
| Qwen2.5-7B | zero-shot | 61.93% | 50.81% |

## 6.8 Summary: BERT vs LLM Gap

| Task | Best BERT | Best LLM | Gap |
|------|-----------|----------|-----|
| Multiclass (Acc) | 69.03% (MARBERTv2) | 16.38% (ALLaM) | **52.65%** |
| Multiclass (F1_SD) | 83.43% (MARBERTv2) | 23.96% (Qwen) | **59.47%** |
| Binary QADI (F1_SD) | 95.20% (MARBERTv2) | 66.56% (Jais) | **28.64%** |
| Binary NADI (F1_SD) | 90.28% (MARBERT) | 66.95% (Jais) | **23.33%** |

# ══════════════════════════════════════════════════════════════════════════════
# 7. KNOWN ISSUES AND LIMITATIONS
# ══════════════════════════════════════════════════════════════════════════════

## 7.1 LLM Parse Rate Issues

Several LLMs failed to follow instructions with few-shot prompts:

| Model | Task | Parse Rate | Issue |
|-------|------|------------|-------|
| Jais-13B | Multiclass few-shot | 27.2% | Outputs explanations |
| Mistral-7B | Multiclass few-shot | 0.0% | Complete failure |
| AceGPT-7B | Multiclass few-shot | 0.0% | Complete failure |

**Cause:** Long prompts (18 examples) overwhelm the models' instruction-following.

**Mitigation:** For failed parse, default prediction was assigned (EG for 
multiclass, varies for binary).

## 7.2 AceGPT Special Requirement
```bash
PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION=python python script.py
```
Required for AceGPT model loading.

## 7.3 Data Augmentation Negative Effect

Augmentation HURT performance for some models:
- CAMeLBERT-DA: -9.15% F1_SD
- SudaBERT-v2: -3.92% F1_SD

Possible cause: Domain mismatch between Sudanese corpus and test data.

## 7.4 SudaBERT-v2 Underperformance

SudaBERT-v2 (trained on war-period data) often performed WORSE than 
SudaBERT (trained on older data):
- Similarity analysis shows new corpus has only 9.76% vocabulary overlap 
  with sentiment data
- Domain shift: War news ≠ Telecom reviews ≠ Social media dialects

## 7.5 Missing Documentation
- Sudanese corpus collection methodology not documented
- Channel/account sources for Telegram data unknown
- Filtering criteria for raw data unclear

# ══════════════════════════════════════════════════════════════════════════════
# 8. FILE LOCATIONS
# ══════════════════════════════════════════════════════════════════════════════

## 8.1 Data Files
```
data/raw/
├── QADI/                           # Original QADI dataset
├── NADI/                           # Original NADI dataset
├── Sudanese_txt_cleaned_all/       # Old Sudanese corpus (6.3M lines)
└── Sudanese_new_only/              # New Sudanese corpus (460K lines)

data/splits/
├── Multiclass-Baseline/            # 18-dialect baseline
├── Multiclass-Augmented/           # 18-dialect + extra SD
├── Binary-Classification-Balanced/ # SD vs ARA datasets
└── Sudanese-Sentiment/             # 3-class sentiment
```

## 8.2 Results Files
```
results/
├── multiclass/
│   ├── multiclass-baseline/        # BERT results (6 models)
│   ├── multiclass-augmented/       # BERT results (6 models)
│   ├── multiclass-baseline-LLM/    # LLM results (6 models × 2 methods)
│   └── multiclass-augmented-LLM/   # LLM results
├── binary_classification/
│   ├── QADI-Binary/                # BERT results
│   ├── NADI-Binary/                # BERT results
│   ├── QADI-Binary-LLM/            # LLM results
│   ├── NADI-Binary-LLM/            # LLM results
│   └── cross_corpus/               # Cross-corpus evaluation
├── similarity_analysis/            # Corpus comparison
└── sentiment_bert_llm_comparison/  # Sentiment experiments
```

## 8.3 Scripts
```
scripts/
├── 01_data_preparation.py                    # Preprocessing
├── multiclass/
│   ├── 01_create_multiclass_datasets.py
│   ├── 02_train_bert_multiclass.py
│   ├── 03_eval_llm_multiclass.py
│   └── 04_eval_allam_multiclass.py
├── binary_classification/
│   ├── 01_create_binary_datasets_v2.py
│   ├── 02_train_bert_binary.py
│   ├── 03_eval_llm_binary.py
│   └── 04_cross_corpus_eval.py
└── bert_llm_experiments/
    ├── 01_bert_sentiment.py
    └── 02_llm_sentiment.py
```

## 8.4 Configuration
```
configs/experiment_config.yaml      # All experiment settings
```

## 8.5 Logs
```
logs/
├── multiclass_baseline.log
├── multiclass_augmented.log
├── bert_qadi_balanced_all.log
├── bert_nadi_balanced_all.log
├── llm_qadi_balanced.log
├── llm_nadi_balanced.log
├── cross_corpus_eval.log
├── allam_multiclass_baseline.log
├── allam_binary_nadi.log
└── jais_augmented_fewshot.log
```

# ══════════════════════════════════════════════════════════════════════════════
# 9. VERIFICATION COMMANDS
# ══════════════════════════════════════════════════════════════════════════════

## Verify Dataset Sizes
```bash
wc -l data/splits/Multiclass-Baseline/*.json
wc -l data/splits/Binary-Classification-Balanced/*.json
wc -l data/raw/Sudanese_txt_cleaned_all/*.txt
```

## Verify BERT Results
```bash
cat results/multiclass/multiclass-baseline/summary.json | python3 -m json.tool
cat results/binary_classification/QADI-Binary/summary.json | python3 -m json.tool
```

## Verify LLM Results
```bash
cat results/multiclass/multiclass-baseline-LLM/summary.json | python3 -m json.tool
cat results/binary_classification/QADI-Binary-LLM/summary.json | python3 -m json.tool
```

## Verify Similarity Analysis
```bash
cat results/similarity_analysis/vocabulary_stats_3way.json | python3 -m json.tool
cat results/similarity_analysis/embedding_stats_3way.json | python3 -m json.tool
```

## Check Specific Model Results
```bash
# Example: MARBERTv2 on multiclass augmented
cat results/multiclass/multiclass-augmented/marbertv2/results.json | python3 -m json.tool
```

# ══════════════════════════════════════════════════════════════════════════════
# 10. INSTRUCTIONS FOR NEXT CHAT
# ══════════════════════════════════════════════════════════════════════════════

## How to Use This Handover

1. Start new chat and paste:
```
I'm writing the experimental section for my Arabic dialect classification 
paper. Read my handover document:

Read: ~/sudanese_dialect_project/HANDOVER_EXPERIMENTAL_PAPER.md

Server: apl13.maas
Project: ~/sudanese_dialect_project

I need help with:
1. Writing the methodology section
2. Creating results tables
3. Statistical significance tests (NOT YET DONE)
4. Creating visualizations
```

2. Provide the specific task you need help with.

3. Always verify results before citing them - use the verification commands.

## What Still Needs to Be Done

### High Priority
1. **Statistical Significance Tests**
   - McNemar's test for BERT vs BERT
   - Bootstrap confidence intervals
   - Scripts NOT YET CREATED

2. **Missing Corpus Documentation**
   - Collection methodology for Sudanese corpus
   - API/tool used for scraping
   - Filtering criteria

### Medium Priority
3. **Visualizations**
   - Confusion matrices
   - Performance comparison bar charts
   - t-SNE/UMAP plots (some exist in similarity_analysis/)

4. **Paper Writing**
   - Abstract
   - Introduction
   - Related Work
   - Methodology (this handover helps)
   - Experiments
   - Results
   - Discussion
   - Conclusion

### Low Priority
5. **Additional Experiments**
   - LoRA fine-tuning of LLMs (not done)
   - More LLMs (GPT-4, Claude - requires API budget)
   - Error analysis (partial - some LIME explanations exist)

## Contact Information
- Server: apl13.maas (Gdańsk University of Technology)
- User: mohabdal
- GPU: 2× Quadro RTX 8000 (48GB each), 1× Quadro RTX 5000 (16GB)

# ══════════════════════════════════════════════════════════════════════════════
# END OF HANDOVER DOCUMENT
# ══════════════════════════════════════════════════════════════════════════════
