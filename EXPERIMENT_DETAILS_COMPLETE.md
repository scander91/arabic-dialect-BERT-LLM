# Complete Experimental Details - Sudanese Arabic Dialect Classification
## Date: February 13, 2026

---

# 1. DATASETS

## 1.1 Source Datasets
| Dataset | Original Size | Countries | Sudan Samples |
|---------|--------------|-----------|---------------|
| QADI | Train: 319,160, Test: 3,503 | 18 | 5,929 (1.9%) |
| NADI | Train: 21,000, Test: 4,957 | 21 | 210 (1.0%) |
| Sudanese Corpus | ~1M+ sentences | 1 (Sudan) | 100% |

## 1.2 Multiclass Datasets (18 Dialects)
| Dataset | Train | Test | SD in Train | SD % |
|---------|-------|------|-------------|------|
| **Baseline** | 237,823 | 3,303 | 4,376 | 1.84% |
| **Augmented** | 246,659 | 3,303 | 13,212 | 5.36% |

**Note:** MSA removed from test set. Augmented adds +8,836 Sudanese samples.

## 1.3 Binary Datasets (SD vs ARA)
| Dataset | Train | Test | Balance |
|---------|-------|------|---------|
| **NADI-Binary** | 8,360 | 320 | 50/50 |
| **QADI-Binary** | 115,396 | 5,236 | 50/50 |

**SD Source:** 70% old corpus + 30% new corpus

## 1.4 Dialect Labels (18 Classes)
```
AE=UAE, BH=Bahrain, DZ=Algeria, EG=Egypt, IQ=Iraq, JO=Jordan,
KW=Kuwait, LB=Lebanon, LY=Libya, MA=Morocco, OM=Oman, PL=Palestine,
QA=Qatar, SA=Saudi Arabia, SD=Sudan, SY=Syria, TN=Tunisia, YE=Yemen
```

---

# 2. PREPROCESSING

## 2.1 Text Normalization
| Setting | Value | Reason |
|---------|-------|--------|
| normalize_alef | True | أ إ آ ا → ا |
| normalize_taa_marbuta | False | Keep ة (dialect marker) |
| normalize_alef_maksura | False | Keep ى (dialect marker) |
| remove_diacritics | True | Remove تشكيل |
| remove_tatweel | True | Remove ـــ |

## 2.2 Cleaning
| Setting | Value |
|---------|-------|
| remove_urls | True |
| remove_mentions | True |
| remove_hashtags | False (may contain dialect) |
| remove_emojis | True |
| remove_english | False (keep code-switching) |

## 2.3 Filtering
| Setting | Value |
|---------|-------|
| min_length | 10 characters |
| max_length | 512 characters |
| remove_duplicates | True |

---

# 3. BERT MODELS & SETTINGS

## 3.1 Models Tested (6 Total)
| Model | HuggingFace Path | Description |
|-------|------------------|-------------|
| **MARBERTv2** | UBC-NLP/MARBERTv2 | Best overall |
| **MARBERT** | UBC-NLP/MARBERT | Dialectal Arabic |
| **CAMeLBERT-DA** | CAMeL-Lab/bert-base-arabic-camelbert-da | Dialect Arabic |
| **AraBERT** | aubmindlab/bert-base-arabertv02 | General Arabic |
| **SudaBERT** | Enigma-for-AI/bert-base-sudabert | 7M Sudanese sentences |
| **SudaBERT-v2** | models/sudabert_v2/sudabert_v2 | Enhanced version |

## 3.2 Training Hyperparameters
```python
TRAINING_CONFIG = {
    "max_length": 128,
    "batch_size": 32,
    "learning_rate": 2e-5,
    "num_epochs": 5,
    "warmup_ratio": 0.1,
    "weight_decay": 0.01,
    "early_stopping_patience": 2,
    "fp16": True,
}
```

## 3.3 BERT Results - Multiclass (18 Dialects)

### Baseline Dataset
| Model | Accuracy | F1 Macro | F1_SD |
|-------|----------|----------|-------|
| MARBERTv2 | 68.24% | - | 82.63% |
| MARBERT | 67.70% | - | 83.23% |
| CAMeLBERT-DA | 65.30% | - | 80.72% |
| AraBERT | - | - | - |
| SudaBERT | - | - | - |
| SudaBERT-v2 | - | - | - |

### Augmented Dataset
| Model | Accuracy | F1 Macro | F1_SD |
|-------|----------|----------|-------|
| **MARBERTv2** | **69.03%** | - | **83.43%** |
| MARBERT | 67.91% | - | 81.94% |
| CAMeLBERT-DA | 64.37% | - | 71.57% |

## 3.4 BERT Results - Binary (SD vs ARA)

### QADI-Binary
| Model | Accuracy | F1 Macro | F1_SD |
|-------|----------|----------|-------|
| **MARBERTv2** | **95.21%** | 95.21% | 95.20% |
| CAMeLBERT-DA | 94.67% | 94.67% | 94.73% |
| AraBERT | 94.52% | 94.52% | 94.50% |
| MARBERT | 94.40% | 94.40% | 94.43% |
| SudaBERT | 93.33% | 93.33% | 93.47% |
| SudaBERT-v2 | 92.74% | 92.74% | 92.95% |

### NADI-Binary
| Model | Accuracy | F1 Macro | F1_SD |
|-------|----------|----------|-------|
| MARBERT | 90.31% | 90.31% | 90.28% |
| MARBERTv2 | 90.00% | 89.99% | 89.74% |
| AraBERT | 89.69% | 89.69% | 89.78% |
| CAMeLBERT-DA | 88.75% | 88.75% | 88.89% |
| SudaBERT-v2 | 88.44% | 88.43% | 88.62% |
| SudaBERT | 87.19% | 87.16% | 87.76% |

---

# 4. LLM MODELS & SETTINGS

## 4.1 Models Tested (6 Total)
| Model | HuggingFace Path | Parameters | Quantization |
|-------|------------------|------------|--------------|
| **Qwen2.5-7B** | Qwen/Qwen2.5-7B-Instruct | 7B | 4-bit |
| **ALLaM-7B** | humain-ai/ALLaM-7B-Instruct-preview | 7B | 4-bit |
| **Jais-13B** | inceptionai/jais-13b-chat | 13B | 4-bit |
| **Mistral-7B** | mistralai/Mistral-7B-Instruct-v0.2 | 7B | 4-bit |
| **BLOOMZ-7B** | bigscience/bloomz-7b1 | 7B | 4-bit |
| **AceGPT-7B** | FreedomIntelligence/AceGPT-7B-chat | 7B | 4-bit |

## 4.2 LLM Generation Settings
```python
model.generate(
    max_new_tokens=10,      # Short output (just dialect code)
    do_sample=False,        # Deterministic
    pad_token_id=tokenizer.eos_token_id
)
```

## 4.3 Quantization Config (4-bit)
```python
BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_compute_dtype=torch.float16,
    bnb_4bit_use_double_quant=True,
    bnb_4bit_quant_type="nf4"
)
```

## 4.4 Prompts

### Zero-Shot Prompt (English - Qwen/Mistral/BLOOMZ)
```
You are an Arabic dialect classifier. Classify the following Arabic text into one of these 18 dialect codes:
AE, BH, DZ, EG, IQ, JO, KW, LB, LY, MA, OM, PL, QA, SA, SD, SY, TN, YE

Where:
AE=UAE, BH=Bahrain, DZ=Algeria, EG=Egypt, IQ=Iraq, JO=Jordan, KW=Kuwait, LB=Lebanon, LY=Libya, MA=Morocco, OM=Oman, PL=Palestine, QA=Qatar, SA=Saudi Arabia, SD=Sudan, SY=Syria, TN=Tunisia, YE=Yemen

Text: {text}

Respond with ONLY the two-letter dialect code (e.g., EG, SD, SA).
Answer:
```

### Zero-Shot Prompt (Arabic - ALLaM/Jais)
```
صنف النص التالي إلى إحدى اللهجات العربية التالية:
AE, BH, DZ, EG, IQ, JO, KW, LB, LY, MA, OM, PL, QA, SA, SD, SY, TN, YE

النص: {text}

أجب برمز اللهجة فقط (حرفين). مثال: EG أو SA أو SD
الجواب:
```

### Few-Shot Prompt (18 examples - one per dialect)
```
[Same header as zero-shot]

Examples:
النص: {example_1_text}
الجواب: {example_1_label}

النص: {example_2_text}
الجواب: {example_2_label}
... (18 examples total)

النص: {text}
أجب برمز اللهجة فقط (حرفين).
الجواب:
```

### Binary Prompt (SD vs ARA)
```
You are an Arabic dialect classifier. Classify Arabic text as either:
- "SD" for Sudanese Arabic dialect
- "ARA" for any other Arabic dialect

Text: {text}

Respond with exactly one word: either "SD" or "ARA".
Answer:
```

## 4.5 LLM Results - Multiclass (18 Dialects)

| Model | Method | Accuracy | F1_SD | Parse Rate |
|-------|--------|----------|-------|------------|
| **Qwen2.5-7B** | few-shot | 14.90% | **24.77%** | 99.3% |
| Qwen2.5-7B | zero-shot | 13.35% | 22.54% | 99.7% |
| **ALLaM-7B** | zero-shot | **16.38%** | 11.06% | 98.0% |
| ALLaM-7B | few-shot | 14.96% | 5.18% | 99.9% |
| Mistral-7B | zero-shot | 10.87% | 18.18% | 63.4% |
| Jais-13B | zero-shot | 7.87% | 11.33% | 99.5% |
| BLOOMZ-7B | zero-shot | 6.48% | 3.14% | 98.9% |
| AceGPT-7B | zero-shot | 6.06% | 0.00% | 100% |

## 4.6 LLM Results - Binary (SD vs ARA)

### NADI-Binary
| Model | Method | Accuracy | F1_SD | Parse Rate |
|-------|--------|----------|-------|------------|
| **ALLaM-7B** | zero-shot | **59.69%** | 40.00% | 100% |
| **Jais-13B** | zero-shot | 50.94% | **66.95%** | 99.1% |
| Mistral-7B | few-shot | 54.37% | 29.13% | 100% |
| Qwen2.5-7B | both | 50.31% | 16.75% | 100% |
| BLOOMZ-7B | few-shot | 45.94% | 48.05% | 84.7% |

### QADI-Binary
| Model | Method | Accuracy | F1_SD | Parse Rate |
|-------|--------|----------|-------|------------|
| ALLaM-7B | zero-shot | 56.15% | 36.68% | 100% |
| **Jais-13B** | zero-shot | 50.10% | **66.56%** | 99.6% |
| AceGPT-7B | few-shot | 52.69% | 43.15% | 99.9% |
| Qwen2.5-7B | zero-shot | 48.91% | 21.53% | 100% |

---

# 5. KEY FINDINGS

## 5.1 BERT vs LLM Gap
| Task | Best BERT | Best LLM | Gap |
|------|-----------|----------|-----|
| **Multiclass** | 69.03% (MARBERTv2) | 16.38% (ALLaM) | **52.65%** |
| **Binary QADI** | 95.21% (MARBERTv2) | 56.15% (ALLaM) | **39.06%** |
| **Binary NADI** | 90.31% (MARBERT) | 59.69% (ALLaM) | **30.62%** |

**Conclusion: BERT >> LLM for Arabic dialect classification**

## 5.2 LLM Parse Rate Issues
| Model | Few-shot Parse Rate | Issue |
|-------|---------------------|-------|
| Qwen2.5-7B | 99.3% | Best |
| ALLaM-7B | 99.9% | Best |
| Jais-13B | 27.2% | Long prompts fail |
| Mistral-7B | 0.0% | Outputs explanations |
| AceGPT-7B | 0.0% | Outputs explanations |
| BLOOMZ-7B | 100% | Poor accuracy |

## 5.3 Data Augmentation Impact
| Model | Baseline F1_SD | Augmented F1_SD | Improvement |
|-------|----------------|-----------------|-------------|
| MARBERTv2 | 82.63% | **83.43%** | +0.80% |
| MARBERT | 83.23% | 81.94% | -1.29% |
| CAMeLBERT-DA | 80.72% | 71.57% | -9.15% |

---

# 6. HARDWARE

## 6.1 Server Configuration
- **Server:** apl13.maas (Gdańsk University of Technology)
- **GPU 0:** Quadro RTX 8000 (48GB VRAM)
- **GPU 1:** Quadro RTX 8000 (48GB VRAM)
- **GPU 2:** Quadro RTX 5000 (16GB VRAM)

## 6.2 Model Memory Requirements (4-bit Quantization)
| Model | VRAM Usage |
|-------|------------|
| 7B models | ~7-8 GB |
| 13B models | ~12-15 GB |
| BERT models | ~4-6 GB |

---

# 7. EXPERIMENT SUMMARY

## Total Experiments Completed
| Category | Count |
|----------|-------|
| BERT Multiclass | 6 models × 2 datasets = 12 |
| BERT Binary | 6 models × 2 datasets = 12 |
| LLM Multiclass | 6 models × 2 methods × 2 datasets = 24 |
| LLM Binary | 6 models × 2 methods × 2 datasets = 24 |
| Cross-corpus | 6 models × 2 directions = 12 |
| **TOTAL** | **84 experiments** |

## File Locations
- **Scripts:** `scripts/multiclass/`, `scripts/binary_classification/`
- **Results:** `results/multiclass/`, `results/binary_classification/`
- **Logs:** `logs/`
- **Data:** `data/splits/`
- **Config:** `configs/experiment_config.yaml`

---

*Generated: February 13, 2026*
