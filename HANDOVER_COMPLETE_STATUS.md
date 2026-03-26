# Complete Project Handover - Sudanese Arabic Dialect Classification

## Date: January 23, 2026
## Server: apl13.maas
## Path: ~/sudanese_dialect_project

---

# EXPERIMENT 1: BINARY CLASSIFICATION (SD vs ARA) ✅ COMPLETE

## Datasets Created
- Location: `data/splits/Binary-Classification-Balanced/`
- QADI-Binary: Train 115,396 (50/50), Test 5,236 (50/50)
- NADI-Binary: Train 8,360 (50/50), Test 320 (50/50)

## BERT Results (All 6 models complete)

### QADI-Binary
| Model | Accuracy | F1 Macro | F1 SD |
|-------|----------|----------|-------|
| MARBERTv2 | 95.21% | 95.21% | 95.20% |
| CAMeLBERT-DA | 94.67% | 94.67% | 94.73% |
| AraBERT | 94.52% | 94.52% | 94.50% |
| MARBERT | 94.40% | 94.40% | 94.43% |
| SudaBERT | 93.33% | 93.33% | 93.47% |
| SudaBERT-v2 | 92.74% | 92.74% | 92.95% |

### NADI-Binary
| Model | Accuracy | F1 Macro | F1 SD |
|-------|----------|----------|-------|
| MARBERT | 90.31% | 90.31% | 90.28% |
| MARBERTv2 | 90.00% | 89.99% | 89.74% |
| AraBERT | 89.69% | 89.69% | 89.78% |
| CAMeLBERT-DA | 88.75% | 88.75% | 88.89% |
| SudaBERT-v2 | 88.44% | 88.43% | 88.62% |
| SudaBERT | 87.19% | 87.16% | 87.76% |

## LLM Results (All 3 models complete)

### QADI-Binary
| Model | Method | F1 Macro | F1 SD |
|-------|--------|----------|-------|
| AceGPT-7B | few-shot | 51.32% | 43.15% |
| Qwen2.5-7B | zero-shot | 41.83% | 21.53% |
| Mistral-7B | few-shot | 41.84% | 37.44% |

### NADI-Binary
| Model | Method | F1 Macro | F1 SD |
|-------|--------|----------|-------|
| Mistral-7B | few-shot | 47.74% | 29.13% |
| Qwen2.5-7B | both | 40.67% | 16.75% |
| AceGPT-7B | few-shot | 37.64% | 9.20% |

**Note:** AceGPT requires: `PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION=python`

## Cross-corpus Evaluation ✅ COMPLETE

### QADI-trained → NADI-test
| Model | Accuracy | F1 Macro | F1 SD |
|-------|----------|----------|-------|
| AraBERT | 75.62% | 74.80% | 79.37% |
| MARBERTv2 | 75.31% | 74.25% | 79.48% |
| MARBERT | 75.31% | 74.11% | 79.69% |

### NADI-trained → QADI-test
| Model | Accuracy | F1 Macro | F1 SD |
|-------|----------|----------|-------|
| MARBERTv2 | 92.30% | 92.28% | 91.88% |
| MARBERT | 92.11% | 92.09% | 91.71% |
| AraBERT | 90.49% | 90.48% | 90.27% |

---

# EXPERIMENT 2: MULTI-CLASS CLASSIFICATION (18 dialects) ⚠️ PARTIAL

## Datasets Created
- Baseline: `data/splits/Multiclass-Baseline/` (SD=1.84%)
- Augmented: `data/splits/Multiclass-Augmented/` (SD=5.36%, +8,836 samples)
- Test: 3,303 samples (MSA removed)

## BERT Results - BASELINE (3/6 complete)

| Model | Accuracy | F1 SD | Status |
|-------|----------|-------|--------|
| MARBERTv2 | 68.24% | 82.63% | ✅ Complete |
| MARBERT | 67.70% | 83.23% | ✅ Complete |
| CAMeLBERT-DA | 65.30% | 80.72% | ✅ Complete |
| AraBERT | - | - | ❌ Not complete |
| SudaBERT | - | - | ❌ Not complete |
| SudaBERT-v2 | - | - | ❌ Not complete |

## BERT Results - AUGMENTED (3/6 complete)

| Model | Accuracy | F1 SD | Status |
|-------|----------|-------|--------|
| MARBERTv2 | 69.03% | 83.43% | ✅ Complete |
| MARBERT | 67.91% | 81.94% | ✅ Complete |
| CAMeLBERT-DA | 64.37% | 71.57% | ✅ Complete |
| AraBERT | - | - | ❌ Not complete |
| SudaBERT | - | - | ❌ Not complete |
| SudaBERT-v2 | - | - | ❌ Not complete |

## LLM Multi-class
❌ NOT STARTED

---

# KEY FINDINGS

## 1. BERT >> LLM for Binary Classification
- BERT best: 95.21% F1 (MARBERTv2)
- LLM best: 51.32% F1 (AceGPT few-shot)
- **Gap: +43.89%**

## 2. Cross-corpus Generalization
- NADI models generalize better to QADI (92.28% F1)
- QADI models drop significantly on NADI (74.80% F1)

## 3. Multi-class Preliminary Results
- Augmentation helps: MARBERTv2 improved from 82.63% to 83.43% F1_SD
- Best overall: MARBERTv2 (69.03% accuracy on 18 classes)

---

# REMAINING TASKS

## High Priority
1. Complete multi-class BERT training (3 models remaining per dataset)
```bash
   python3 scripts/multiclass/02_train_bert_multiclass.py --dataset baseline --models arabert sudabert sudabert-v2 --gpu 0
   python3 scripts/multiclass/02_train_bert_multiclass.py --dataset augmented --models arabert sudabert sudabert-v2 --gpu 1
```

2. LLM evaluation for multi-class (need to create script)

## Medium Priority
3. Statistical significance tests
4. Update PowerPoint with all results
5. Paper writing

---

# FILE LOCATIONS

## Scripts
- `scripts/binary_classification/01_create_binary_datasets_v2.py`
- `scripts/binary_classification/02_train_bert_binary.py`
- `scripts/binary_classification/03_eval_llm_binary.py`
- `scripts/binary_classification/04_cross_corpus_eval.py`
- `scripts/multiclass/01_create_multiclass_datasets.py`
- `scripts/multiclass/02_train_bert_multiclass.py`

## Results
- `results/binary_classification/QADI-Binary/`
- `results/binary_classification/NADI-Binary/`
- `results/binary_classification/QADI-Binary-LLM/`
- `results/binary_classification/NADI-Binary-LLM/`
- `results/binary_classification/cross_corpus/`
- `results/multiclass/multiclass-baseline/`
- `results/multiclass/multiclass-augmented/`

## Logs
- `logs/bert_qadi_balanced_all.log`
- `logs/bert_nadi_balanced_all.log`
- `logs/llm_qadi_balanced.log`
- `logs/llm_nadi_balanced.log`
- `logs/cross_corpus_eval.log`
- `logs/multiclass_baseline.log`
- `logs/multiclass_augmented.log`

---

# TO CONTINUE IN NEW CHAT

Reference this file:
```
Read ~/sudanese_dialect_project/HANDOVER_COMPLETE_STATUS.md
```

Then run remaining multi-class models:
```bash
nohup python3 scripts/multiclass/02_train_bert_multiclass.py --dataset baseline --models arabert sudabert sudabert-v2 --gpu 0 > logs/multiclass_baseline_remaining.log 2>&1 &
nohup python3 scripts/multiclass/02_train_bert_multiclass.py --dataset augmented --models arabert sudabert sudabert-v2 --gpu 1 > logs/multiclass_augmented_remaining.log 2>&1 &
```

