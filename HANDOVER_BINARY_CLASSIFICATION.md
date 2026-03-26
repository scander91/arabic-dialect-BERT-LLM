# Binary Classification Experiment Handover

## Date: January 23, 2026

## Project Location
- Server: apl13.maas
- Path: ~/sudanese_dialect_project

## Completed Experiments

### 1. Dataset Creation
- Location: `data/splits/Binary-Classification-Balanced/`
- QADI-Binary: Train 115,396 (50/50), Test 5,236 (50/50)
- NADI-Binary: Train 8,360 (50/50), Test 320 (50/50)
- SD source: 70% old corpus + 30% new corpus

### 2. BERT Training (Complete)
- Script: `scripts/binary_classification/02_train_bert_binary.py`
- Results: `results/binary_classification/QADI-Binary/` and `NADI-Binary/`
- Models: marbert, marbertv2, camelbert-da, arabert, sudabert, sudabert-v2

**QADI Results:**
| Model | Accuracy | F1 Macro | F1 SD |
|-------|----------|----------|-------|
| MARBERTv2 | 95.21% | 95.21% | 95.20% |
| CAMeLBERT-DA | 94.67% | 94.67% | 94.73% |
| AraBERT | 94.52% | 94.52% | 94.50% |
| MARBERT | 94.40% | 94.40% | 94.43% |
| SudaBERT | 93.33% | 93.33% | 93.47% |
| SudaBERT-v2 | 92.74% | 92.74% | 92.95% |

**NADI Results:**
| Model | Accuracy | F1 Macro | F1 SD |
|-------|----------|----------|-------|
| MARBERT | 90.31% | 90.31% | 90.28% |
| MARBERTv2 | 90.00% | 89.99% | 89.74% |
| AraBERT | 89.69% | 89.69% | 89.78% |
| CAMeLBERT-DA | 88.75% | 88.75% | 88.89% |
| SudaBERT-v2 | 88.44% | 88.43% | 88.62% |
| SudaBERT | 87.19% | 87.16% | 87.76% |

### 3. LLM Evaluation (Complete)
- Script: `scripts/binary_classification/03_eval_llm_binary.py`
- Results: `results/binary_classification/QADI-Binary-LLM/` and `NADI-Binary-LLM/`
- Models: qwen2.5-7b, mistral-7b, acegpt-7b
- Note: AceGPT requires `PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION=python`

**QADI LLM Results:**
| Model | Method | F1 Macro | F1 SD |
|-------|--------|----------|-------|
| AceGPT-7B | few-shot | 51.32% | 43.15% |
| Qwen2.5-7B | zero-shot | 41.83% | 21.53% |
| Mistral-7B | few-shot | 41.84% | 37.44% |

**NADI LLM Results:**
| Model | Method | F1 Macro | F1 SD |
|-------|--------|----------|-------|
| Mistral-7B | few-shot | 47.74% | 29.13% |
| Qwen2.5-7B | both | 40.67% | 16.75% |
| AceGPT-7B | few-shot | 37.64% | 9.20% |

## Key Finding
**BERT >> LLM for binary Sudanese dialect classification**
- BERT best: 95.21% F1 (MARBERTv2 on QADI)
- LLM best: 51.32% F1 (AceGPT few-shot on QADI)
- Gap: +43.89%

## Next Steps (Not Done)
1. Cross-corpus evaluation (Train QADI → Test NADI, vice versa)
2. Update PowerPoint with binary classification results
3. Statistical significance tests
4. Paper writing

## Scripts Location
- `scripts/binary_classification/01_create_binary_datasets_v2.py`
- `scripts/binary_classification/02_train_bert_binary.py`
- `scripts/binary_classification/03_eval_llm_binary.py`
- `scripts/binary_classification/run_all_experiments.sh`

## Logs
- `logs/bert_qadi_balanced_all.log`
- `logs/bert_nadi_balanced_all.log`
- `logs/llm_qadi_balanced.log`
- `logs/llm_nadi_balanced.log`
- `logs/llm_qadi_acegpt.log`
- `logs/llm_nadi_acegpt.log`
