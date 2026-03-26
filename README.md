# Arabic Dialect Classification: BERT vs LLM Comparison

**A Comprehensive Study of Fine-tuned BERT Models vs Zero-shot/Few-shot LLMs for Sudanese Arabic Dialect Identification**

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![HuggingFace Dataset](https://img.shields.io/badge/🤗-Dataset-orange)](https://huggingface.co/datasets/YOUR_USERNAME/sudanese-arabic-corpus)

## 📋 Overview

This repository contains code and experimental results for comparing **6 BERT models** vs **6 Large Language Models (LLMs)** on Arabic dialect classification tasks, with a special focus on **Sudanese Arabic (SD)**.

### Key Finding
> **BERT models outperform LLMs by 40-60% F1 score** on Arabic dialect classification tasks, even when LLMs use few-shot learning.

## 📊 Results Summary

### Binary Classification (Sudanese vs Other Arabic)

| Model Type | Best Model | Dataset | F1_SD | 
|------------|------------|---------|-------|
| **BERT** | MARBERTv2 | QADI | **95.20%** |
| **BERT** | MARBERT | NADI | **90.28%** |
| **LLM** | Jais-13B | QADI | 66.56% |
| **LLM** | Jais-13B | NADI | 66.95% |

### Multiclass Classification (18 Arabic Dialects)

| Model Type | Best Model | Accuracy | F1_SD |
|------------|------------|----------|-------|
| **BERT** | MARBERTv2 | **69.03%** | **83.43%** |
| **LLM** | Qwen2.5-7B | 14.93% | 23.96% |

## 🗂️ Repository Structure
```
├── scripts/
│   ├── 01_data_preparation.py          # Preprocessing pipeline
│   ├── multiclass/
│   │   ├── 01_create_multiclass_datasets.py
│   │   ├── 02_train_bert_multiclass.py
│   │   ├── 03_eval_llm_multiclass.py
│   │   └── 04_eval_allam_multiclass.py
│   ├── binary_classification/
│   │   ├── 01_create_binary_datasets_v2.py
│   │   ├── 02_train_bert_binary.py
│   │   ├── 03_eval_llm_binary.py
│   │   └── 04_cross_corpus_eval.py
│   └── bert_llm_experiments/
│       ├── 01_bert_sentiment.py
│       └── 02_llm_sentiment.py
├── configs/
│   └── experiment_config.yaml           # All experiment configurations
├── results_summary/                     # JSON results (metrics only)
└── README.md
```

## 📦 Datasets

### Sudanese Arabic Corpus (New - Released with this work)
- **6.3M sentences** from Twitter and Telegram (2015-2020)
- **460K sentences** from Telegram (2023-2025, war period)
- **Available on HuggingFace**: [🤗 sudanese-arabic-corpus](https://huggingface.co/datasets/YOUR_USERNAME/sudanese-arabic-corpus)

### External Datasets Used
- **QADI**: Qatar Arabic Dialect Identification (~238K samples, 18 dialects)
- **NADI**: Nuanced Arabic Dialect Identification (~21K samples)

## 🤖 Models Evaluated

### BERT Models (Fine-tuned)
| Model | HuggingFace ID |
|-------|----------------|
| MARBERTv2 | `UBC-NLP/MARBERTv2` |
| MARBERT | `UBC-NLP/MARBERT` |
| CAMeLBERT-DA | `CAMeL-Lab/bert-base-arabic-camelbert-da` |
| AraBERT | `aubmindlab/bert-base-arabertv02` |
| SudaBERT | `Enigma-for-AI/bert-base-sudabert` |
| SudaBERT-v2 | *Released with this work* |

### LLM Models (Zero-shot & Few-shot)
| Model | HuggingFace ID | Parameters |
|-------|----------------|------------|
| Qwen2.5-7B | `Qwen/Qwen2.5-7B-Instruct` | 7B |
| Mistral-7B | `mistralai/Mistral-7B-Instruct-v0.2` | 7B |
| AceGPT-7B | `FreedomIntelligence/AceGPT-7B-chat` | 7B |
| BLOOMZ-7B | `bigscience/bloomz-7b1` | 7B |
| Jais-13B | `core42/jais-13b-chat` | 13B |
| ALLaM-7B | `humain-ai/ALLaM-7B-Instruct-preview` | 7B |

## ⚙️ Installation
```bash
# Clone repository
git clone https://github.com/YOUR_USERNAME/arabic-dialect-bert-llm.git
cd arabic-dialect-bert-llm

# Create virtual environment
python -m venv venv
source venv/bin/activate

# Install dependencies
pip install -r requirements.txt
```

## 🚀 Usage

### 1. Prepare Data
```bash
# Download Sudanese corpus from HuggingFace
from datasets import load_dataset
dataset = load_dataset("YOUR_USERNAME/sudanese-arabic-corpus")

# Create experimental datasets
python scripts/multiclass/01_create_multiclass_datasets.py
python scripts/binary_classification/01_create_binary_datasets_v2.py
```

### 2. Train BERT Models
```bash
# Multiclass (18 dialects)
python scripts/multiclass/02_train_bert_multiclass.py --dataset baseline --gpu 0

# Binary (SD vs ARA)
python scripts/binary_classification/02_train_bert_binary.py --dataset QADI --gpu 0
```

### 3. Evaluate LLMs
```bash
# Zero-shot evaluation
python scripts/multiclass/03_eval_llm_multiclass.py --models qwen2.5-7b jais-13b --methods zero-shot

# Few-shot evaluation  
python scripts/multiclass/03_eval_llm_multiclass.py --models qwen2.5-7b --methods few-shot
```

## 📈 Preprocessing

We applied careful preprocessing to preserve dialect-specific features:

| Setting | Value | Rationale |
|---------|-------|-----------|
| `normalize_alef` | ✅ | أ إ آ → ا |
| `normalize_taa_marbuta` | ❌ | Keep ة (dialect marker) |
| `normalize_alef_maksura` | ❌ | Keep ى (dialect marker) |
| `remove_diacritics` | ✅ | Remove تشكيل |
| `remove_urls` | ✅ | Clean noise |
| `remove_hashtags` | ❌ | May contain dialect info |
| `min_length` | 10 chars | Filter short texts |

## 📝 Citation

If you use this code or dataset, please cite:
```bibtex
@article{your_paper_2026,
  title={A Comparative Study of BERT-based Models and Large Language Models 
         for Sudanese Arabic Dialect Identification},
  author={Your Name},
  journal={...},
  year={2026}
}
```

## 📄 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## 🙏 Acknowledgments

- [UBC-NLP](https://github.com/UBC-NLP) for MARBERT/MARBERTv2
- [CAMeL Lab](https://camel-lab.readthedocs.io/) for CAMeLBERT
- NADI Shared Task organizers
- Gdańsk University of Technology for computational resources

## 📧 Contact

- **Author**: [Your Name]
- **Email**: [your.email@example.com]
- **Institution**: [Your Institution]

---

## 📥 Dataset Availability

The Sudanese Arabic dialect dataset used in this study was constructed by the authors and is publicly available.

**📁 [Download Dataset from Google Drive](https://drive.google.com/file/d/1MgAsn284J4V1uF6v3L9DtkS_nLFnrNyR/view?usp=drive_link)**

### Contents:
| Dataset | Size | Description |
|---------|------|-------------|
| `Sudanese_txt_cleaned_all/` | 6.3M lines | Sudanese Arabic from Twitter & Telegram (2015-2020) |
| `Sudanese_new_only/` | 460K lines | Sudanese Arabic from Telegram (2023-2025, war period) |
| `splits/` | - | Preprocessed train/val/test splits for all experiments |

### After downloading, extract with:
```bash
tar -xzvf sudanese_dialect_datasets.tar.gz
```

### For dataset inquiries:
Please contact the corresponding author via email.

---
