#!/usr/bin/env python3
# =============================================================================
# SudaBERT-v2: Domain-Adaptive Pre-training for Sudanese Arabic
# =============================================================================
"""
This script creates SudaBERT-v2 by continuing pre-training on new Sudanese data.

Based on the original SudaBERT paper (ICCCEEE 2020):
- Original SudaBERT: Arabic-BERT + 7M Sudanese sentences (pre-2020)
- Our SudaBERT-v2: SudaBERT + 460K NEW Sudanese sentences (2023-2025)

Key difference: We use new data from the war period (2023-2025) that the
original SudaBERT has never seen.

Author: Research Team
Date: January 2026
"""

import os
import sys
import json
import logging
import argparse
import time
from pathlib import Path
from datetime import datetime
from typing import Dict, List, Optional

import torch
from torch.utils.data import Dataset, DataLoader
from transformers import (
    BertTokenizer,
    BertForMaskedLM,
    BertForPreTraining,
    DataCollatorForLanguageModeling,
    Trainer,
    TrainingArguments,
    set_seed
)
import yaml
from tqdm import tqdm

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


# =============================================================================
# Configuration matching original SudaBERT paper
# =============================================================================

ORIGINAL_PAPER_CONFIG = {
    'base_model': 'asafaya/bert-base-arabic',  # Same as original paper
    'batch_size': 32,
    'learning_rate': 1e-5,  # Same as original paper
    'mlm_probability': 0.15,  # 15% masking
    'min_sentence_length': 20,  # 20 characters minimum (from paper)
    'max_length': 128,
}


# =============================================================================
# Custom Dataset for MLM
# =============================================================================

class SudaneseMLMDataset(Dataset):
    """Dataset for Masked Language Modeling."""

    def __init__(self, texts: List[str], tokenizer, max_length: int = 128):
        self.encodings = []
        
        logger.info(f"Tokenizing {len(texts)} texts...")
        
        for text in tqdm(texts, desc="Tokenizing"):
            encoding = tokenizer(
                text,
                truncation=True,
                max_length=max_length,
                padding='max_length',
                return_special_tokens_mask=True
            )
            self.encodings.append(encoding)

    def __len__(self):
        return len(self.encodings)

    def __getitem__(self, idx):
        return {key: torch.tensor(val) for key, val in self.encodings[idx].items()}


# =============================================================================
# SudaBERT-v2 Trainer
# =============================================================================

class SudaBERTv2Trainer:
    """Create SudaBERT-v2 through domain-adaptive pre-training."""

    def __init__(
        self,
        base_model: str = "Enigma-for-AI/bert-base-sudabert",
        output_dir: str = "models/sudabert_v2",
        use_arabic_bert_mlm: bool = True
    ):
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.config = ORIGINAL_PAPER_CONFIG
        
        logger.info("="*70)
        logger.info("INITIALIZING SUDABERT-V2 TRAINING")
        logger.info("="*70)
        
        # Strategy: Use SudaBERT tokenizer but Arabic-BERT MLM head
        # This gives us the Sudanese vocabulary with a trained MLM head
        
        if use_arabic_bert_mlm:
            logger.info("Strategy: SudaBERT encoder + Arabic-BERT MLM head")
            
            # Load tokenizer from SudaBERT (has Sudanese vocabulary)
            logger.info(f"Loading tokenizer from: {base_model}")
            self.tokenizer = BertTokenizer.from_pretrained(base_model)
            
            # Load full model from Arabic-BERT (has MLM head)
            arabic_bert = "asafaya/bert-base-arabic"
            logger.info(f"Loading MLM model from: {arabic_bert}")
            self.model = BertForMaskedLM.from_pretrained(arabic_bert)
            
            # Now load SudaBERT encoder weights into the model
            logger.info(f"Loading encoder weights from: {base_model}")
            from transformers import BertModel
            sudabert_encoder = BertModel.from_pretrained(base_model)
            
            # Copy encoder weights
            self.model.bert.load_state_dict(sudabert_encoder.state_dict())
            logger.info("✅ SudaBERT encoder weights loaded successfully!")
            
        else:
            # Fallback: just use SudaBERT with random MLM head
            logger.info(f"Loading model from: {base_model}")
            self.tokenizer = BertTokenizer.from_pretrained(base_model)
            self.model = BertForMaskedLM.from_pretrained(base_model)
            logger.info("⚠️ Warning: MLM head is randomly initialized!")
        
        logger.info(f"Model parameters: {self.model.num_parameters():,}")

    def load_sudanese_texts(self, data_dir: str) -> List[str]:
        """Load Sudanese texts for pre-training."""
        texts = []
        data_path = Path(data_dir)
        min_len = self.config['min_sentence_length']
        
        logger.info(f"Loading texts from: {data_path}")
        logger.info(f"Minimum sentence length: {min_len} characters")

        # Load from txt files
        txt_files = list(data_path.glob("**/*.txt"))
        
        for filepath in txt_files:
            logger.info(f"Loading: {filepath}")
            try:
                with open(filepath, 'r', encoding='utf-8', errors='ignore') as f:
                    for line in f:
                        line = line.strip()
                        if len(line) >= min_len:  # Minimum 20 characters (from paper)
                            texts.append(line)
            except Exception as e:
                logger.error(f"Error loading {filepath}: {e}")

        # Remove duplicates
        original_count = len(texts)
        texts = list(set(texts))
        
        logger.info(f"Total texts loaded: {original_count:,}")
        logger.info(f"After removing duplicates: {len(texts):,}")

        return texts

    def evaluate_mlm(self, texts: List[str], device: torch.device, n_samples: int = 1000):
        """Evaluate MLM performance."""
        import random
        logger.info(f"Evaluating MLM on {n_samples} samples...")

        sample_texts = random.sample(texts, min(n_samples, len(texts)))

        self.model.eval()
        self.model.to(device)

        total_loss = 0
        n_batches = 0

        data_collator = DataCollatorForLanguageModeling(
            tokenizer=self.tokenizer,
            mlm=True,
            mlm_probability=self.config['mlm_probability']
        )

        with torch.no_grad():
            for i in range(0, len(sample_texts), 32):
                batch_texts = sample_texts[i:i+32]

                encodings = self.tokenizer(
                    batch_texts,
                    truncation=True,
                    max_length=self.config['max_length'],
                    padding=True,
                    return_tensors='pt'
                )

                inputs, labels = data_collator.torch_mask_tokens(
                    encodings['input_ids'].clone()
                )

                inputs = inputs.to(device)
                labels = labels.to(device)
                attention_mask = encodings['attention_mask'].to(device)

                outputs = self.model(
                    input_ids=inputs,
                    attention_mask=attention_mask,
                    labels=labels
                )

                total_loss += outputs.loss.item()
                n_batches += 1

        avg_loss = total_loss / n_batches
        perplexity = torch.exp(torch.tensor(avg_loss)).item()

        logger.info(f"MLM Loss: {avg_loss:.4f}")
        logger.info(f"Perplexity: {perplexity:.2f}")

        return {'mlm_loss': avg_loss, 'perplexity': perplexity}

    def train(self, texts: List[str], device: torch.device, epochs: int = 3):
        """Continue pre-training on Sudanese data."""
        
        logger.info("="*70)
        logger.info("STARTING DOMAIN-ADAPTIVE PRE-TRAINING")
        logger.info("="*70)
        logger.info(f"Texts: {len(texts):,}")
        logger.info(f"Epochs: {epochs}")
        logger.info(f"Batch size: {self.config['batch_size']}")
        logger.info(f"Learning rate: {self.config['learning_rate']}")

        # Create dataset
        dataset = SudaneseMLMDataset(
            texts,
            self.tokenizer,
            max_length=self.config['max_length']
        )

        # Data collator for MLM
        data_collator = DataCollatorForLanguageModeling(
            tokenizer=self.tokenizer,
            mlm=True,
            mlm_probability=self.config['mlm_probability']
        )

        # Calculate steps
        steps_per_epoch = len(texts) // self.config['batch_size']
        total_steps = steps_per_epoch * epochs
        logger.info(f"Steps per epoch: {steps_per_epoch:,}")
        logger.info(f"Total steps: {total_steps:,}")

        # Training arguments
        training_args = TrainingArguments(
            output_dir=str(self.output_dir / 'checkpoints'),
            overwrite_output_dir=True,
            num_train_epochs=epochs,
            per_device_train_batch_size=self.config['batch_size'],
            learning_rate=float(self.config['learning_rate']),
            warmup_ratio=0.1,
            weight_decay=0.01,
            logging_dir=str(self.output_dir / 'logs'),
            logging_steps=500,
            save_steps=5000,
            save_total_limit=2,
            fp16=True,
            dataloader_num_workers=4,
            report_to=['tensorboard'],
            seed=42
        )

        # Trainer
        trainer = Trainer(
            model=self.model,
            args=training_args,
            train_dataset=dataset,
            data_collator=data_collator
        )

        # Train
        start_time = time.time()
        trainer.train()
        train_time = time.time() - start_time
        
        logger.info(f"Training completed in {train_time/3600:.2f} hours")

        # Save model
        final_path = self.output_dir / 'sudabert_v2'
        self.model.save_pretrained(final_path)
        self.tokenizer.save_pretrained(final_path)
        
        logger.info(f"Model saved to: {final_path}")

        # Save training info
        info = {
            'base_model': 'Enigma-for-AI/bert-base-sudabert',
            'mlm_head_source': 'asafaya/bert-base-arabic',
            'training_texts': len(texts),
            'training_config': self.config,
            'epochs': epochs,
            'total_steps': total_steps,
            'training_time_hours': train_time / 3600,
            'timestamp': datetime.now().isoformat(),
            'description': 'SudaBERT-v2: Domain-adaptive pre-training with 2023-2025 Sudanese data'
        }

        with open(self.output_dir / 'training_info.json', 'w') as f:
            json.dump(info, f, indent=2)

        return final_path


# =============================================================================
# Main
# =============================================================================

def main():
    parser = argparse.ArgumentParser(description='Train SudaBERT-v2')
    parser.add_argument('--gpu', type=int, default=0, help='GPU ID')
    parser.add_argument('--data_dir', type=str, required=True, help='Directory with Sudanese text files')
    parser.add_argument('--output_dir', type=str, default='models/sudabert_v2')
    parser.add_argument('--epochs', type=int, default=3, help='Number of epochs')
    parser.add_argument('--evaluate_only', action='store_true', help='Only evaluate, no training')
    args = parser.parse_args()

    # Set seed
    set_seed(42)

    # Setup device
    if torch.cuda.is_available():
        device = torch.device(f'cuda:{args.gpu}')
        logger.info(f"Using GPU {args.gpu}: {torch.cuda.get_device_name(args.gpu)}")
    else:
        device = torch.device('cpu')
        logger.info("Using CPU")

    # Initialize trainer
    trainer = SudaBERTv2Trainer(
        base_model="Enigma-for-AI/bert-base-sudabert",
        output_dir=args.output_dir,
        use_arabic_bert_mlm=True  # Use Arabic-BERT MLM head
    )

    # Load texts
    texts = trainer.load_sudanese_texts(args.data_dir)

    if len(texts) == 0:
        logger.error("No texts found!")
        return

    # Move model to device
    trainer.model.to(device)

    # Evaluate before training
    logger.info("\n" + "="*50)
    logger.info("EVALUATION BEFORE TRAINING")
    logger.info("="*50)
    before_metrics = trainer.evaluate_mlm(texts, device)

    if args.evaluate_only:
        return

    # Train
    model_path = trainer.train(texts, device, epochs=args.epochs)

    # Evaluate after training
    logger.info("\n" + "="*50)
    logger.info("EVALUATION AFTER TRAINING")
    logger.info("="*50)
    trainer.model = BertForMaskedLM.from_pretrained(model_path)
    trainer.model.to(device)
    after_metrics = trainer.evaluate_mlm(texts, device)

    # Comparison
    logger.info("\n" + "="*70)
    logger.info("COMPARISON: Before vs After Training")
    logger.info("="*70)
    logger.info(f"MLM Loss:   {before_metrics['mlm_loss']:.4f} → {after_metrics['mlm_loss']:.4f}")
    logger.info(f"Perplexity: {before_metrics['perplexity']:.2f} → {after_metrics['perplexity']:.2f}")
    
    improvement = before_metrics['perplexity'] - after_metrics['perplexity']
    logger.info(f"Perplexity Improvement: {improvement:.2f}")

    # Save comparison
    comparison = {
        'before': before_metrics,
        'after': after_metrics,
        'improvement': {
            'mlm_loss_reduction': before_metrics['mlm_loss'] - after_metrics['mlm_loss'],
            'perplexity_reduction': improvement
        }
    }

    with open(Path(args.output_dir) / 'training_comparison.json', 'w') as f:
        json.dump(comparison, f, indent=2)

    logger.info(f"\n✅ SudaBERT-v2 saved to: {model_path}")
    logger.info("You can now use this model for classification experiments!")


if __name__ == '__main__':
    main()
