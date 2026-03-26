#!/usr/bin/env python3
"""
SudaBERT-v2: Continue pre-training SudaBERT on new Sudanese data (2023-2025)

Since SudaBERT on HuggingFace doesn't include MLM head, we:
1. Load SudaBERT encoder (trained on 7M Sudanese sentences)
2. Add new MLM head (will be trained on our new data)
3. Train on 460K new sentences from 2023-2025

This is valid because:
- The encoder already understands Sudanese dialect
- The MLM head will learn to predict masked words
- Both will be fine-tuned together on new data
"""

import os
import logging
import argparse
import time
import json
from pathlib import Path
from datetime import datetime
from typing import List

import torch
from torch.utils.data import Dataset
from transformers import (
    AutoTokenizer,
    AutoModelForMaskedLM,
    DataCollatorForLanguageModeling,
    Trainer,
    TrainingArguments,
    set_seed
)
from tqdm import tqdm

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

# Config matching original SudaBERT paper
CONFIG = {
    'batch_size': 32,
    'learning_rate': 1e-5,
    'mlm_probability': 0.15,
    'min_chars': 20,  # From paper: "at least 20 characters"
    'max_length': 128,
}


class TextDataset(Dataset):
    def __init__(self, texts: List[str], tokenizer, max_length: int = 128):
        self.encodings = []
        logger.info(f"Tokenizing {len(texts):,} texts...")
        for text in tqdm(texts, desc="Tokenizing"):
            enc = tokenizer(text, truncation=True, max_length=max_length, 
                          padding='max_length', return_special_tokens_mask=True)
            self.encodings.append(enc)

    def __len__(self):
        return len(self.encodings)

    def __getitem__(self, idx):
        return {k: torch.tensor(v) for k, v in self.encodings[idx].items()}


def load_texts(data_dir: str, min_chars: int = 20) -> List[str]:
    """Load texts from directory."""
    texts = []
    data_path = Path(data_dir)
    
    for filepath in data_path.glob("**/*.txt"):
        logger.info(f"Loading: {filepath}")
        with open(filepath, 'r', encoding='utf-8', errors='ignore') as f:
            for line in f:
                line = line.strip()
                if len(line) >= min_chars:
                    texts.append(line)
    
    # Remove duplicates
    original = len(texts)
    texts = list(set(texts))
    logger.info(f"Loaded: {original:,} → Unique: {len(texts):,}")
    return texts


def evaluate_mlm(model, tokenizer, texts: List[str], device, n_samples: int = 1000):
    """Evaluate MLM performance."""
    import random
    samples = random.sample(texts, min(n_samples, len(texts)))
    
    model.eval()
    collator = DataCollatorForLanguageModeling(tokenizer=tokenizer, mlm=True, mlm_probability=0.15)
    
    total_loss = 0
    n_batches = 0
    
    with torch.no_grad():
        for i in range(0, len(samples), 32):
            batch = samples[i:i+32]
            enc = tokenizer(batch, truncation=True, max_length=128, padding=True, return_tensors='pt')
            inputs, labels = collator.torch_mask_tokens(enc['input_ids'].clone())
            
            outputs = model(
                input_ids=inputs.to(device),
                attention_mask=enc['attention_mask'].to(device),
                labels=labels.to(device)
            )
            total_loss += outputs.loss.item()
            n_batches += 1
    
    avg_loss = total_loss / n_batches
    perplexity = torch.exp(torch.tensor(avg_loss)).item()
    return {'mlm_loss': avg_loss, 'perplexity': perplexity}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--gpu', type=int, default=0)
    parser.add_argument('--data_dir', type=str, required=True)
    parser.add_argument('--output_dir', type=str, default='models/sudabert_v2')
    parser.add_argument('--epochs', type=int, default=3)
    args = parser.parse_args()

    set_seed(42)
    
    device = torch.device(f'cuda:{args.gpu}' if torch.cuda.is_available() else 'cpu')
    logger.info(f"Using device: {device}")
    
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Load SudaBERT
    logger.info("="*70)
    logger.info("Loading SudaBERT from HuggingFace...")
    logger.info("="*70)
    
    model_name = "Enigma-for-AI/bert-base-sudabert"
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForMaskedLM.from_pretrained(model_name)
    
    logger.info(f"Model: {model_name}")
    logger.info(f"Vocab size: {tokenizer.vocab_size:,}")
    logger.info(f"Parameters: {model.num_parameters():,}")
    logger.info("")
    logger.info("⚠️  Note: MLM head is newly initialized (not from original training)")
    logger.info("    This is because HuggingFace checkpoint only contains encoder.")
    logger.info("    The encoder IS trained on 7M Sudanese sentences.")
    logger.info("    The MLM head will be trained on our new 460K sentences.")
    
    model.to(device)

    # Load texts
    logger.info("="*70)
    logger.info("Loading texts...")
    logger.info("="*70)
    texts = load_texts(args.data_dir, min_chars=CONFIG['min_chars'])
    
    if len(texts) == 0:
        logger.error("No texts found!")
        return

    # Evaluate BEFORE training
    logger.info("="*70)
    logger.info("EVALUATION BEFORE TRAINING")
    logger.info("="*70)
    before = evaluate_mlm(model, tokenizer, texts, device)
    logger.info(f"MLM Loss: {before['mlm_loss']:.4f}")
    logger.info(f"Perplexity: {before['perplexity']:.2f}")
    logger.info("(High perplexity is expected - MLM head is not trained yet)")

    # Create dataset
    dataset = TextDataset(texts, tokenizer, CONFIG['max_length'])
    collator = DataCollatorForLanguageModeling(tokenizer=tokenizer, mlm=True, 
                                                mlm_probability=CONFIG['mlm_probability'])

    # Training arguments
    steps_per_epoch = len(texts) // CONFIG['batch_size']
    
    logger.info("="*70)
    logger.info("TRAINING CONFIGURATION")
    logger.info("="*70)
    logger.info(f"Texts: {len(texts):,}")
    logger.info(f"Epochs: {args.epochs}")
    logger.info(f"Batch size: {CONFIG['batch_size']}")
    logger.info(f"Learning rate: {CONFIG['learning_rate']}")
    logger.info(f"Steps per epoch: {steps_per_epoch:,}")
    logger.info(f"Total steps: {steps_per_epoch * args.epochs:,}")

    training_args = TrainingArguments(
        output_dir=str(output_dir / 'checkpoints'),
        overwrite_output_dir=True,
        num_train_epochs=args.epochs,
        per_device_train_batch_size=CONFIG['batch_size'],
        learning_rate=CONFIG['learning_rate'],
        warmup_ratio=0.1,
        weight_decay=0.01,
        logging_dir=str(output_dir / 'logs'),
        logging_steps=500,
        save_steps=5000,
        save_total_limit=2,
        fp16=True,
        dataloader_num_workers=4,
        seed=42,
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=dataset,
        data_collator=collator,
    )

    # Train
    logger.info("="*70)
    logger.info("STARTING TRAINING")
    logger.info("="*70)
    
    start = time.time()
    trainer.train()
    train_time = time.time() - start
    
    logger.info(f"Training completed in {train_time/3600:.2f} hours")

    # Save model
    final_path = output_dir / 'sudabert_v2'
    model.save_pretrained(final_path)
    tokenizer.save_pretrained(final_path)
    logger.info(f"Model saved to: {final_path}")

    # Evaluate AFTER training
    logger.info("="*70)
    logger.info("EVALUATION AFTER TRAINING")
    logger.info("="*70)
    model = AutoModelForMaskedLM.from_pretrained(final_path).to(device)
    after = evaluate_mlm(model, tokenizer, texts, device)
    logger.info(f"MLM Loss: {after['mlm_loss']:.4f}")
    logger.info(f"Perplexity: {after['perplexity']:.2f}")

    # Comparison
    logger.info("="*70)
    logger.info("COMPARISON: Before vs After")
    logger.info("="*70)
    logger.info(f"MLM Loss:   {before['mlm_loss']:.4f} → {after['mlm_loss']:.4f}")
    logger.info(f"Perplexity: {before['perplexity']:.2f} → {after['perplexity']:.2f}")
    
    # Save info
    info = {
        'base_model': model_name,
        'training_texts': len(texts),
        'config': CONFIG,
        'epochs': args.epochs,
        'training_time_hours': train_time / 3600,
        'before_metrics': before,
        'after_metrics': after,
        'timestamp': datetime.now().isoformat(),
        'notes': [
            'MLM head was newly initialized (not from original SudaBERT training)',
            'Encoder weights are from SudaBERT (trained on 7M Sudanese sentences)',
            'Both encoder and MLM head were trained on 460K new sentences (2023-2025)'
        ]
    }
    
    with open(output_dir / 'training_info.json', 'w') as f:
        json.dump(info, f, indent=2, default=str)

    logger.info("="*70)
    logger.info("✅ DONE!")
    logger.info(f"Model saved to: {final_path}")
    logger.info("="*70)


if __name__ == '__main__':
    main()
