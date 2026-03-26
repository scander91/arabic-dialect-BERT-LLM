#!/usr/bin/env python3
# =============================================================================
# SudaBERT Enhancement - Continue Pre-training
# =============================================================================
"""
This script continues pre-training SudaBERT on additional Sudanese data.

Based on SudaBERT paper (ICCCEEE 2020):
- Original: Trained on 7M Sudanese sentences
- We add: Additional Sudanese data from your collection
- Method: Continue MLM pre-training with lower learning rate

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
    AutoTokenizer,
    AutoModelForMaskedLM,
    AutoModelForSequenceClassification,
    AutoConfig,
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
# Custom Dataset for MLM
# =============================================================================

class SudaneseMLMDataset(Dataset):
    """Dataset for Masked Language Modeling."""
    
    def __init__(
        self,
        texts: List[str],
        tokenizer,
        max_length: int = 128
    ):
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
# SudaBERT Enhancer
# =============================================================================

class SudaBERTEnhancer:
    """Enhance SudaBERT through continue pre-training."""
    
    def __init__(
        self,
        model_name: str = "Enigma-for-AI/bert-base-sudabert",
        output_dir: str = "models/sudabert_enhanced",
        config: Dict = None
    ):
        self.model_name = model_name
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.config = config or {}
        
        # Training config
        self.train_config = self.config.get('training', {}).get('sudabert_pretraining', {
            'batch_size': 32,
            'epochs': 3,
            'learning_rate': 1e-5,
            'mlm_probability': 0.15,
            'max_length': 128
        })
        
        logger.info(f"Loading SudaBERT from: {model_name}")
        
        # Load tokenizer
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        
        # Load model for MLM
        self.model = AutoModelForMaskedLM.from_pretrained(model_name)
        
        logger.info(f"Model loaded. Parameters: {self.model.num_parameters():,}")
        
    def load_sudanese_texts(self, data_dir: str) -> List[str]:
        """Load Sudanese texts for pre-training."""
        texts = []
        data_path = Path(data_dir)
        
        # Load from processed Sudanese files
        sudanese_files = list(data_path.glob("**/Sudanese*.txt")) + \
                        list(data_path.glob("**/sudanese*.txt"))
        
        for filepath in sudanese_files:
            logger.info(f"Loading: {filepath}")
            try:
                with open(filepath, 'r', encoding='utf-8', errors='ignore') as f:
                    for line in f:
                        line = line.strip()
                        if len(line) >= 10:  # Minimum length
                            texts.append(line)
            except Exception as e:
                logger.error(f"Error loading {filepath}: {e}")
        
        # Also load from splits if available
        splits_dir = data_path / 'splits'
        if splits_dir.exists():
            for dataset_dir in splits_dir.iterdir():
                train_file = dataset_dir / 'train.json'
                if train_file.exists():
                    try:
                        with open(train_file, 'r') as f:
                            data = json.load(f)
                        
                        # Get Sudanese samples only
                        for item in data:
                            if item.get('label') == 'SD':
                                texts.append(item['text'])
                    except Exception as e:
                        logger.error(f"Error loading {train_file}: {e}")
        
        # Remove duplicates
        texts = list(set(texts))
        logger.info(f"Total unique texts: {len(texts)}")
        
        return texts
    
    def continue_pretraining(
        self,
        texts: List[str],
        device: torch.device,
        resume_from_checkpoint: Optional[str] = None
    ):
        """Continue pre-training on Sudanese data."""
        
        logger.info("="*70)
        logger.info("CONTINUE PRE-TRAINING SUDABERT")
        logger.info("="*70)
        logger.info(f"Texts: {len(texts)}")
        logger.info(f"Config: {self.train_config}")
        
        # Create dataset
        dataset = SudaneseMLMDataset(
            texts,
            self.tokenizer,
            max_length=self.train_config['max_length']
        )
        
        # Data collator for MLM
        data_collator = DataCollatorForLanguageModeling(
            tokenizer=self.tokenizer,
            mlm=True,
            mlm_probability=self.train_config['mlm_probability']
        )
        
        # Training arguments
        training_args = TrainingArguments(
            output_dir=str(self.output_dir / 'checkpoints'),
            overwrite_output_dir=True,
            num_train_epochs=self.train_config['epochs'],
            per_device_train_batch_size=self.train_config['batch_size'],
            learning_rate=self.train_config['learning_rate'],
            warmup_ratio=0.1,
            weight_decay=0.01,
            logging_dir=str(self.output_dir / 'logs'),
            logging_steps=100,
            save_steps=1000,
            save_total_limit=2,
            fp16=True,
            dataloader_num_workers=4,
            report_to=['tensorboard'],
            seed=42
        )
        
        # Move model to device
        self.model.to(device)
        
        # Trainer
        trainer = Trainer(
            model=self.model,
            args=training_args,
            train_dataset=dataset,
            data_collator=data_collator
        )
        
        # Train
        start_time = time.time()
        
        if resume_from_checkpoint:
            trainer.train(resume_from_checkpoint=resume_from_checkpoint)
        else:
            trainer.train()
        
        train_time = time.time() - start_time
        logger.info(f"Pre-training completed in {train_time/3600:.2f} hours")
        
        # Save final model
        final_model_path = self.output_dir / 'sudabert_enhanced'
        self.model.save_pretrained(final_model_path)
        self.tokenizer.save_pretrained(final_model_path)
        
        logger.info(f"Enhanced model saved to: {final_model_path}")
        
        # Save training info
        info = {
            'base_model': self.model_name,
            'training_texts': len(texts),
            'training_config': self.train_config,
            'training_time_hours': train_time / 3600,
            'timestamp': datetime.now().isoformat()
        }
        
        with open(self.output_dir / 'training_info.json', 'w') as f:
            json.dump(info, f, indent=2)
        
        return final_model_path
    
    def evaluate_mlm(self, texts: List[str], device: torch.device, n_samples: int = 1000):
        """Evaluate MLM performance."""
        logger.info(f"Evaluating MLM on {n_samples} samples...")
        
        import random
        sample_texts = random.sample(texts, min(n_samples, len(texts)))
        
        self.model.eval()
        self.model.to(device)
        
        total_loss = 0
        n_batches = 0
        
        data_collator = DataCollatorForLanguageModeling(
            tokenizer=self.tokenizer,
            mlm=True,
            mlm_probability=0.15
        )
        
        with torch.no_grad():
            for i in range(0, len(sample_texts), 32):
                batch_texts = sample_texts[i:i+32]
                
                encodings = self.tokenizer(
                    batch_texts,
                    truncation=True,
                    max_length=128,
                    padding=True,
                    return_tensors='pt'
                )
                
                # Apply MLM masking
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
        
        return {
            'mlm_loss': avg_loss,
            'perplexity': perplexity
        }


# =============================================================================
# Main
# =============================================================================

def main():
    parser = argparse.ArgumentParser(description='Enhance SudaBERT')
    parser.add_argument('--gpu', type=int, default=0, help='GPU ID')
    parser.add_argument('--config', type=str, default='configs/experiment_config.yaml')
    parser.add_argument('--data_dir', type=str, default='data')
    parser.add_argument('--output_dir', type=str, default='models/sudabert_enhanced')
    parser.add_argument('--evaluate_only', action='store_true', help='Only evaluate')
    args = parser.parse_args()
    
    # Load config
    with open(args.config, 'r') as f:
        config = yaml.safe_load(f)
    
    # Set seed
    set_seed(config['project']['seed'])
    
    # Setup device
    if torch.cuda.is_available():
        device = torch.device(f'cuda:{args.gpu}')
        logger.info(f"Using GPU {args.gpu}: {torch.cuda.get_device_name(args.gpu)}")
    else:
        device = torch.device('cpu')
        logger.info("Using CPU")
    
    # Initialize enhancer
    enhancer = SudaBERTEnhancer(
        model_name="Enigma-for-AI/bert-base-sudabert",
        output_dir=args.output_dir,
        config=config
    )
    
    # Load texts
    texts = enhancer.load_sudanese_texts(args.data_dir)
    
    if len(texts) == 0:
        logger.error("No texts found. Please check data directory.")
        return
    
    # Evaluate before
    logger.info("\n" + "="*50)
    logger.info("EVALUATION BEFORE ENHANCEMENT")
    logger.info("="*50)
    before_metrics = enhancer.evaluate_mlm(texts, device)
    
    if args.evaluate_only:
        return
    
    # Continue pre-training
    enhanced_model_path = enhancer.continue_pretraining(texts, device)
    
    # Evaluate after
    logger.info("\n" + "="*50)
    logger.info("EVALUATION AFTER ENHANCEMENT")
    logger.info("="*50)
    
    # Load enhanced model
    enhancer.model = AutoModelForMaskedLM.from_pretrained(enhanced_model_path)
    after_metrics = enhancer.evaluate_mlm(texts, device)
    
    # Compare
    logger.info("\n" + "="*50)
    logger.info("COMPARISON: Before vs After Enhancement")
    logger.info("="*50)
    logger.info(f"MLM Loss:   {before_metrics['mlm_loss']:.4f} → {after_metrics['mlm_loss']:.4f}")
    logger.info(f"Perplexity: {before_metrics['perplexity']:.2f} → {after_metrics['perplexity']:.2f}")
    
    # Save comparison
    comparison = {
        'before': before_metrics,
        'after': after_metrics,
        'improvement': {
            'mlm_loss_reduction': before_metrics['mlm_loss'] - after_metrics['mlm_loss'],
            'perplexity_reduction': before_metrics['perplexity'] - after_metrics['perplexity']
        }
    }
    
    with open(Path(args.output_dir) / 'enhancement_comparison.json', 'w') as f:
        json.dump(comparison, f, indent=2)
    
    logger.info(f"\nEnhanced SudaBERT saved to: {enhanced_model_path}")
    logger.info("Now you can use this model for classification experiments!")


if __name__ == '__main__':
    main()
