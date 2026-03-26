#!/usr/bin/env python3
# =============================================================================
# Deep Learning Models for Arabic Dialect Classification
# =============================================================================
"""
This script implements:
- BiLSTM with attention
- CNN for text classification
- CNN-BiLSTM hybrid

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
from typing import Dict, List, Tuple, Optional

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from torch.optim import Adam
from torch.optim.lr_scheduler import ReduceLROnPlateau

from sklearn.metrics import accuracy_score, f1_score, classification_report
from collections import Counter
import yaml
from tqdm import tqdm

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


# =============================================================================
# Vocabulary Builder
# =============================================================================

class Vocabulary:
    """Build vocabulary from texts."""
    
    def __init__(self, max_size: int = 50000, min_freq: int = 2):
        self.max_size = max_size
        self.min_freq = min_freq
        self.word2idx = {'<PAD>': 0, '<UNK>': 1}
        self.idx2word = {0: '<PAD>', 1: '<UNK>'}
        self.word_freq = Counter()
        
    def build(self, texts: List[str]):
        """Build vocabulary from texts."""
        # Count word frequencies
        for text in texts:
            words = text.split()
            self.word_freq.update(words)
        
        # Filter by frequency and add to vocabulary
        idx = len(self.word2idx)
        for word, freq in self.word_freq.most_common(self.max_size):
            if freq >= self.min_freq:
                if word not in self.word2idx:
                    self.word2idx[word] = idx
                    self.idx2word[idx] = word
                    idx += 1
        
        logger.info(f"Vocabulary size: {len(self.word2idx)}")
        
    def encode(self, text: str, max_length: int) -> List[int]:
        """Encode text to indices."""
        words = text.split()[:max_length]
        indices = [self.word2idx.get(w, 1) for w in words]  # 1 = UNK
        
        # Pad or truncate
        if len(indices) < max_length:
            indices += [0] * (max_length - len(indices))
        
        return indices
    
    def __len__(self):
        return len(self.word2idx)


# =============================================================================
# Dataset
# =============================================================================

class TextDataset(Dataset):
    """Dataset for text classification."""
    
    def __init__(
        self,
        texts: List[str],
        labels: List[int],
        vocab: Vocabulary,
        max_length: int = 128
    ):
        self.texts = texts
        self.labels = labels
        self.vocab = vocab
        self.max_length = max_length
        
    def __len__(self):
        return len(self.texts)
    
    def __getitem__(self, idx):
        text = self.texts[idx]
        label = self.labels[idx]
        
        # Encode text
        indices = self.vocab.encode(text, self.max_length)
        
        return {
            'input_ids': torch.tensor(indices, dtype=torch.long),
            'label': torch.tensor(label, dtype=torch.long)
        }


# =============================================================================
# Models
# =============================================================================

class BiLSTMClassifier(nn.Module):
    """Bidirectional LSTM with attention for text classification."""
    
    def __init__(
        self,
        vocab_size: int,
        embedding_dim: int = 300,
        hidden_dim: int = 256,
        num_layers: int = 2,
        num_classes: int = 18,
        dropout: float = 0.5,
        bidirectional: bool = True
    ):
        super().__init__()
        
        self.embedding = nn.Embedding(vocab_size, embedding_dim, padding_idx=0)
        
        self.lstm = nn.LSTM(
            embedding_dim,
            hidden_dim,
            num_layers=num_layers,
            bidirectional=bidirectional,
            dropout=dropout if num_layers > 1 else 0,
            batch_first=True
        )
        
        lstm_output_dim = hidden_dim * 2 if bidirectional else hidden_dim
        
        # Attention
        self.attention = nn.Linear(lstm_output_dim, 1)
        
        # Classifier
        self.fc = nn.Sequential(
            nn.Linear(lstm_output_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, num_classes)
        )
        
    def forward(self, x):
        # x: (batch, seq_len)
        embedded = self.embedding(x)  # (batch, seq_len, embed_dim)
        
        lstm_out, _ = self.lstm(embedded)  # (batch, seq_len, hidden*2)
        
        # Attention
        attn_weights = F.softmax(self.attention(lstm_out), dim=1)
        context = torch.sum(attn_weights * lstm_out, dim=1)  # (batch, hidden*2)
        
        logits = self.fc(context)
        return logits


class CNNClassifier(nn.Module):
    """CNN for text classification."""
    
    def __init__(
        self,
        vocab_size: int,
        embedding_dim: int = 300,
        num_filters: int = 256,
        filter_sizes: List[int] = [2, 3, 4, 5],
        num_classes: int = 18,
        dropout: float = 0.5
    ):
        super().__init__()
        
        self.embedding = nn.Embedding(vocab_size, embedding_dim, padding_idx=0)
        
        self.convs = nn.ModuleList([
            nn.Conv1d(embedding_dim, num_filters, fs)
            for fs in filter_sizes
        ])
        
        self.fc = nn.Sequential(
            nn.Linear(num_filters * len(filter_sizes), num_filters),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(num_filters, num_classes)
        )
        
    def forward(self, x):
        # x: (batch, seq_len)
        embedded = self.embedding(x)  # (batch, seq_len, embed_dim)
        embedded = embedded.permute(0, 2, 1)  # (batch, embed_dim, seq_len)
        
        conv_outs = []
        for conv in self.convs:
            conv_out = F.relu(conv(embedded))  # (batch, num_filters, seq_len - fs + 1)
            pooled = F.max_pool1d(conv_out, conv_out.size(2)).squeeze(2)  # (batch, num_filters)
            conv_outs.append(pooled)
        
        concat = torch.cat(conv_outs, dim=1)  # (batch, num_filters * len(filter_sizes))
        logits = self.fc(concat)
        return logits


class CNNBiLSTMClassifier(nn.Module):
    """Hybrid CNN-BiLSTM model."""
    
    def __init__(
        self,
        vocab_size: int,
        embedding_dim: int = 300,
        cnn_filters: int = 128,
        filter_sizes: List[int] = [2, 3, 4],
        lstm_hidden: int = 256,
        num_classes: int = 18,
        dropout: float = 0.5
    ):
        super().__init__()
        
        self.embedding = nn.Embedding(vocab_size, embedding_dim, padding_idx=0)
        
        # CNN layers
        self.convs = nn.ModuleList([
            nn.Conv1d(embedding_dim, cnn_filters, fs, padding=fs//2)
            for fs in filter_sizes
        ])
        
        # BiLSTM
        self.lstm = nn.LSTM(
            cnn_filters * len(filter_sizes),
            lstm_hidden,
            num_layers=1,
            bidirectional=True,
            batch_first=True
        )
        
        # Classifier
        self.fc = nn.Sequential(
            nn.Linear(lstm_hidden * 2, lstm_hidden),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(lstm_hidden, num_classes)
        )
        
    def forward(self, x):
        embedded = self.embedding(x)
        embedded = embedded.permute(0, 2, 1)
        
        # CNN
        conv_outs = [F.relu(conv(embedded)) for conv in self.convs]
        concat = torch.cat(conv_outs, dim=1)
        concat = concat.permute(0, 2, 1)
        
        # BiLSTM
        lstm_out, (h_n, _) = self.lstm(concat)
        
        # Use final hidden states
        hidden = torch.cat([h_n[-2], h_n[-1]], dim=1)
        
        logits = self.fc(hidden)
        return logits


# =============================================================================
# Trainer
# =============================================================================

class DLTrainer:
    """Trainer for deep learning models."""
    
    def __init__(
        self,
        model: nn.Module,
        device: torch.device,
        config: Dict,
        output_dir: str
    ):
        self.model = model.to(device)
        self.device = device
        self.config = config
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
        self.train_config = config['training']['dl']
        
    def compute_class_weights(self, labels: List[int]) -> torch.Tensor:
        """Compute class weights."""
        label_counts = Counter(labels)
        total = len(labels)
        n_classes = len(label_counts)
        
        weights = []
        for i in range(n_classes):
            count = label_counts.get(i, 1)
            weight = total / (n_classes * count)
            weights.append(weight)
        
        return torch.tensor(weights, dtype=torch.float).to(self.device)
    
    def train(
        self,
        train_loader: DataLoader,
        val_loader: DataLoader,
        train_labels: List[int],
        use_class_weights: bool = False
    ) -> Dict:
        """Train the model."""
        
        # Loss function
        if use_class_weights:
            class_weights = self.compute_class_weights(train_labels)
            criterion = nn.CrossEntropyLoss(weight=class_weights)
            logger.info("Using class weights")
        else:
            criterion = nn.CrossEntropyLoss()
        
        # Optimizer
        optimizer = Adam(
            self.model.parameters(),
            lr=self.train_config['learning_rate']
        )
        
        # Scheduler
        scheduler = ReduceLROnPlateau(
            optimizer,
            mode='max',
            patience=self.train_config['patience'],
            factor=0.5,
            min_lr=self.train_config['min_lr']
        )
        
        # Training loop
        best_val_f1 = 0
        patience_counter = 0
        history = []
        
        start_time = time.time()
        
        for epoch in range(self.train_config['epochs']):
            # Training
            self.model.train()
            train_loss = 0
            train_preds = []
            train_true = []
            
            for batch in tqdm(train_loader, desc=f"Epoch {epoch+1}"):
                input_ids = batch['input_ids'].to(self.device)
                labels = batch['label'].to(self.device)
                
                optimizer.zero_grad()
                
                logits = self.model(input_ids)
                loss = criterion(logits, labels)
                
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
                optimizer.step()
                
                train_loss += loss.item()
                preds = torch.argmax(logits, dim=1)
                train_preds.extend(preds.cpu().numpy())
                train_true.extend(labels.cpu().numpy())
            
            avg_train_loss = train_loss / len(train_loader)
            train_f1 = f1_score(train_true, train_preds, average='macro')
            
            # Validation
            val_metrics = self.evaluate(val_loader)
            
            # Scheduler step
            scheduler.step(val_metrics['macro_f1'])
            
            # Log
            logger.info(
                f"Epoch {epoch+1}: "
                f"Train Loss={avg_train_loss:.4f}, Train F1={train_f1:.4f}, "
                f"Val F1={val_metrics['macro_f1']:.4f}"
            )
            
            history.append({
                'epoch': epoch + 1,
                'train_loss': avg_train_loss,
                'train_f1': train_f1,
                'val_f1': val_metrics['macro_f1']
            })
            
            # Best model
            if val_metrics['macro_f1'] > best_val_f1:
                best_val_f1 = val_metrics['macro_f1']
                torch.save(self.model.state_dict(), self.output_dir / 'best_model.pt')
                patience_counter = 0
            else:
                patience_counter += 1
            
            # Early stopping
            if patience_counter >= self.train_config['patience']:
                logger.info(f"Early stopping at epoch {epoch+1}")
                break
        
        train_time = time.time() - start_time
        
        # Load best model
        self.model.load_state_dict(torch.load(self.output_dir / 'best_model.pt'))
        
        return {
            'best_val_f1': best_val_f1,
            'history': history,
            'train_time': train_time
        }
    
    def evaluate(self, data_loader: DataLoader) -> Dict:
        """Evaluate the model."""
        self.model.eval()
        
        all_preds = []
        all_labels = []
        
        with torch.no_grad():
            for batch in data_loader:
                input_ids = batch['input_ids'].to(self.device)
                labels = batch['label'].to(self.device)
                
                logits = self.model(input_ids)
                preds = torch.argmax(logits, dim=1)
                
                all_preds.extend(preds.cpu().numpy())
                all_labels.extend(labels.cpu().numpy())
        
        accuracy = accuracy_score(all_labels, all_preds)
        macro_f1 = f1_score(all_labels, all_preds, average='macro')
        weighted_f1 = f1_score(all_labels, all_preds, average='weighted')
        
        return {
            'accuracy': accuracy,
            'macro_f1': macro_f1,
            'weighted_f1': weighted_f1,
            'predictions': all_preds,
            'labels': all_labels
        }


# =============================================================================
# Main
# =============================================================================

def load_dataset(dataset_path: str) -> Tuple[List[str], List[str]]:
    """Load dataset."""
    with open(dataset_path, 'r', encoding='utf-8') as f:
        data = json.load(f)
    df = pd.DataFrame(data)
    return df['text'].tolist(), df['label'].tolist()


def main():
    parser = argparse.ArgumentParser(description='Run DL experiments')
    parser.add_argument('--gpu', type=int, default=0)
    parser.add_argument('--model', type=str, default='bilstm',
                       choices=['bilstm', 'cnn', 'cnn_bilstm'])
    parser.add_argument('--dataset', type=str, default='QADI-Original')
    parser.add_argument('--balanced', action='store_true')
    parser.add_argument('--config', type=str, default='configs/experiment_config.yaml')
    args = parser.parse_args()
    
    # Load config
    with open(args.config, 'r') as f:
        config = yaml.safe_load(f)
    
    # Device
    device = torch.device(f'cuda:{args.gpu}' if torch.cuda.is_available() else 'cpu')
    logger.info(f"Using device: {device}")
    
    # Load data
    dataset_path = Path(config['data']['splits_dir']) / args.dataset
    train_texts, train_labels = load_dataset(dataset_path / 'train.json')
    val_texts, val_labels = load_dataset(dataset_path / 'val.json')
    test_texts, test_labels = load_dataset(dataset_path / 'test.json')
    
    # Create label mapping
    all_labels = sorted(list(set(train_labels + val_labels + test_labels)))
    label2id = {l: i for i, l in enumerate(all_labels)}
    
    train_labels_int = [label2id[l] for l in train_labels]
    val_labels_int = [label2id[l] for l in val_labels]
    test_labels_int = [label2id[l] for l in test_labels]
    
    # Build vocabulary
    vocab = Vocabulary(max_size=50000, min_freq=2)
    vocab.build(train_texts)
    
    # Create datasets
    train_dataset = TextDataset(train_texts, train_labels_int, vocab)
    val_dataset = TextDataset(val_texts, val_labels_int, vocab)
    test_dataset = TextDataset(test_texts, test_labels_int, vocab)
    
    train_loader = DataLoader(train_dataset, batch_size=64, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=128, shuffle=False)
    test_loader = DataLoader(test_dataset, batch_size=128, shuffle=False)
    
    # Create model
    num_classes = len(all_labels)
    
    if args.model == 'bilstm':
        model = BiLSTMClassifier(len(vocab), num_classes=num_classes)
    elif args.model == 'cnn':
        model = CNNClassifier(len(vocab), num_classes=num_classes)
    else:
        model = CNNBiLSTMClassifier(len(vocab), num_classes=num_classes)
    
    logger.info(f"Model: {args.model}, Parameters: {sum(p.numel() for p in model.parameters()):,}")
    
    # Output directory
    exp_name = f"{args.model}_{args.dataset}_{'balanced' if args.balanced else 'no_weight'}"
    output_dir = Path(config['project']['output_dir']) / 'dl_experiments' / exp_name
    
    # Train
    trainer = DLTrainer(model, device, config, str(output_dir))
    train_results = trainer.train(
        train_loader, val_loader, train_labels_int,
        use_class_weights=args.balanced
    )
    
    # Test
    test_metrics = trainer.evaluate(test_loader)
    
    # Save results
    results = {
        'experiment_name': exp_name,
        'model_type': args.model,
        'dataset': args.dataset,
        'use_class_weight': args.balanced,
        'training': train_results,
        'test': {
            'accuracy': test_metrics['accuracy'],
            'macro_f1': test_metrics['macro_f1'],
            'weighted_f1': test_metrics['weighted_f1']
        },
        'num_classes': num_classes,
        'vocab_size': len(vocab),
        'timestamp': datetime.now().isoformat()
    }
    
    with open(output_dir / 'results.json', 'w') as f:
        json.dump(results, f, indent=2)
    
    logger.info(f"\nResults: Acc={test_metrics['accuracy']:.4f}, F1={test_metrics['macro_f1']:.4f}")
    logger.info(f"Saved to: {output_dir}")


if __name__ == '__main__':
    main()
