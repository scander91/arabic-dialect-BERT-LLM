#!/usr/bin/env python3
# =============================================================================
# Data Preparation Script for Sudanese Arabic Dialect Classification
# =============================================================================
"""
This script:
1. Loads all raw data files (QADI, NADI, Sudanese_txt)
2. Cleans and preprocesses the text
3. Combines and creates different dataset configurations
4. Creates train/val/test splits
5. Saves processed data with detailed statistics

Author: Research Team
Date: January 2026
"""

import os
import sys
import json
import re
import logging
from pathlib import Path
from typing import Dict, List, Optional, Tuple
from collections import Counter
from datetime import datetime

import pandas as pd
import numpy as np
import yaml
from tqdm import tqdm

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('logs/data_preparation.log'),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)


# =============================================================================
# Arabic Text Preprocessing
# =============================================================================

class ArabicPreprocessor:
    """
    Arabic text preprocessing with dialect-aware settings.
    
    IMPORTANT: We are careful NOT to over-normalize, as this can remove
    dialect-specific features that are crucial for classification.
    """
    
    def __init__(self, config: Dict):
        self.config = config
        
        # Arabic character mappings
        self.alef_variants = 'أإآا'
        self.alef_normalized = 'ا'
        
        # Compile regex patterns once
        self.url_pattern = re.compile(r'https?://\S+|www\.\S+')
        self.mention_pattern = re.compile(r'@[\w\u0600-\u06FF]+')
        self.hashtag_pattern = re.compile(r'#[\w\u0600-\u06FF]+')
        self.emoji_pattern = re.compile(
            "["
            "\U0001F600-\U0001F64F"  # Emoticons
            "\U0001F300-\U0001F5FF"  # Symbols & pictographs
            "\U0001F680-\U0001F6FF"  # Transport & map
            "\U0001F1E0-\U0001F1FF"  # Flags
            "\U00002702-\U000027B0"
            "\U000024C2-\U0001F251"
            "]+",
            flags=re.UNICODE
        )
        self.english_pattern = re.compile(r'[a-zA-Z]+')
        self.diacritics_pattern = re.compile(r'[\u064B-\u0652\u0670]')
        self.tatweel_pattern = re.compile(r'\u0640+')
        self.non_arabic_pattern = re.compile(r'[^\u0600-\u06FF\u0750-\u077F\s\d]')
        self.whitespace_pattern = re.compile(r'\s+')
        
    def preprocess(self, text: str) -> Optional[str]:
        """
        Apply all preprocessing steps to a single text.
        
        Returns None if text should be filtered out.
        """
        if not text or not isinstance(text, str):
            return None
        
        # 1. Basic cleaning (always do)
        text = text.strip()
        
        # 2. Remove URLs
        if self.config.get('remove_urls', True):
            text = self.url_pattern.sub(' ', text)
        
        # 3. Remove mentions
        if self.config.get('remove_mentions', True):
            text = self.mention_pattern.sub(' ', text)
        
        # 4. Remove or keep hashtags
        if self.config.get('remove_hashtags', False):
            text = self.hashtag_pattern.sub(' ', text)
        else:
            # Keep hashtag content, just remove the #
            text = text.replace('#', ' ')
        
        # 5. Remove emojis
        if self.config.get('remove_emojis', True):
            text = self.emoji_pattern.sub(' ', text)
        
        # 6. Arabic normalization (careful with dialects!)
        if self.config.get('normalize_alef', True):
            for char in self.alef_variants:
                text = text.replace(char, self.alef_normalized)
        
        # 7. Remove diacritics (تشكيل)
        if self.config.get('remove_diacritics', True):
            text = self.diacritics_pattern.sub('', text)
        
        # 8. Remove tatweel (ـــ)
        if self.config.get('remove_tatweel', True):
            text = self.tatweel_pattern.sub('', text)
        
        # NOTE: We deliberately do NOT normalize:
        # - ة (taa marbuta) - dialect marker!
        # - ى (alef maksura) - dialect marker!
        
        # 9. Normalize whitespace
        text = self.whitespace_pattern.sub(' ', text)
        text = text.strip()
        
        # 10. Length filtering
        min_len = self.config.get('min_length', 10)
        max_len = self.config.get('max_length', 512)
        
        if len(text) < min_len or len(text) > max_len:
            return None
        
        # 11. Check if text has sufficient Arabic content
        arabic_chars = len(re.findall(r'[\u0600-\u06FF]', text))
        total_chars = len(text.replace(' ', ''))
        
        if total_chars > 0 and arabic_chars / total_chars < 0.5:
            return None
        
        return text


# =============================================================================
# Data Loaders
# =============================================================================

class DataLoader:
    """Load data from various sources."""
    
    def __init__(self, raw_dir: str, preprocessor: ArabicPreprocessor):
        self.raw_dir = Path(raw_dir)
        self.preprocessor = preprocessor
        
    def load_json_dataset(self, filepath: str) -> pd.DataFrame:
        """Load a JSON dataset file."""
        full_path = self.raw_dir / filepath
        
        if not full_path.exists():
            logger.error(f"File not found: {full_path}")
            return pd.DataFrame()
        
        logger.info(f"Loading {full_path}...")
        
        with open(full_path, 'r', encoding='utf-8') as f:
            data = json.load(f)
        
        df = pd.DataFrame(data)
        logger.info(f"  Loaded {len(df)} samples")
        
        return df
    
    def load_sudanese_txt(self, filepath: str) -> List[str]:
        """
        Load Sudanese text file.
        These files are plain text with one sentence per line.
        """
        full_path = self.raw_dir / filepath
        
        if not full_path.exists():
            logger.error(f"File not found: {full_path}")
            return []
        
        logger.info(f"Loading {full_path}...")
        
        texts = []
        error_count = 0
        
        try:
            with open(full_path, 'r', encoding='utf-8', errors='ignore') as f:
                for i, line in enumerate(tqdm(f, desc=f"Reading {filepath}")):
                    line = line.strip()
                    if line:
                        # Preprocess immediately to save memory
                        processed = self.preprocessor.preprocess(line)
                        if processed:
                            texts.append(processed)
                        else:
                            error_count += 1
        except Exception as e:
            logger.error(f"Error reading {filepath}: {e}")
            return []
        
        logger.info(f"  Loaded {len(texts)} valid samples ({error_count} filtered out)")
        return texts
    
    def load_qadi(self, train_path: str, test_path: str) -> Tuple[pd.DataFrame, pd.DataFrame]:
        """Load QADI dataset."""
        logger.info("=" * 60)
        logger.info("Loading QADI Dataset")
        logger.info("=" * 60)
        
        train_df = self.load_json_dataset(train_path)
        test_df = self.load_json_dataset(test_path)
        
        # Verify expected columns
        expected_cols = ['text', 'label']
        for df, name in [(train_df, 'train'), (test_df, 'test')]:
            if not df.empty:
                for col in expected_cols:
                    if col not in df.columns:
                        logger.error(f"Missing column '{col}' in QADI {name}")
        
        return train_df, test_df
    
    def load_nadi(self, train_path: str, dev_path: str, test_path: str) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
        """Load NADI dataset."""
        logger.info("=" * 60)
        logger.info("Loading NADI Dataset")
        logger.info("=" * 60)
        
        train_df = self.load_json_dataset(train_path)
        dev_df = self.load_json_dataset(dev_path)
        test_df = self.load_json_dataset(test_path)
        
        return train_df, dev_df, test_df
    
    def load_all_sudanese(self, filepaths: List[str]) -> List[str]:
        """Load all Sudanese text files."""
        logger.info("=" * 60)
        logger.info("Loading Sudanese Text Files")
        logger.info("=" * 60)
        
        all_texts = []
        
        for filepath in filepaths:
            texts = self.load_sudanese_txt(filepath)
            all_texts.extend(texts)
            logger.info(f"  Total so far: {len(all_texts)}")
        
        # Remove duplicates
        original_count = len(all_texts)
        all_texts = list(set(all_texts))
        dup_count = original_count - len(all_texts)
        
        logger.info(f"Removed {dup_count} duplicates")
        logger.info(f"Total unique Sudanese texts: {len(all_texts)}")
        
        return all_texts


# =============================================================================
# Dataset Builder
# =============================================================================

class DatasetBuilder:
    """Build different dataset configurations."""
    
    def __init__(self, label_mapping: Dict, output_dir: str):
        self.label_mapping = label_mapping
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
    def map_labels(self, df: pd.DataFrame, source: str) -> pd.DataFrame:
        """Map labels to standard ISO codes."""
        df = df.copy()
        
        mapping = self.label_mapping.get(source, {})
        if mapping:
            df['label_original'] = df['label']
            df['label'] = df['label'].map(mapping)
            
            # Check for unmapped labels
            unmapped = df[df['label'].isna()]['label_original'].unique()
            if len(unmapped) > 0:
                logger.warning(f"Unmapped labels in {source}: {unmapped}")
        
        return df
    
    def preprocess_dataset(self, df: pd.DataFrame, preprocessor: ArabicPreprocessor) -> pd.DataFrame:
        """Apply preprocessing to dataset."""
        df = df.copy()
        
        logger.info(f"Preprocessing {len(df)} samples...")
        
        # Apply preprocessing
        df['text_processed'] = df['text'].apply(preprocessor.preprocess)
        
        # Remove failed preprocessing
        original_count = len(df)
        df = df.dropna(subset=['text_processed'])
        filtered_count = original_count - len(df)
        
        if filtered_count > 0:
            logger.info(f"  Filtered out {filtered_count} samples during preprocessing")
        
        df['text'] = df['text_processed']
        df = df.drop(columns=['text_processed'])
        
        return df
    
    def add_sudanese_data(
        self,
        df: pd.DataFrame,
        sudanese_texts: List[str],
        n_samples: int,
        seed: int = 42
    ) -> pd.DataFrame:
        """Add Sudanese data to existing dataset."""
        logger.info(f"Adding {n_samples} Sudanese samples...")
        
        np.random.seed(seed)
        
        # Sample from Sudanese texts
        if n_samples > len(sudanese_texts):
            logger.warning(
                f"Requested {n_samples} but only {len(sudanese_texts)} available. "
                f"Using all available."
            )
            n_samples = len(sudanese_texts)
        
        sampled_texts = np.random.choice(sudanese_texts, size=n_samples, replace=False)
        
        # Create DataFrame for Sudanese data
        sudanese_df = pd.DataFrame({
            'text': sampled_texts,
            'label': 'SD',  # All Sudanese
            'source': 'sudanese_txt'
        })
        
        # Add source column to original if not present
        if 'source' not in df.columns:
            df['source'] = df['label'].apply(lambda x: 'qadi' if x in self.label_mapping.get('qadi', {}) else 'nadi')
        
        # Combine
        combined_df = pd.concat([df, sudanese_df], ignore_index=True)
        
        logger.info(f"  Combined dataset size: {len(combined_df)}")
        
        return combined_df
    
    def create_splits(
        self,
        df: pd.DataFrame,
        test_size: float = 0.15,
        val_size: float = 0.1,
        seed: int = 42,
        stratify: bool = True
    ) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
        """Create stratified train/val/test splits."""
        from sklearn.model_selection import train_test_split
        
        logger.info("Creating train/val/test splits...")
        
        if stratify:
            # First split: train+val vs test
            train_val_df, test_df = train_test_split(
                df,
                test_size=test_size,
                random_state=seed,
                stratify=df['label']
            )
            
            # Second split: train vs val
            val_ratio = val_size / (1 - test_size)
            train_df, val_df = train_test_split(
                train_val_df,
                test_size=val_ratio,
                random_state=seed,
                stratify=train_val_df['label']
            )
        else:
            train_val_df, test_df = train_test_split(
                df,
                test_size=test_size,
                random_state=seed
            )
            
            val_ratio = val_size / (1 - test_size)
            train_df, val_df = train_test_split(
                train_val_df,
                test_size=val_ratio,
                random_state=seed
            )
        
        logger.info(f"  Train: {len(train_df)}, Val: {len(val_df)}, Test: {len(test_df)}")
        
        return train_df, val_df, test_df
    
    def compute_statistics(self, df: pd.DataFrame, name: str) -> Dict:
        """Compute dataset statistics."""
        stats = {
            'name': name,
            'total_samples': len(df),
            'n_classes': df['label'].nunique(),
            'labels': df['label'].unique().tolist(),
            'label_distribution': df['label'].value_counts().to_dict(),
            'text_length_stats': {
                'min': df['text'].str.len().min(),
                'max': df['text'].str.len().max(),
                'mean': df['text'].str.len().mean(),
                'median': df['text'].str.len().median()
            }
        }
        
        # Sudan-specific stats
        sudan_count = df[df['label'] == 'SD'].shape[0]
        stats['sudan_samples'] = sudan_count
        stats['sudan_percentage'] = sudan_count / len(df) * 100 if len(df) > 0 else 0
        
        return stats
    
    def save_dataset(
        self,
        train_df: pd.DataFrame,
        val_df: pd.DataFrame,
        test_df: pd.DataFrame,
        name: str
    ):
        """Save dataset splits to files."""
        dataset_dir = self.output_dir / name
        dataset_dir.mkdir(parents=True, exist_ok=True)
        
        # Save as JSON
        train_df.to_json(dataset_dir / 'train.json', orient='records', force_ascii=False, indent=2)
        val_df.to_json(dataset_dir / 'val.json', orient='records', force_ascii=False, indent=2)
        test_df.to_json(dataset_dir / 'test.json', orient='records', force_ascii=False, indent=2)
        
        # Also save as CSV for easy viewing
        train_df.to_csv(dataset_dir / 'train.csv', index=False)
        val_df.to_csv(dataset_dir / 'val.csv', index=False)
        test_df.to_csv(dataset_dir / 'test.csv', index=False)
        
        # Save statistics
        stats = {
            'train': self.compute_statistics(train_df, f'{name}_train'),
            'val': self.compute_statistics(val_df, f'{name}_val'),
            'test': self.compute_statistics(test_df, f'{name}_test'),
            'created_at': datetime.now().isoformat()
        }
        
        with open(dataset_dir / 'statistics.json', 'w', encoding='utf-8') as f:
            json.dump(stats, f, ensure_ascii=False, indent=2, default=str)
        
        logger.info(f"Saved dataset '{name}' to {dataset_dir}")
        
        return stats


# =============================================================================
# Main Execution
# =============================================================================

def main():
    """Main data preparation pipeline."""
    
    logger.info("=" * 70)
    logger.info("SUDANESE ARABIC DIALECT CLASSIFICATION - DATA PREPARATION")
    logger.info("=" * 70)
    logger.info(f"Started at: {datetime.now().isoformat()}")
    
    # Load configuration
    config_path = Path('configs/experiment_config.yaml')
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    
    # Initialize preprocessor
    preprocessor = ArabicPreprocessor(config['preprocessing'])
    
    # Initialize data loader
    raw_dir = config['data']['raw_dir']
    data_loader = DataLoader(raw_dir, preprocessor)
    
    # Initialize dataset builder
    builder = DatasetBuilder(
        label_mapping=config['label_mapping'],
        output_dir=config['data']['splits_dir']
    )
    
    # =========================================================================
    # Step 1: Load all data
    # =========================================================================
    logger.info("\n" + "=" * 70)
    logger.info("STEP 1: Loading all data sources")
    logger.info("=" * 70)
    
    # Load QADI
    qadi_train, qadi_test = data_loader.load_qadi(
        config['data']['qadi']['train'],
        config['data']['qadi']['test']
    )
    
    # Load NADI
    nadi_train, nadi_dev, nadi_test = data_loader.load_nadi(
        config['data']['nadi']['train'],
        config['data']['nadi']['dev'],
        config['data']['nadi']['test']
    )
    
    # Load Sudanese texts
    sudanese_texts = data_loader.load_all_sudanese(config['data']['sudanese_txt'])
    
    # =========================================================================
    # Step 2: Preprocess and map labels
    # =========================================================================
    logger.info("\n" + "=" * 70)
    logger.info("STEP 2: Preprocessing and label mapping")
    logger.info("=" * 70)
    
    # Process QADI
    if not qadi_train.empty:
        qadi_train = builder.preprocess_dataset(qadi_train, preprocessor)
        qadi_train = builder.map_labels(qadi_train, 'qadi')
    
    if not qadi_test.empty:
        qadi_test = builder.preprocess_dataset(qadi_test, preprocessor)
        qadi_test = builder.map_labels(qadi_test, 'qadi')
    
    # Process NADI
    if not nadi_train.empty:
        nadi_train = builder.preprocess_dataset(nadi_train, preprocessor)
        nadi_train = builder.map_labels(nadi_train, 'nadi')
    
    if not nadi_dev.empty:
        nadi_dev = builder.preprocess_dataset(nadi_dev, preprocessor)
        nadi_dev = builder.map_labels(nadi_dev, 'nadi')
    
    if not nadi_test.empty:
        nadi_test = builder.preprocess_dataset(nadi_test, preprocessor)
        nadi_test = builder.map_labels(nadi_test, 'nadi')
    
    # =========================================================================
    # Step 3: Create dataset configurations
    # =========================================================================
    logger.info("\n" + "=" * 70)
    logger.info("STEP 3: Creating dataset configurations")
    logger.info("=" * 70)
    
    all_stats = {}
    
    # Configuration 1: QADI Original
    if not qadi_train.empty:
        logger.info("\n--- Creating QADI-Original ---")
        qadi_combined = pd.concat([qadi_train], ignore_index=True)
        train, val, test = builder.create_splits(qadi_combined, stratify=True)
        # Use original QADI test set for fair comparison
        if not qadi_test.empty:
            test = qadi_test.copy()
        stats = builder.save_dataset(train, val, test, 'QADI-Original')
        all_stats['QADI-Original'] = stats
    
    # Configuration 2: QADI Enhanced Balanced
    if not qadi_train.empty and len(sudanese_texts) > 0:
        logger.info("\n--- Creating QADI-Enhanced-Balanced ---")
        qadi_enhanced = builder.add_sudanese_data(
            qadi_train.copy(),
            sudanese_texts,
            n_samples=15000,  # Match median class size
            seed=config['project']['seed']
        )
        train, val, test = builder.create_splits(qadi_enhanced, stratify=True)
        if not qadi_test.empty:
            test = qadi_test.copy()
        stats = builder.save_dataset(train, val, test, 'QADI-Enhanced-Balanced')
        all_stats['QADI-Enhanced-Balanced'] = stats
    
    # Configuration 3: QADI Enhanced Large
    if not qadi_train.empty and len(sudanese_texts) > 0:
        logger.info("\n--- Creating QADI-Enhanced-Large ---")
        qadi_enhanced_large = builder.add_sudanese_data(
            qadi_train.copy(),
            sudanese_texts,
            n_samples=50000,
            seed=config['project']['seed']
        )
        train, val, test = builder.create_splits(qadi_enhanced_large, stratify=True)
        if not qadi_test.empty:
            test = qadi_test.copy()
        stats = builder.save_dataset(train, val, test, 'QADI-Enhanced-Large')
        all_stats['QADI-Enhanced-Large'] = stats
    
    # Configuration 4: NADI Original
    if not nadi_train.empty:
        logger.info("\n--- Creating NADI-Original ---")
        train = nadi_train.copy()
        val = nadi_dev.copy() if not nadi_dev.empty else None
        test = nadi_test.copy() if not nadi_test.empty else None
        
        if val is None:
            train, val, test = builder.create_splits(train, stratify=True)
        
        stats = builder.save_dataset(train, val, test, 'NADI-Original')
        all_stats['NADI-Original'] = stats
    
    # Configuration 5: NADI Enhanced
    if not nadi_train.empty and len(sudanese_texts) > 0:
        logger.info("\n--- Creating NADI-Enhanced ---")
        nadi_enhanced = builder.add_sudanese_data(
            nadi_train.copy(),
            sudanese_texts,
            n_samples=1000,  # Match average class size
            seed=config['project']['seed']
        )
        train = nadi_enhanced
        val = nadi_dev.copy() if not nadi_dev.empty else None
        test = nadi_test.copy() if not nadi_test.empty else None
        
        if val is None:
            train, val, test = builder.create_splits(train, stratify=True)
        
        stats = builder.save_dataset(train, val, test, 'NADI-Enhanced')
        all_stats['NADI-Enhanced'] = stats
    
    # =========================================================================
    # Step 4: Create special Sudanese test set
    # =========================================================================
    logger.info("\n" + "=" * 70)
    logger.info("STEP 4: Creating Sudanese-specific test set")
    logger.info("=" * 70)
    
    if len(sudanese_texts) > 5000:
        # Hold out 5000 samples for Sudanese-specific testing
        np.random.seed(config['project']['seed'])
        indices = np.random.choice(len(sudanese_texts), size=5000, replace=False)
        sudanese_test = [sudanese_texts[i] for i in indices]
        
        sudanese_test_df = pd.DataFrame({
            'text': sudanese_test,
            'label': 'SD'
        })
        
        sudanese_dir = Path(config['data']['splits_dir']) / 'Sudanese-TestSet'
        sudanese_dir.mkdir(parents=True, exist_ok=True)
        sudanese_test_df.to_json(sudanese_dir / 'test.json', orient='records', force_ascii=False, indent=2)
        
        logger.info(f"Created Sudanese test set with {len(sudanese_test_df)} samples")
    
    # =========================================================================
    # Step 5: Generate final report
    # =========================================================================
    logger.info("\n" + "=" * 70)
    logger.info("STEP 5: Generating final report")
    logger.info("=" * 70)
    
    # Save comprehensive statistics
    report = {
        'generated_at': datetime.now().isoformat(),
        'raw_data_stats': {
            'qadi_train': len(qadi_train) if not qadi_train.empty else 0,
            'qadi_test': len(qadi_test) if not qadi_test.empty else 0,
            'nadi_train': len(nadi_train) if not nadi_train.empty else 0,
            'nadi_dev': len(nadi_dev) if not nadi_dev.empty else 0,
            'nadi_test': len(nadi_test) if not nadi_test.empty else 0,
            'sudanese_txt': len(sudanese_texts)
        },
        'dataset_configurations': all_stats
    }
    
    report_path = Path('reports/data_preparation_report.json')
    report_path.parent.mkdir(parents=True, exist_ok=True)
    
    with open(report_path, 'w', encoding='utf-8') as f:
        json.dump(report, f, ensure_ascii=False, indent=2, default=str)
    
    logger.info(f"\nReport saved to: {report_path}")
    
    # Print summary
    logger.info("\n" + "=" * 70)
    logger.info("SUMMARY")
    logger.info("=" * 70)
    
    for name, stats in all_stats.items():
        logger.info(f"\n{name}:")
        logger.info(f"  Train: {stats['train']['total_samples']}")
        logger.info(f"  Val:   {stats['val']['total_samples']}")
        logger.info(f"  Test:  {stats['test']['total_samples']}")
        logger.info(f"  Sudan (train): {stats['train']['sudan_samples']} ({stats['train']['sudan_percentage']:.1f}%)")
    
    logger.info("\n" + "=" * 70)
    logger.info("DATA PREPARATION COMPLETE!")
    logger.info("=" * 70)


if __name__ == '__main__':
    main()
