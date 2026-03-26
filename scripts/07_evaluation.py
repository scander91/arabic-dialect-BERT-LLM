#!/usr/bin/env python3
# =============================================================================
# Comprehensive Evaluation and Comparison Script
# =============================================================================
"""
This script:
1. Collects all experiment results
2. Generates comparison tables
3. Creates visualizations
4. Performs statistical significance tests
5. Generates final report

Author: Research Team
Date: January 2026
"""

import os
import sys
import json
import logging
import argparse
from pathlib import Path
from datetime import datetime
from typing import Dict, List, Tuple
from collections import defaultdict

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
import yaml

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


# =============================================================================
# Results Collector
# =============================================================================

class ResultsCollector:
    """Collect and organize all experiment results."""
    
    def __init__(self, results_dir: str):
        self.results_dir = Path(results_dir)
        self.all_results = []
        
    def collect_all(self) -> pd.DataFrame:
        """Collect results from all experiments."""
        logger.info("Collecting experiment results...")
        
        # ML Baselines
        ml_dir = self.results_dir / 'ml_baselines'
        if ml_dir.exists():
            self._collect_from_dir(ml_dir, 'ML')
        
        # BERT Experiments
        bert_dir = self.results_dir / 'bert_experiments'
        if bert_dir.exists():
            self._collect_from_dir(bert_dir, 'BERT')
        
        # DL Experiments
        dl_dir = self.results_dir / 'dl_experiments'
        if dl_dir.exists():
            self._collect_from_dir(dl_dir, 'DL')
        
        logger.info(f"Collected {len(self.all_results)} experiments")
        
        return pd.DataFrame(self.all_results)
    
    def _collect_from_dir(self, directory: Path, category: str):
        """Collect results from a directory."""
        for exp_dir in directory.iterdir():
            if exp_dir.is_dir():
                results_file = exp_dir / 'results.json'
                if results_file.exists():
                    try:
                        with open(results_file, 'r') as f:
                            data = json.load(f)
                        
                        result = {
                            'experiment': data.get('experiment_name', exp_dir.name),
                            'category': category,
                            'model': data.get('model', data.get('model_type', 'unknown')),
                            'dataset': data.get('dataset', 'unknown'),
                            'imbalance_strategy': data.get('imbalance_strategy', 
                                                          'balanced' if data.get('use_class_weight') else 'none'),
                            'test_accuracy': data['test']['accuracy'],
                            'test_macro_f1': data['test']['macro_f1'],
                            'test_weighted_f1': data['test'].get('weighted_f1', 0),
                            'sudan_precision': data['test'].get('sudan_metrics', {}).get('precision'),
                            'sudan_recall': data['test'].get('sudan_metrics', {}).get('recall'),
                            'sudan_f1': data['test'].get('sudan_metrics', {}).get('f1'),
                            'train_time': data.get('training', {}).get('train_time', 0),
                            'num_classes': data.get('num_classes', 0)
                        }
                        
                        self.all_results.append(result)
                    except Exception as e:
                        logger.warning(f"Error reading {results_file}: {e}")


# =============================================================================
# Statistical Analysis
# =============================================================================

class StatisticalAnalyzer:
    """Perform statistical significance tests."""
    
    @staticmethod
    def mcnemar_test(y_true: List, pred1: List, pred2: List) -> Dict:
        """
        McNemar's test for comparing two classifiers.
        
        Returns:
            Dictionary with chi2 statistic and p-value
        """
        # Create contingency table
        # b: pred1 correct, pred2 wrong
        # c: pred1 wrong, pred2 correct
        
        correct1 = [p == t for p, t in zip(pred1, y_true)]
        correct2 = [p == t for p, t in zip(pred2, y_true)]
        
        b = sum(1 for c1, c2 in zip(correct1, correct2) if c1 and not c2)
        c = sum(1 for c1, c2 in zip(correct1, correct2) if not c1 and c2)
        
        # McNemar's test
        if b + c > 0:
            chi2 = (abs(b - c) - 1) ** 2 / (b + c)
            p_value = 1 - stats.chi2.cdf(chi2, 1)
        else:
            chi2 = 0
            p_value = 1.0
        
        return {
            'chi2': chi2,
            'p_value': p_value,
            'b': b,
            'c': c,
            'significant': p_value < 0.05
        }
    
    @staticmethod
    def bootstrap_ci(scores: List, n_bootstrap: int = 1000, ci: float = 0.95) -> Tuple[float, float]:
        """
        Calculate bootstrap confidence interval.
        
        Returns:
            Tuple of (lower_bound, upper_bound)
        """
        scores = np.array(scores)
        n = len(scores)
        
        bootstrap_means = []
        for _ in range(n_bootstrap):
            sample = np.random.choice(scores, size=n, replace=True)
            bootstrap_means.append(np.mean(sample))
        
        alpha = (1 - ci) / 2
        lower = np.percentile(bootstrap_means, alpha * 100)
        upper = np.percentile(bootstrap_means, (1 - alpha) * 100)
        
        return lower, upper
    
    @staticmethod
    def wilcoxon_test(scores1: List, scores2: List) -> Dict:
        """
        Wilcoxon signed-rank test for paired samples.
        """
        stat, p_value = stats.wilcoxon(scores1, scores2)
        
        return {
            'statistic': stat,
            'p_value': p_value,
            'significant': p_value < 0.05
        }


# =============================================================================
# Visualization Generator
# =============================================================================

class VisualizationGenerator:
    """Generate visualizations for results."""
    
    def __init__(self, output_dir: str):
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
        # Set style
        plt.style.use('seaborn-v0_8-whitegrid')
        
    def plot_model_comparison(self, df: pd.DataFrame, metric: str = 'test_macro_f1'):
        """Plot comparison of different models."""
        fig, ax = plt.subplots(figsize=(12, 6))
        
        # Group by model and calculate mean
        model_means = df.groupby('model')[metric].mean().sort_values(ascending=True)
        
        colors = plt.cm.viridis(np.linspace(0.2, 0.8, len(model_means)))
        bars = ax.barh(model_means.index, model_means.values, color=colors)
        
        ax.set_xlabel(f'{metric.replace("_", " ").title()}')
        ax.set_title('Model Performance Comparison')
        
        # Add value labels
        for bar, val in zip(bars, model_means.values):
            ax.text(val + 0.01, bar.get_y() + bar.get_height()/2,
                   f'{val:.3f}', va='center')
        
        plt.tight_layout()
        plt.savefig(self.output_dir / f'model_comparison_{metric}.png', dpi=150)
        plt.close()
        
        logger.info(f"Saved: model_comparison_{metric}.png")
    
    def plot_imbalance_comparison(self, df: pd.DataFrame):
        """Plot effect of class imbalance handling."""
        fig, axes = plt.subplots(1, 2, figsize=(14, 5))
        
        # Macro F1
        ax1 = axes[0]
        pivot = df.pivot_table(
            index='model',
            columns='imbalance_strategy',
            values='test_macro_f1',
            aggfunc='mean'
        )
        pivot.plot(kind='bar', ax=ax1, width=0.8)
        ax1.set_title('Macro F1 by Imbalance Strategy')
        ax1.set_xlabel('Model')
        ax1.set_ylabel('Macro F1')
        ax1.legend(title='Strategy')
        ax1.tick_params(axis='x', rotation=45)
        
        # Sudan F1
        ax2 = axes[1]
        pivot_sudan = df.pivot_table(
            index='model',
            columns='imbalance_strategy',
            values='sudan_f1',
            aggfunc='mean'
        )
        pivot_sudan.plot(kind='bar', ax=ax2, width=0.8)
        ax2.set_title('Sudan F1 by Imbalance Strategy')
        ax2.set_xlabel('Model')
        ax2.set_ylabel('Sudan F1')
        ax2.legend(title='Strategy')
        ax2.tick_params(axis='x', rotation=45)
        
        plt.tight_layout()
        plt.savefig(self.output_dir / 'imbalance_comparison.png', dpi=150)
        plt.close()
        
        logger.info("Saved: imbalance_comparison.png")
    
    def plot_dataset_comparison(self, df: pd.DataFrame):
        """Plot comparison across datasets."""
        fig, ax = plt.subplots(figsize=(12, 6))
        
        pivot = df.pivot_table(
            index='dataset',
            columns='model',
            values='test_macro_f1',
            aggfunc='mean'
        )
        
        pivot.plot(kind='bar', ax=ax, width=0.8)
        ax.set_title('Model Performance Across Datasets')
        ax.set_xlabel('Dataset')
        ax.set_ylabel('Macro F1')
        ax.legend(title='Model', bbox_to_anchor=(1.05, 1), loc='upper left')
        ax.tick_params(axis='x', rotation=45)
        
        plt.tight_layout()
        plt.savefig(self.output_dir / 'dataset_comparison.png', dpi=150)
        plt.close()
        
        logger.info("Saved: dataset_comparison.png")
    
    def plot_sudan_performance(self, df: pd.DataFrame):
        """Plot Sudan-specific performance metrics."""
        fig, axes = plt.subplots(1, 3, figsize=(15, 5))
        
        metrics = ['sudan_precision', 'sudan_recall', 'sudan_f1']
        titles = ['Precision', 'Recall', 'F1 Score']
        
        for ax, metric, title in zip(axes, metrics, titles):
            data = df.groupby('model')[metric].mean().sort_values(ascending=True)
            data = data.dropna()
            
            colors = plt.cm.RdYlGn(np.linspace(0.2, 0.8, len(data)))
            bars = ax.barh(data.index, data.values, color=colors)
            
            ax.set_xlabel(title)
            ax.set_title(f'Sudan Dialect {title}')
            
            for bar, val in zip(bars, data.values):
                ax.text(val + 0.01, bar.get_y() + bar.get_height()/2,
                       f'{val:.3f}', va='center', fontsize=9)
        
        plt.tight_layout()
        plt.savefig(self.output_dir / 'sudan_performance.png', dpi=150)
        plt.close()
        
        logger.info("Saved: sudan_performance.png")
    
    def plot_training_time(self, df: pd.DataFrame):
        """Plot training time comparison."""
        fig, ax = plt.subplots(figsize=(10, 6))
        
        # Convert to minutes
        df['train_time_min'] = df['train_time'] / 60
        
        time_data = df.groupby('model')['train_time_min'].mean().sort_values()
        
        colors = plt.cm.coolwarm(np.linspace(0.2, 0.8, len(time_data)))
        bars = ax.barh(time_data.index, time_data.values, color=colors)
        
        ax.set_xlabel('Training Time (minutes)')
        ax.set_title('Average Training Time by Model')
        
        for bar, val in zip(bars, time_data.values):
            ax.text(val + 0.5, bar.get_y() + bar.get_height()/2,
                   f'{val:.1f}', va='center')
        
        plt.tight_layout()
        plt.savefig(self.output_dir / 'training_time.png', dpi=150)
        plt.close()
        
        logger.info("Saved: training_time.png")


# =============================================================================
# Report Generator
# =============================================================================

class ReportGenerator:
    """Generate comprehensive evaluation report."""
    
    def __init__(self, df: pd.DataFrame, output_dir: str):
        self.df = df
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
    def generate_summary_tables(self) -> Dict:
        """Generate summary tables."""
        tables = {}
        
        # Overall best
        best_idx = self.df['test_macro_f1'].idxmax()
        tables['best_overall'] = self.df.loc[best_idx].to_dict()
        
        # Best by category
        tables['best_by_category'] = {}
        for cat in self.df['category'].unique():
            cat_df = self.df[self.df['category'] == cat]
            best_idx = cat_df['test_macro_f1'].idxmax()
            tables['best_by_category'][cat] = cat_df.loc[best_idx].to_dict()
        
        # Best for Sudan
        sudan_df = self.df.dropna(subset=['sudan_f1'])
        if not sudan_df.empty:
            best_sudan_idx = sudan_df['sudan_f1'].idxmax()
            tables['best_for_sudan'] = sudan_df.loc[best_sudan_idx].to_dict()
        
        # Model comparison
        tables['model_summary'] = self.df.groupby('model').agg({
            'test_macro_f1': ['mean', 'std', 'max'],
            'sudan_f1': ['mean', 'std', 'max'],
            'train_time': 'mean'
        }).round(4).to_dict()
        
        return tables
    
    def generate_imbalance_analysis(self) -> Dict:
        """Analyze effect of class imbalance handling."""
        analysis = {}
        
        strategies = self.df['imbalance_strategy'].unique()
        
        for strategy in strategies:
            strat_df = self.df[self.df['imbalance_strategy'] == strategy]
            analysis[strategy] = {
                'mean_macro_f1': strat_df['test_macro_f1'].mean(),
                'mean_sudan_f1': strat_df['sudan_f1'].mean(),
                'n_experiments': len(strat_df)
            }
        
        # Compare strategies
        if 'none' in analysis and 'class_weights' in analysis:
            improvement = analysis['class_weights']['mean_sudan_f1'] - analysis['none']['mean_sudan_f1']
            analysis['class_weights_improvement'] = {
                'sudan_f1_improvement': improvement,
                'percentage': (improvement / analysis['none']['mean_sudan_f1']) * 100 if analysis['none']['mean_sudan_f1'] else 0
            }
        
        return analysis
    
    def generate_report(self) -> str:
        """Generate full markdown report."""
        report = []
        
        report.append("# Sudanese Arabic Dialect Classification - Evaluation Report\n")
        report.append(f"Generated: {datetime.now().isoformat()}\n")
        report.append(f"Total Experiments: {len(self.df)}\n\n")
        
        # Summary tables
        tables = self.generate_summary_tables()
        
        report.append("## Best Overall Result\n")
        best = tables['best_overall']
        report.append(f"- **Experiment**: {best['experiment']}\n")
        report.append(f"- **Model**: {best['model']}\n")
        report.append(f"- **Macro F1**: {best['test_macro_f1']:.4f}\n")
        if best.get('sudan_f1'):
            report.append(f"- **Sudan F1**: {best['sudan_f1']:.4f}\n")
        report.append("\n")
        
        # Best by category
        report.append("## Best by Category\n")
        for cat, results in tables['best_by_category'].items():
            report.append(f"\n### {cat}\n")
            report.append(f"- Model: {results['model']}\n")
            report.append(f"- Macro F1: {results['test_macro_f1']:.4f}\n")
            if results.get('sudan_f1'):
                report.append(f"- Sudan F1: {results['sudan_f1']:.4f}\n")
        
        # Imbalance analysis
        imbalance = self.generate_imbalance_analysis()
        report.append("\n## Class Imbalance Analysis\n")
        for strategy, metrics in imbalance.items():
            if isinstance(metrics, dict) and 'mean_macro_f1' in metrics:
                report.append(f"\n### {strategy}\n")
                report.append(f"- Mean Macro F1: {metrics['mean_macro_f1']:.4f}\n")
                if metrics.get('mean_sudan_f1'):
                    report.append(f"- Mean Sudan F1: {metrics['mean_sudan_f1']:.4f}\n")
        
        if 'class_weights_improvement' in imbalance:
            imp = imbalance['class_weights_improvement']
            report.append(f"\n**Class Weights Improvement**: +{imp['sudan_f1_improvement']:.4f} ({imp['percentage']:.1f}%)\n")
        
        # Top 10 results
        report.append("\n## Top 10 Results\n")
        top10 = self.df.nlargest(10, 'test_macro_f1')[
            ['experiment', 'model', 'dataset', 'test_macro_f1', 'sudan_f1', 'train_time']
        ]
        report.append(top10.to_markdown(index=False))
        report.append("\n")
        
        return "\n".join(report)
    
    def save_report(self):
        """Save all reports and data."""
        # Markdown report
        report_md = self.generate_report()
        with open(self.output_dir / 'evaluation_report.md', 'w') as f:
            f.write(report_md)
        
        # JSON summary
        tables = self.generate_summary_tables()
        imbalance = self.generate_imbalance_analysis()
        
        summary = {
            'generated_at': datetime.now().isoformat(),
            'total_experiments': len(self.df),
            'tables': tables,
            'imbalance_analysis': imbalance
        }
        
        # Convert any numpy types to Python types
        def convert_types(obj):
            if isinstance(obj, np.floating):
                return float(obj)
            elif isinstance(obj, np.integer):
                return int(obj)
            elif isinstance(obj, np.ndarray):
                return obj.tolist()
            elif isinstance(obj, dict):
                return {k: convert_types(v) for k, v in obj.items()}
            elif isinstance(obj, list):
                return [convert_types(i) for i in obj]
            return obj
        
        summary = convert_types(summary)
        
        with open(self.output_dir / 'evaluation_summary.json', 'w') as f:
            json.dump(summary, f, indent=2)
        
        # CSV of all results
        self.df.to_csv(self.output_dir / 'all_results.csv', index=False)
        
        logger.info(f"Reports saved to {self.output_dir}")


# =============================================================================
# Main
# =============================================================================

def main():
    parser = argparse.ArgumentParser(description='Generate evaluation report')
    parser.add_argument('--results_dir', type=str, default='results')
    parser.add_argument('--output_dir', type=str, default='reports')
    parser.add_argument('--config', type=str, default='configs/experiment_config.yaml')
    args = parser.parse_args()
    
    logger.info("="*70)
    logger.info("EVALUATION AND COMPARISON REPORT GENERATOR")
    logger.info("="*70)
    
    # Collect results
    collector = ResultsCollector(args.results_dir)
    df = collector.collect_all()
    
    if df.empty:
        logger.error("No results found. Run experiments first.")
        return
    
    # Generate visualizations
    viz = VisualizationGenerator(args.output_dir)
    viz.plot_model_comparison(df, 'test_macro_f1')
    viz.plot_model_comparison(df, 'test_accuracy')
    viz.plot_imbalance_comparison(df)
    viz.plot_dataset_comparison(df)
    viz.plot_sudan_performance(df)
    viz.plot_training_time(df)
    
    # Generate report
    report_gen = ReportGenerator(df, args.output_dir)
    report_gen.save_report()
    
    logger.info("\n" + "="*70)
    logger.info("EVALUATION COMPLETE!")
    logger.info(f"Reports saved to: {args.output_dir}")
    logger.info("="*70)


if __name__ == '__main__':
    main()
