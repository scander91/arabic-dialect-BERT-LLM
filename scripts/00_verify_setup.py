#!/usr/bin/env python3
# =============================================================================
# VERIFICATION SCRIPT - Run this FIRST before any experiments
# =============================================================================
"""
This script verifies:
1. GPU availability and memory
2. Required packages installed
3. Data files exist and are readable
4. Model can be loaded from HuggingFace
5. Output directories are writable

IMPORTANT: Run this script BEFORE any experiments to catch issues early!

Author: Research Team
Date: January 2026
"""

import os
import sys
import json
from pathlib import Path
from datetime import datetime
from typing import Dict, List, Tuple

# =============================================================================
# Verification Results
# =============================================================================

class VerificationReport:
    """Track verification results."""
    
    def __init__(self):
        self.checks = []
        self.errors = []
        self.warnings = []
        
    def add_check(self, name: str, passed: bool, message: str = ""):
        status = "✅ PASS" if passed else "❌ FAIL"
        self.checks.append({
            'name': name,
            'passed': passed,
            'status': status,
            'message': message
        })
        if not passed:
            self.errors.append(f"{name}: {message}")
    
    def add_warning(self, message: str):
        self.warnings.append(message)
    
    def print_report(self):
        print("\n" + "="*70)
        print("VERIFICATION REPORT")
        print("="*70)
        
        for check in self.checks:
            print(f"{check['status']} {check['name']}")
            if check['message']:
                print(f"    └── {check['message']}")
        
        if self.warnings:
            print("\n⚠️  WARNINGS:")
            for w in self.warnings:
                print(f"    • {w}")
        
        if self.errors:
            print("\n❌ ERRORS (must fix before running):")
            for e in self.errors:
                print(f"    • {e}")
        
        print("\n" + "="*70)
        if self.errors:
            print("❌ VERIFICATION FAILED - Fix errors above before proceeding")
        else:
            print("✅ VERIFICATION PASSED - Safe to run experiments")
        print("="*70 + "\n")
        
        return len(self.errors) == 0


def check_python_version(report: VerificationReport):
    """Check Python version."""
    version = sys.version_info
    passed = version.major == 3 and version.minor >= 8
    report.add_check(
        "Python Version",
        passed,
        f"Python {version.major}.{version.minor}.{version.micro}"
    )


def check_gpu_availability(report: VerificationReport):
    """Check GPU availability and memory."""
    try:
        import torch
        
        if not torch.cuda.is_available():
            report.add_check("GPU Available", False, "CUDA not available")
            return
        
        n_gpus = torch.cuda.device_count()
        report.add_check("GPU Available", True, f"{n_gpus} GPU(s) detected")
        
        # Check each GPU
        for i in range(n_gpus):
            props = torch.cuda.get_device_properties(i)
            mem_gb = props.total_memory / 1e9
            name = props.name
            
            # We need at least 16GB for BERT training
            if mem_gb >= 16:
                report.add_check(f"GPU {i} Memory", True, f"{name}: {mem_gb:.1f} GB")
            else:
                report.add_check(f"GPU {i} Memory", False, f"{name}: {mem_gb:.1f} GB (need >= 16 GB)")
        
        # Check CUDA version
        cuda_version = torch.version.cuda
        report.add_check("CUDA Version", True, f"CUDA {cuda_version}")
        
    except ImportError:
        report.add_check("GPU Available", False, "PyTorch not installed")


def check_required_packages(report: VerificationReport):
    """Check required packages are installed."""
    required_packages = [
        ('torch', 'PyTorch'),
        ('transformers', 'Transformers'),
        ('sklearn', 'Scikit-learn'),
        ('pandas', 'Pandas'),
        ('numpy', 'NumPy'),
        ('yaml', 'PyYAML'),
        ('tqdm', 'tqdm'),
        ('matplotlib', 'Matplotlib'),
        ('seaborn', 'Seaborn'),
    ]
    
    missing = []
    
    for package, name in required_packages:
        try:
            __import__(package)
            report.add_check(f"Package: {name}", True, "")
        except ImportError:
            missing.append(name)
            report.add_check(f"Package: {name}", False, "Not installed")
    
    if missing:
        report.add_warning(f"Install missing packages: pip install {' '.join(missing)}")


def check_huggingface_token(report: VerificationReport):
    """Check HuggingFace token is set."""
    token = os.environ.get('HF_TOKEN', '')
    
    # Also check .env file
    env_file = Path('.env')
    if env_file.exists():
        with open(env_file) as f:
            for line in f:
                if line.startswith('HF_TOKEN='):
                    token = line.split('=')[1].strip()
                    break
    
    if token and token.startswith('hf_'):
        report.add_check("HuggingFace Token", True, "Token found")
    else:
        report.add_check("HuggingFace Token", False, "Token not set or invalid")
        report.add_warning("Set HF_TOKEN in .env file or environment")


def check_model_loading(report: VerificationReport):
    """Check that SudaBERT can be loaded."""
    try:
        from transformers import AutoTokenizer, AutoModel
        
        model_name = "Enigma-for-AI/bert-base-sudabert"
        
        print(f"    Loading {model_name}...")
        tokenizer = AutoTokenizer.from_pretrained(model_name)
        model = AutoModel.from_pretrained(model_name)
        
        # Verify model structure
        n_params = sum(p.numel() for p in model.parameters())
        
        report.add_check(
            "SudaBERT Loading",
            True,
            f"Loaded successfully ({n_params:,} parameters)"
        )
        
        # Test tokenization
        test_text = "السودان بلد جميل"
        tokens = tokenizer.tokenize(test_text)
        report.add_check(
            "Tokenization Test",
            len(tokens) > 0,
            f"'{test_text}' → {len(tokens)} tokens"
        )
        
        del model, tokenizer
        
    except Exception as e:
        report.add_check("SudaBERT Loading", False, str(e))


def check_data_directories(report: VerificationReport):
    """Check data directories exist and have expected files."""
    data_dir = Path('data')
    
    # Check directory structure
    expected_dirs = ['raw', 'processed', 'splits']
    
    for dir_name in expected_dirs:
        dir_path = data_dir / dir_name
        if dir_path.exists():
            report.add_check(f"Directory: data/{dir_name}", True, "Exists")
        else:
            report.add_check(f"Directory: data/{dir_name}", False, "Missing")
    
    # Check for raw data
    raw_dir = data_dir / 'raw'
    if raw_dir.exists():
        # Check for QADI
        qadi_dir = raw_dir / 'QADI'
        if qadi_dir.exists():
            files = list(qadi_dir.glob('*.json'))
            report.add_check("QADI Data", len(files) > 0, f"{len(files)} files found")
        else:
            report.add_warning("QADI data not found in data/raw/QADI/")
        
        # Check for NADI
        nadi_dir = raw_dir / 'NADI'
        if nadi_dir.exists():
            files = list(nadi_dir.glob('*.json'))
            report.add_check("NADI Data", len(files) > 0, f"{len(files)} files found")
        else:
            report.add_warning("NADI data not found in data/raw/NADI/")
        
        # Check for Sudanese text files
        sudanese_files = list(raw_dir.glob('**/*Sudanese*.txt')) + \
                        list(raw_dir.glob('**/*sudanese*.txt'))
        if sudanese_files:
            total_size = sum(f.stat().st_size for f in sudanese_files)
            report.add_check(
                "Sudanese Text Files",
                True,
                f"{len(sudanese_files)} files, {total_size/1e6:.1f} MB total"
            )
        else:
            report.add_warning("No Sudanese text files found in data/raw/")


def check_output_directories(report: VerificationReport):
    """Check output directories are writable."""
    dirs_to_check = ['models', 'results', 'logs', 'reports']
    
    for dir_name in dirs_to_check:
        dir_path = Path(dir_name)
        
        try:
            dir_path.mkdir(parents=True, exist_ok=True)
            
            # Test write
            test_file = dir_path / '.write_test'
            test_file.write_text('test')
            test_file.unlink()
            
            report.add_check(f"Directory: {dir_name}", True, "Writable")
        except Exception as e:
            report.add_check(f"Directory: {dir_name}", False, f"Not writable: {e}")


def check_disk_space(report: VerificationReport):
    """Check available disk space."""
    import shutil
    
    # Check home directory
    home = Path.home()
    total, used, free = shutil.disk_usage(home)
    
    free_gb = free / (1024**3)
    
    # Need at least 50GB for models and results
    if free_gb >= 50:
        report.add_check("Disk Space", True, f"{free_gb:.1f} GB available")
    else:
        report.add_check("Disk Space", False, f"Only {free_gb:.1f} GB available (need >= 50 GB)")


def check_config_file(report: VerificationReport):
    """Check configuration file exists and is valid."""
    config_path = Path('configs/experiment_config.yaml')
    
    if not config_path.exists():
        report.add_check("Config File", False, "configs/experiment_config.yaml not found")
        return
    
    try:
        import yaml
        with open(config_path) as f:
            config = yaml.safe_load(f)
        
        # Check required sections
        required_sections = ['project', 'hardware', 'data', 'models', 'training']
        missing = [s for s in required_sections if s not in config]
        
        if missing:
            report.add_check("Config File", False, f"Missing sections: {missing}")
        else:
            report.add_check("Config File", True, "Valid configuration")
            
    except Exception as e:
        report.add_check("Config File", False, f"Error parsing: {e}")


def run_all_checks():
    """Run all verification checks."""
    print("\n" + "="*70)
    print("🔍 RUNNING VERIFICATION CHECKS")
    print("="*70 + "\n")
    
    report = VerificationReport()
    
    print("Checking Python version...")
    check_python_version(report)
    
    print("Checking GPU availability...")
    check_gpu_availability(report)
    
    print("Checking required packages...")
    check_required_packages(report)
    
    print("Checking HuggingFace token...")
    check_huggingface_token(report)
    
    print("Checking SudaBERT model loading...")
    check_model_loading(report)
    
    print("Checking data directories...")
    check_data_directories(report)
    
    print("Checking output directories...")
    check_output_directories(report)
    
    print("Checking disk space...")
    check_disk_space(report)
    
    print("Checking configuration file...")
    check_config_file(report)
    
    # Print report
    success = report.print_report()
    
    # Save report
    report_data = {
        'timestamp': datetime.now().isoformat(),
        'success': success,
        'checks': report.checks,
        'warnings': report.warnings,
        'errors': report.errors
    }
    
    report_path = Path('reports/verification_report.json')
    report_path.parent.mkdir(parents=True, exist_ok=True)
    
    with open(report_path, 'w') as f:
        json.dump(report_data, f, indent=2)
    
    print(f"Report saved to: {report_path}")
    
    return success


if __name__ == '__main__':
    success = run_all_checks()
    sys.exit(0 if success else 1)
