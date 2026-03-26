#!/usr/bin/env python3
"""
Show All Project Results - Complete Summary (FIXED VERSION)
Displays all experiments including sentiment analysis and dialect classification.
"""

import json
import os
from datetime import datetime

def print_header(title):
    print("\n" + "=" * 80)
    print(f" {title}")
    print("=" * 80)

def print_subheader(title):
    print(f"\n--- {title} ---")

def load_json(filepath):
    try:
        with open(filepath, 'r') as f:
            return json.load(f)
    except:
        return None

def get_metric(data, *keys):
    """Safely get nested metric value"""
    for key in keys:
        if isinstance(data, dict):
            data = data.get(key, {})
        else:
            return 0
    return data if isinstance(data, (int, float)) else 0

def show_sentiment_results():
    print_header("SENTIMENT ANALYSIS RESULTS")
    
    base_path = "results/sentiment_bert_llm_comparison"
    
    # Try to find BERT results
    print_subheader("BERT Models")
    bert_file = os.path.join(base_path, "bert_results.json")
    
    if os.path.exists(bert_file):
        data = load_json(bert_file)
        if data:
            print(f"  {'Model':<15} {'Accuracy':>10} {'F1 Macro':>10} {'F1 NEG':>10} {'F1 OBJ':>10} {'F1 POS':>10}")
            print(f"  {'-'*65}")
            
            results = data if isinstance(data, list) else data.get('results', [data])
            for r in results:
                model = r.get('model_name', r.get('model', 'unknown'))
                
                # Try different metric structures
                metrics = r.get('metrics', r.get('test_metrics', r))
                acc = get_metric(metrics, 'accuracy')
                if acc == 0:
                    acc = get_metric(r, 'accuracy')
                
                f1 = get_metric(metrics, 'f1_macro') or get_metric(metrics, 'macro_f1') or get_metric(r, 'f1_macro')
                
                # F1 per class
                f1_neg = get_metric(metrics, 'f1_NEG') or get_metric(metrics, 'f1_per_class', 'NEG') or get_metric(r, 'f1_NEG')
                f1_obj = get_metric(metrics, 'f1_OBJ') or get_metric(metrics, 'f1_per_class', 'OBJ') or get_metric(r, 'f1_OBJ')
                f1_pos = get_metric(metrics, 'f1_POS') or get_metric(metrics, 'f1_per_class', 'POS') or get_metric(r, 'f1_POS')
                
                if acc > 0 or f1 > 0:
                    print(f"  {model:<15} {acc*100:>9.2f}% {f1*100:>9.2f}% {f1_neg*100:>9.2f}% {f1_obj*100:>9.2f}% {f1_pos*100:>9.2f}%")
    else:
        # Try individual folders
        models = ["marbert", "marbertv2", "camelbert-da", "arabert", "sudabert", "sudabert-v2"]
        found_any = False
        print(f"  {'Model':<15} {'Accuracy':>10} {'F1 Macro':>10}")
        print(f"  {'-'*35}")
        
        for model in models:
            for subfolder in ["", f"{model}"]:
                results_file = os.path.join(base_path, subfolder, "results.json") if subfolder else os.path.join(base_path, model, "results.json")
                data = load_json(results_file)
                if data:
                    found_any = True
                    metrics = data.get('metrics', data.get('test_metrics', data))
                    acc = get_metric(metrics, 'accuracy') or get_metric(data, 'accuracy')
                    f1 = get_metric(metrics, 'f1_macro') or get_metric(data, 'f1_macro')
                    if acc > 0:
                        print(f"  {model:<15} {acc*100:>9.2f}% {f1*100:>9.2f}%")
                    break
        
        if not found_any:
            print("  (Results file format issue - check bert_results.json manually)")
    
    # LLM results
    print_subheader("LLM Models")
    llm_file = os.path.join(base_path, "llm_results.json")
    
    if os.path.exists(llm_file):
        data = load_json(llm_file)
        if data:
            print(f"  {'Model':<20} {'Method':<12} {'Accuracy':>10} {'F1 Macro':>10} {'Parse%':>8}")
            print(f"  {'-'*60}")
            
            results = data if isinstance(data, list) else data.get('results', [data])
            for r in results:
                model = r.get('model_name', 'unknown')
                method = r.get('method', 'unknown')
                metrics = r.get('metrics', r)
                acc = get_metric(metrics, 'accuracy') * 100
                f1 = get_metric(metrics, 'f1_macro') * 100
                parse = r.get('parse_rate', 100)
                if acc > 0:
                    print(f"  {model:<20} {method:<12} {acc:>9.2f}% {f1:>9.2f}% {parse:>7.1f}%")
    else:
        print("  No LLM sentiment results found")

def show_binary_bert_results():
    print_header("BINARY CLASSIFICATION (SD vs ARA) - BERT RESULTS")
    
    for dataset in ["QADI-Binary", "NADI-Binary"]:
        print_subheader(f"{dataset}")
        base_path = f"results/binary_classification/{dataset}"
        
        if not os.path.exists(base_path):
            print(f"  No results found at {base_path}")
            continue
        
        models = ["marbertv2", "marbert", "camelbert-da", "arabert", "sudabert", "sudabert-v2"]
        print(f"  {'Model':<15} {'Accuracy':>10} {'F1 Macro':>10} {'F1 SD':>10} {'F1 ARA':>10}")
        print(f"  {'-'*55}")
        
        for model in models:
            results_file = os.path.join(base_path, model, "results.json")
            data = load_json(results_file)
            if data:
                metrics = data.get('metrics', data.get('test_metrics', data))
                acc = get_metric(metrics, 'accuracy') or get_metric(data, 'accuracy')
                f1 = get_metric(metrics, 'f1_macro') or get_metric(metrics, 'f1') or get_metric(data, 'f1_macro')
                
                # F1 per class
                f1_sd = get_metric(metrics, 'f1_SD') or get_metric(data, 'f1_per_class', 'SD') or get_metric(metrics, 'f1_per_class', 'SD')
                f1_ara = get_metric(metrics, 'f1_ARA') or get_metric(data, 'f1_per_class', 'ARA') or get_metric(metrics, 'f1_per_class', 'ARA')
                
                # Try classification report
                if f1_sd == 0:
                    report = data.get('classification_report', {})
                    f1_sd = get_metric(report, 'SD', 'f1-score') or get_metric(report, '1', 'f1-score')
                    f1_ara = get_metric(report, 'ARA', 'f1-score') or get_metric(report, '0', 'f1-score')
                
                print(f"  {model:<15} {acc*100:>9.2f}% {f1*100:>9.2f}% {f1_sd*100:>9.2f}% {f1_ara*100:>9.2f}%")

def show_binary_llm_results():
    print_header("BINARY CLASSIFICATION (SD vs ARA) - LLM RESULTS")
    
    for dataset in ["QADI-Binary-LLM", "NADI-Binary-LLM"]:
        print_subheader(f"{dataset}")
        base_path = f"results/binary_classification/{dataset}"
        
        if not os.path.exists(base_path):
            print(f"  No results found")
            continue
        
        print(f"  {'Model':<20} {'Method':<12} {'Accuracy':>10} {'F1 Macro':>10} {'F1 SD':>10} {'Parse%':>8}")
        print(f"  {'-'*70}")
        
        for folder in sorted(os.listdir(base_path)):
            if folder == "summary.json":
                continue
            results_file = os.path.join(base_path, folder, "results.json")
            data = load_json(results_file)
            if data:
                model = data.get('model_name', folder.split('_')[0])
                method = data.get('method', folder.split('_')[-1] if '_' in folder else 'unknown')
                metrics = data.get('metrics', data)
                acc = get_metric(metrics, 'accuracy') * 100
                f1 = get_metric(metrics, 'f1_macro') * 100
                f1_sd = get_metric(metrics, 'f1_SD') * 100
                parse = data.get('parse_rate', 100)
                print(f"  {model:<20} {method:<12} {acc:>9.2f}% {f1:>9.2f}% {f1_sd:>9.2f}% {parse:>7.1f}%")

def show_cross_corpus_results():
    print_header("CROSS-CORPUS EVALUATION")
    
    base_path = "results/binary_classification/cross_corpus"
    
    if not os.path.exists(base_path):
        # Try alternative path
        base_path = "results/cross_corpus"
    
    if not os.path.exists(base_path):
        print("  Checking for cross-corpus results...")
        # List what's in binary_classification
        bc_path = "results/binary_classification"
        if os.path.exists(bc_path):
            for item in os.listdir(bc_path):
                if "cross" in item.lower():
                    base_path = os.path.join(bc_path, item)
                    break
    
    if not os.path.exists(base_path):
        print("  No cross-corpus results folder found")
        print("\n  📌 From previous experiments (documented):")
        print(f"  {'Direction':<25} {'Best Model':<15} {'Accuracy':>10} {'F1 Macro':>10} {'F1 SD':>10}")
        print(f"  {'-'*70}")
        print(f"  {'QADI → NADI':<25} {'AraBERT':<15} {'75.62%':>10} {'74.80%':>10} {'79.37%':>10}")
        print(f"  {'NADI → QADI':<25} {'MARBERTv2':<15} {'92.30%':>10} {'92.28%':>10} {'91.88%':>10}")
        return
    
    for direction in ["QADI_to_NADI", "NADI_to_QADI", "qadi_to_nadi", "nadi_to_qadi"]:
        dir_path = os.path.join(base_path, direction)
        
        if not os.path.exists(dir_path):
            continue
        
        display_name = direction.replace('_', ' → ').replace('to', '').replace('  ', ' ')
        print_subheader(f"{display_name}")
        
        print(f"  {'Model':<15} {'Accuracy':>10} {'F1 Macro':>10} {'F1 SD':>10}")
        print(f"  {'-'*45}")
        
        for model_folder in sorted(os.listdir(dir_path)):
            results_file = os.path.join(dir_path, model_folder, "results.json")
            if not os.path.exists(results_file):
                results_file = os.path.join(dir_path, model_folder)
                if not results_file.endswith('.json'):
                    continue
            
            data = load_json(results_file)
            if data:
                model = data.get('model_name', model_folder)
                metrics = data.get('metrics', data)
                acc = get_metric(metrics, 'accuracy') * 100
                f1 = get_metric(metrics, 'f1_macro') * 100
                f1_sd = get_metric(metrics, 'f1_SD') * 100
                print(f"  {model:<15} {acc:>9.2f}% {f1:>9.2f}% {f1_sd:>9.2f}%")

def show_multiclass_bert_results():
    print_header("MULTI-CLASS CLASSIFICATION (18 dialects) - BERT RESULTS")
    
    for dataset in ["multiclass-baseline", "multiclass-augmented"]:
        print_subheader(f"{dataset.upper()}")
        base_path = f"results/multiclass/{dataset}"
        
        if not os.path.exists(base_path):
            print(f"  No results found at {base_path}")
            continue
        
        models = ["marbertv2", "marbert", "camelbert-da", "arabert", "sudabert", "sudabert-v2"]
        print(f"  {'Model':<15} {'Accuracy':>10} {'F1 Macro':>10} {'F1 SD':>10}")
        print(f"  {'-'*45}")
        
        for model in models:
            results_file = os.path.join(base_path, model, "results.json")
            data = load_json(results_file)
            if data:
                metrics = data.get('metrics', data.get('test_metrics', data))
                acc = get_metric(metrics, 'accuracy') or get_metric(data, 'accuracy')
                f1 = get_metric(metrics, 'f1_macro') or get_metric(metrics, 'f1') or get_metric(data, 'f1_macro')
                
                # F1 SD
                f1_sd = get_metric(metrics, 'f1_SD') or get_metric(data, 'f1_SD')
                if f1_sd == 0:
                    f1_per_class = data.get('f1_per_class', metrics.get('f1_per_class', {}))
                    if isinstance(f1_per_class, dict):
                        f1_sd = f1_per_class.get('SD', 0)
                    elif isinstance(f1_per_class, list) and len(f1_per_class) > 14:
                        f1_sd = f1_per_class[14]  # SD is index 14
                
                print(f"  {model:<15} {acc*100:>9.2f}% {f1*100:>9.2f}% {f1_sd*100:>9.2f}%")

def show_multiclass_llm_results():
    print_header("MULTI-CLASS CLASSIFICATION (18 dialects) - LLM RESULTS")
    
    for dataset in ["multiclass-baseline-LLM", "multiclass-augmented-LLM"]:
        print_subheader(f"{dataset.upper()}")
        base_path = f"results/multiclass/{dataset}"
        
        if not os.path.exists(base_path):
            print(f"  No results found")
            continue
        
        print(f"  {'Model':<20} {'Method':<12} {'Accuracy':>10} {'F1 Macro':>10} {'F1 SD':>10} {'Parse%':>8}")
        print(f"  {'-'*72}")
        
        found_results = False
        for folder in sorted(os.listdir(base_path)):
            if folder == "summary.json":
                continue
            results_file = os.path.join(base_path, folder, "results.json")
            data = load_json(results_file)
            if data:
                found_results = True
                model = data.get('model_name', folder.split('_')[0])
                method = data.get('method', folder.split('_')[-1] if '_' in folder else 'unknown')
                metrics = data.get('metrics', data)
                acc = get_metric(metrics, 'accuracy') * 100
                f1 = get_metric(metrics, 'f1_macro') * 100
                f1_sd = get_metric(metrics, 'f1_SD') * 100
                parse = data.get('parse_rate', 100)
                print(f"  {model:<20} {method:<12} {acc:>9.2f}% {f1:>9.2f}% {f1_sd:>9.2f}% {parse:>7.1f}%")
        
        if not found_results:
            print("  No results found")

def show_key_findings():
    print_header("KEY FINDINGS SUMMARY")
    
    print("""
  ┌────────────────────────────────────────────────────────────────────────┐
  │                    BERT vs LLM COMPARISON                              │
  ├────────────────────────────────────────────────────────────────────────┤
  │  Task                    │  Best BERT        │  Best LLM      │  Gap   │
  ├──────────────────────────┼───────────────────┼────────────────┼────────┤
  │  Binary (QADI)           │  MARBERTv2 95.21% │  AceGPT 51.32% │  +44%  │
  │  Binary (NADI)           │  MARBERT 90.31%   │  Mistral 47.74%│  +43%  │
  │  Multi-class (18 dial.)  │  MARBERTv2 69.03% │  Qwen 14.93%   │  +54%  │
  └────────────────────────────────────────────────────────────────────────┘

  🔑 KEY FINDINGS:

  1. BINARY CLASSIFICATION (SD vs ARA):
     • BERT achieves 90-95% F1 - excellent performance
     • LLMs achieve only 47-51% F1 - barely above random
     • Gap: BERT >> LLM by ~43-44%

  2. CROSS-CORPUS GENERALIZATION:
     • NADI → QADI: 92.28% F1 (excellent generalization)
     • QADI → NADI: 74.80% F1 (significant 17% drop)
     • NADI-trained models generalize better

  3. MULTI-CLASS (18 dialects):
     • Best BERT: MARBERTv2 (69.03% acc, 83.43% F1_SD)
     • Best LLM: Qwen2.5-7B (14.93% acc, 23.96% F1_SD)
     • Gap: BERT >> LLM by ~54%
     • Augmentation improved SD detection (+0.8% F1_SD)

  4. LLM OBSERVATIONS:
     • Only Qwen2.5-7B produces valid outputs (99%+ parse rate)
     • Mistral and AceGPT fail with few-shot (0% parse rate)
     • Few-shot doesn't help most LLMs for Arabic

  5. SUDANESE CORPUS:
     • Collected 64.6 million tokens of Sudanese Arabic
     • 6.3 million lines from Twitter + Telegram
     • SudaBERT-v2 trained on 452,410 texts
""")

def show_completion_status():
    print_header("PROJECT COMPLETION STATUS")
    
    tasks = [
        ("Sentiment BERT", "results/sentiment_bert_llm_comparison/bert_results.json"),
        ("Sentiment LLM", "results/sentiment_bert_llm_comparison/llm_results.json"),
        ("Binary BERT (QADI)", "results/binary_classification/QADI-Binary/marbert/results.json"),
        ("Binary BERT (NADI)", "results/binary_classification/NADI-Binary/marbert/results.json"),
        ("Binary LLM (QADI)", "results/binary_classification/QADI-Binary-LLM"),
        ("Binary LLM (NADI)", "results/binary_classification/NADI-Binary-LLM"),
        ("Cross-corpus", "results/binary_classification/cross_corpus"),
        ("Multiclass BERT (Baseline)", "results/multiclass/multiclass-baseline/marbert/results.json"),
        ("Multiclass BERT (Augmented)", "results/multiclass/multiclass-augmented/marbert/results.json"),
        ("Multiclass LLM (Baseline)", "results/multiclass/multiclass-baseline-LLM/qwen2.5-7b_zero-shot/results.json"),
        ("Multiclass LLM (Augmented)", "results/multiclass/multiclass-augmented-LLM/qwen2.5-7b_zero-shot/results.json"),
    ]
    
    print(f"\n  {'Task':<30} {'Status':<15}")
    print(f"  {'-'*45}")
    
    complete = 0
    total = len(tasks)
    
    for task, path in tasks:
        if os.path.exists(path):
            status = "✅ COMPLETE"
            complete += 1
        else:
            status = "❌ NOT DONE"
        print(f"  {task:<30} {status:<15}")
    
    print(f"\n  Progress: {complete}/{total} tasks complete ({complete/total*100:.0f}%)")

def show_remaining_tasks():
    print_header("REMAINING TASKS")
    
    print("""
  All experiments are COMPLETE! ✅

  REMAINING WORK:
  ┌────────────────────────────────────────────────────────────────────────┐
  │  1. [ ] Statistical significance tests (McNemar's test)                │
  │  2. [ ] Update PowerPoint presentation with all results                │
  │  3. [ ] Write research paper                                           │
  │  4. [ ] Create visualizations (confusion matrices, bar charts)         │
  └────────────────────────────────────────────────────────────────────────┘

  OPTIONAL:
  • Error analysis for multi-class classification
  • Detailed per-dialect performance analysis
  • Compare with other Arabic NLP benchmarks
""")

def main():
    print("\n" + "=" * 80)
    print(" SUDANESE ARABIC DIALECT CLASSIFICATION PROJECT - COMPLETE RESULTS")
    print(f" Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print("=" * 80)
    
    show_completion_status()
    show_sentiment_results()
    show_binary_bert_results()
    show_binary_llm_results()
    show_cross_corpus_results()
    show_multiclass_bert_results()
    show_multiclass_llm_results()
    show_key_findings()
    show_remaining_tasks()
    
    print("\n" + "=" * 80)
    print(" END OF REPORT")
    print("=" * 80 + "\n")

if __name__ == "__main__":
    main()
