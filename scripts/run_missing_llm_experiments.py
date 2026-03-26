#!/usr/bin/env python3
"""
Run Missing LLM Experiments
This script runs all the missing LLM experiments identified in the review.

Missing experiments:
1. Sentiment: ALLaM-7B, AceGPT-7B, BLOOMZ-7B (zero-shot + few-shot)
2. Binary QADI: JAIS-13B few-shot
3. Binary NADI: JAIS-13B few-shot
"""

import os
import json
import torch
import random
import numpy as np
from datetime import datetime
from pathlib import Path
from collections import Counter
from tqdm import tqdm

from transformers import AutoModelForCausalLM, AutoTokenizer
from sklearn.metrics import f1_score, accuracy_score, classification_report, confusion_matrix

import warnings
warnings.filterwarnings("ignore")

# ============================================
# CONFIGURATION
# ============================================

RANDOM_SEED = 42
random.seed(RANDOM_SEED)
np.random.seed(RANDOM_SEED)

# Models to run for sentiment (missing)
SENTIMENT_MODELS = {
    "allam-7b": "humain-ai/ALLaM-7B-Instruct-preview",
    "acegpt-7b": "FreedomIntelligence/AceGPT-7B-chat",
    "bloomz-7b": "bigscience/bloomz-7b1",
}

# Models to run for binary few-shot (missing)
BINARY_MODELS_FEWSHOT = {
    "jais-13b": "inceptionai/jais-13b-chat",
}

SENTIMENT_LABELS = ["NEGATIVE", "OBJECTIVE", "POSITIVE"]
BINARY_LABELS = ["ARA", "SD"]

# ============================================
# PROMPTS - SENTIMENT
# ============================================

SENTIMENT_ZERO_SHOT = """Classify the sentiment of the following Arabic text.
The sentiment must be one of: POSITIVE, NEGATIVE, or OBJECTIVE.

Text: {text}

Answer with ONLY one word (POSITIVE, NEGATIVE, or OBJECTIVE):"""

SENTIMENT_FEW_SHOT = """Classify the sentiment of Arabic text.
The sentiment must be one of: POSITIVE, NEGATIVE, or OBJECTIVE.

Examples:
{examples}

Now classify this text:
Text: {text}

Answer with ONLY one word (POSITIVE, NEGATIVE, or OBJECTIVE):"""

# Arabic prompts for Arabic-focused models
SENTIMENT_ZERO_SHOT_AR = """صنف المشاعر في النص العربي التالي.
المشاعر يجب أن تكون: إيجابي (POSITIVE) أو سلبي (NEGATIVE) أو محايد (OBJECTIVE).

النص: {text}

أجب بكلمة واحدة فقط (POSITIVE أو NEGATIVE أو OBJECTIVE):"""

SENTIMENT_FEW_SHOT_AR = """صنف المشاعر في النص العربي.
المشاعر: POSITIVE (إيجابي)، NEGATIVE (سلبي)، OBJECTIVE (محايد).

أمثلة:
{examples}

الآن صنف هذا النص:
النص: {text}

أجب بكلمة واحدة فقط (POSITIVE أو NEGATIVE أو OBJECTIVE):"""

# ============================================
# PROMPTS - BINARY
# ============================================

BINARY_FEW_SHOT_JAIS = """### Instruction:
صنف النصوص إلى SD (سوداني) أو ARA (عربي آخر).

أمثلة:
{examples}

النص: {text}
أجب بـ SD أو ARA فقط.

### Response:"""

# ============================================
# HELPER FUNCTIONS
# ============================================

def log(message, level="INFO"):
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    print(f"[{timestamp}] [{level}] {message}")

def load_json(filepath):
    """Load JSON file"""
    with open(filepath, 'r', encoding='utf-8') as f:
        return json.load(f)

def save_json(data, filepath):
    """Save JSON file"""
    with open(filepath, 'w', encoding='utf-8') as f:
        json.dump(data, f, indent=2, ensure_ascii=False)

def parse_sentiment_output(output):
    """Parse LLM output to sentiment label"""
    output = output.strip().upper()
    
    for label in SENTIMENT_LABELS:
        if label in output:
            return label
    
    if "NEG" in output or "سلب" in output:
        return "NEGATIVE"
    if "POS" in output or "إيجاب" in output:
        return "POSITIVE"
    if "OBJ" in output or "NEUT" in output or "محايد" in output:
        return "OBJECTIVE"
    
    return None

def parse_binary_output(output, model_name=""):
    """Parse LLM output to binary label"""
    output_upper = output.strip().upper()
    output_orig = output.strip()
    
    if output_upper == "SD" or output_upper.startswith("SD"):
        return "SD"
    if output_upper == "ARA" or output_upper.startswith("ARA"):
        return "ARA"
    
    if "SD" in output_upper and "ARA" not in output_upper:
        return "SD"
    if "ARA" in output_upper and "SD" not in output_upper:
        return "ARA"
    
    # Arabic keywords
    if "سودان" in output_orig or "سوداني" in output_orig:
        return "SD"
    
    return None

def get_sentiment_examples(train_data, n_per_class=2, use_arabic=False):
    """Get balanced few-shot examples for sentiment"""
    examples = []
    
    for label in SENTIMENT_LABELS:
        label_samples = [x for x in train_data if x['label'] == label]
        label_samples.sort(key=lambda x: len(x['text']))
        selected = label_samples[:n_per_class]
        examples.extend(selected)
    
    random.shuffle(examples)
    
    formatted = []
    for ex in examples:
        if use_arabic:
            formatted.append(f"النص: {ex['text'][:200]}\nالمشاعر: {ex['label']}")
        else:
            formatted.append(f"Text: {ex['text'][:200]}\nSentiment: {ex['label']}")
    
    return "\n\n".join(formatted)

def get_binary_examples(train_data, n_per_class=3):
    """Get balanced few-shot examples for binary"""
    sd_examples = [x for x in train_data if x['label'] == 'SD']
    ara_examples = [x for x in train_data if x['label'] == 'ARA']
    
    random.shuffle(sd_examples)
    random.shuffle(ara_examples)
    
    examples = sd_examples[:n_per_class] + ara_examples[:n_per_class]
    random.shuffle(examples)
    
    formatted = []
    for ex in examples:
        formatted.append(f"النص: {ex['text'][:80]}\nالجواب: {ex['label']}")
    
    return "\n\n".join(formatted)

# ============================================
# SENTIMENT EVALUATION
# ============================================

def evaluate_sentiment(model_name, model_path, test_data, train_data, output_dir):
    """Evaluate model on sentiment task (zero-shot and few-shot)"""
    
    log(f"{'='*60}")
    log(f"SENTIMENT: {model_name}")
    log(f"{'='*60}")
    
    results = []
    
    # Determine if we should use Arabic prompts
    use_arabic = model_name in ["allam-7b", "acegpt-7b", "jais-13b"]
    
    # Prepare few-shot examples
    few_shot_examples = get_sentiment_examples(train_data, n_per_class=2, use_arabic=use_arabic)
    
    try:
        log(f"Loading {model_name}...")
        tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
        model = AutoModelForCausalLM.from_pretrained(
            model_path,
            torch_dtype=torch.float16,
            device_map="auto",
            trust_remote_code=True,
            load_in_4bit=True  # Use 4-bit quantization to save memory
        )
        
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token
        
        model.eval()
        log(f"Model loaded successfully (4-bit quantization)")
        
        for method in ["zero-shot", "few-shot"]:
            log(f"\nEvaluating {method}...")
            start_time = datetime.now()
            
            predictions = []
            labels = []
            parse_failures = 0
            
            for sample in tqdm(test_data, desc=f"{model_name} {method}"):
                text = sample['text'][:500]
                true_label = sample['label']
                
                # Create prompt
                if method == "zero-shot":
                    if use_arabic:
                        prompt = SENTIMENT_ZERO_SHOT_AR.format(text=text)
                    else:
                        prompt = SENTIMENT_ZERO_SHOT.format(text=text)
                else:
                    if use_arabic:
                        prompt = SENTIMENT_FEW_SHOT_AR.format(examples=few_shot_examples, text=text)
                    else:
                        prompt = SENTIMENT_FEW_SHOT.format(examples=few_shot_examples, text=text)
                
                # Generate
                inputs = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=2048)
                inputs = {k: v.to(model.device) for k, v in inputs.items()}
                
                with torch.no_grad():
                    outputs = model.generate(
                        **inputs,
                        max_new_tokens=20,
                        temperature=0.1,
                        do_sample=False,
                        pad_token_id=tokenizer.pad_token_id,
                    )
                
                generated = tokenizer.decode(
                    outputs[0][inputs['input_ids'].shape[1]:],
                    skip_special_tokens=True
                )
                
                pred_label = parse_sentiment_output(generated)
                
                if pred_label is None:
                    parse_failures += 1
                    pred_label = "NEGATIVE"  # Default
                
                predictions.append(pred_label)
                labels.append(true_label)
            
            eval_time = (datetime.now() - start_time).total_seconds()
            
            # Calculate metrics
            label_to_id = {l: i for i, l in enumerate(SENTIMENT_LABELS)}
            y_true = [label_to_id[l] for l in labels]
            y_pred = [label_to_id[l] for l in predictions]
            
            result = {
                'model_name': model_name,
                'model_path': model_path,
                'method': method,
                'timestamp': datetime.now().isoformat(),
                'accuracy': float(accuracy_score(y_true, y_pred)),
                'macro_f1': float(f1_score(y_true, y_pred, average='macro')),
                'weighted_f1': float(f1_score(y_true, y_pred, average='weighted')),
                'eval_time_seconds': eval_time,
                'eval_time_minutes': eval_time / 60,
                'parse_failures': parse_failures,
                'parse_rate': 1 - (parse_failures / len(test_data)),
                'total_samples': len(test_data),
                'confusion_matrix': confusion_matrix(y_true, y_pred).tolist(),
                'classification_report': classification_report(y_true, y_pred, target_names=SENTIMENT_LABELS, output_dict=True),
                'status': 'success'
            }
            
            # Per-class F1
            f1_per_class = f1_score(y_true, y_pred, average=None)
            result['f1_negative'] = float(f1_per_class[0])
            result['f1_objective'] = float(f1_per_class[1])
            result['f1_positive'] = float(f1_per_class[2])
            
            results.append(result)
            
            log(f"  Accuracy:   {result['accuracy']:.4f}")
            log(f"  Macro-F1:   {result['macro_f1']:.4f}")
            log(f"  Parse Rate: {result['parse_rate']:.4f}")
            log(f"  Time:       {result['eval_time_minutes']:.2f} min")
        
        # Clean up
        del model, tokenizer
        torch.cuda.empty_cache()
        
    except Exception as e:
        log(f"ERROR: {e}", "ERROR")
        import traceback
        traceback.print_exc()
        
        for method in ["zero-shot", "few-shot"]:
            results.append({
                'model_name': model_name,
                'model_path': model_path,
                'method': method,
                'timestamp': datetime.now().isoformat(),
                'status': 'error',
                'error': str(e)
            })
    
    return results

# ============================================
# BINARY EVALUATION
# ============================================

def evaluate_binary_fewshot(model_name, model_path, test_data, train_data, output_dir, dataset_name):
    """Evaluate model on binary task (few-shot only)"""
    
    log(f"{'='*60}")
    log(f"BINARY {dataset_name}: {model_name} few-shot")
    log(f"{'='*60}")
    
    try:
        log(f"Loading {model_name}...")
        tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
        model = AutoModelForCausalLM.from_pretrained(
            model_path,
            torch_dtype=torch.float16,
            device_map="auto",
            trust_remote_code=True,
            load_in_4bit=True
        )
        
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token
        
        model.eval()
        log(f"Model loaded successfully")
        
        # Prepare examples
        examples_text = get_binary_examples(train_data, n_per_class=3)
        
        start_time = datetime.now()
        
        predictions = []
        labels = []
        parse_failures = 0
        
        for item in tqdm(test_data, desc=f"{model_name} few-shot"):
            text = item['text'][:300]
            
            prompt = BINARY_FEW_SHOT_JAIS.format(examples=examples_text, text=text)
            
            inputs = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=1024)
            inputs = {k: v.to(model.device) for k, v in inputs.items()}
            
            with torch.no_grad():
                outputs = model.generate(
                    **inputs,
                    max_new_tokens=10,
                    do_sample=False,
                    pad_token_id=tokenizer.pad_token_id,
                    use_cache=False  # Jais needs this
                )
            
            response = tokenizer.decode(outputs[0][inputs['input_ids'].shape[1]:], skip_special_tokens=True)
            pred = parse_binary_output(response, model_name)
            
            if pred is None:
                parse_failures += 1
                pred = "ARA"
            
            predictions.append(pred)
            labels.append(item['label'])
        
        eval_time = (datetime.now() - start_time).total_seconds()
        
        # Calculate metrics
        label_to_id = {"ARA": 0, "SD": 1}
        y_true = [label_to_id[l] for l in labels]
        y_pred = [label_to_id[l] for l in predictions]
        
        result = {
            'model_name': model_name,
            'model_path': model_path,
            'method': 'few-shot',
            'num_examples': 6,
            'eval_time_seconds': eval_time,
            'eval_time_minutes': eval_time / 60,
            'test_samples': len(test_data),
            'parse_failures': parse_failures,
            'parse_rate': (len(test_data) - parse_failures) / len(test_data) * 100,
            'metrics': {
                'accuracy': float(accuracy_score(y_true, y_pred)),
                'f1_macro': float(f1_score(y_true, y_pred, average='macro')),
                'f1_ARA': float(f1_score(y_true, y_pred, average=None)[0]),
                'f1_SD': float(f1_score(y_true, y_pred, average=None)[1]),
            },
            'classification_report': classification_report(y_true, y_pred, target_names=["ARA", "SD"], output_dict=True),
            'confusion_matrix': confusion_matrix(y_true, y_pred).tolist(),
            'timestamp': datetime.now().isoformat(),
            'status': 'success'
        }
        
        log(f"  Accuracy:   {result['metrics']['accuracy']:.4f}")
        log(f"  F1 Macro:   {result['metrics']['f1_macro']:.4f}")
        log(f"  F1 SD:      {result['metrics']['f1_SD']:.4f}")
        log(f"  Parse Rate: {result['parse_rate']:.1f}%")
        log(f"  Time:       {result['eval_time_minutes']:.2f} min")
        
        # Clean up
        del model, tokenizer
        torch.cuda.empty_cache()
        
        return result
        
    except Exception as e:
        log(f"ERROR: {e}", "ERROR")
        import traceback
        traceback.print_exc()
        
        return {
            'model_name': model_name,
            'model_path': model_path,
            'method': 'few-shot',
            'status': 'error',
            'error': str(e),
            'timestamp': datetime.now().isoformat()
        }

# ============================================
# MAIN
# ============================================

def main():
    log("="*60)
    log("RUNNING MISSING LLM EXPERIMENTS")
    log(f"Started: {datetime.now().isoformat()}")
    log("="*60)
    
    # ========================================
    # 1. SENTIMENT EXPERIMENTS
    # ========================================
    log("\n" + "="*60)
    log("PART 1: SENTIMENT EXPERIMENTS")
    log("Missing: ALLaM-7B, AceGPT-7B, BLOOMZ-7B")
    log("="*60)
    
    # Load sentiment data
    sentiment_dir = Path("data/splits/Sudanese-Sentiment")
    sentiment_output = Path("results/sentiment_bert_llm_comparison")
    sentiment_output.mkdir(parents=True, exist_ok=True)
    
    if sentiment_dir.exists():
        train_data = load_json(sentiment_dir / "train.json")
        test_data = load_json(sentiment_dir / "test.json")
        log(f"Loaded sentiment data: {len(train_data)} train, {len(test_data)} test")
        
        # Load existing results
        existing_results = []
        results_file = sentiment_output / "llm_results.json"
        if results_file.exists():
            existing_results = load_json(results_file)
            log(f"Loaded {len(existing_results)} existing results")
        
        # Run missing models
        for model_name, model_path in SENTIMENT_MODELS.items():
            # Check if already done
            already_done = [r for r in existing_results 
                          if r.get('model_name') == model_name and r.get('status') == 'success']
            if len(already_done) >= 2:  # Both zero-shot and few-shot
                log(f"Skipping {model_name} - already completed")
                continue
            
            new_results = evaluate_sentiment(model_name, model_path, test_data, train_data, sentiment_output)
            
            # Remove old failed results for this model
            existing_results = [r for r in existing_results if r.get('model_name') != model_name]
            existing_results.extend(new_results)
            
            # Save
            save_json(existing_results, results_file)
            log(f"Results saved to {results_file}")
    else:
        log(f"Sentiment data not found at {sentiment_dir}", "WARN")
    
    # ========================================
    # 2. BINARY QADI FEW-SHOT (JAIS-13B)
    # ========================================
    log("\n" + "="*60)
    log("PART 2: BINARY QADI FEW-SHOT (JAIS-13B)")
    log("="*60)
    
    binary_dir = Path("data/splits/Binary-Classification-Balanced")
    qadi_output = Path("results/binary_classification/QADI-Binary-LLM")
    qadi_output.mkdir(parents=True, exist_ok=True)
    
    qadi_train_file = binary_dir / "QADI-Binary_train.json"
    qadi_test_file = binary_dir / "QADI-Binary_test.json"
    
    if qadi_train_file.exists() and qadi_test_file.exists():
        train_data = load_json(qadi_train_file)
        test_data = load_json(qadi_test_file)
        log(f"Loaded QADI data: {len(train_data)} train, {len(test_data)} test")
        
        for model_name, model_path in BINARY_MODELS_FEWSHOT.items():
            result_dir = qadi_output / f"{model_name}_few-shot"
            result_file = result_dir / "results.json"
            
            if result_file.exists():
                existing = load_json(result_file)
                if existing.get('status') == 'success':
                    log(f"Skipping {model_name} QADI few-shot - already completed")
                    continue
            
            result = evaluate_binary_fewshot(model_name, model_path, test_data, train_data, qadi_output, "QADI")
            
            result_dir.mkdir(parents=True, exist_ok=True)
            save_json(result, result_file)
            log(f"Results saved to {result_file}")
    else:
        log(f"QADI Binary data not found", "WARN")
    
    # ========================================
    # 3. BINARY NADI FEW-SHOT (JAIS-13B)
    # ========================================
    log("\n" + "="*60)
    log("PART 3: BINARY NADI FEW-SHOT (JAIS-13B)")
    log("="*60)
    
    nadi_output = Path("results/binary_classification/NADI-Binary-LLM")
    nadi_output.mkdir(parents=True, exist_ok=True)
    
    nadi_train_file = binary_dir / "NADI-Binary_train.json"
    nadi_test_file = binary_dir / "NADI-Binary_test.json"
    
    if nadi_train_file.exists() and nadi_test_file.exists():
        train_data = load_json(nadi_train_file)
        test_data = load_json(nadi_test_file)
        log(f"Loaded NADI data: {len(train_data)} train, {len(test_data)} test")
        
        for model_name, model_path in BINARY_MODELS_FEWSHOT.items():
            result_dir = nadi_output / f"{model_name}_few-shot"
            result_file = result_dir / "results.json"
            
            if result_file.exists():
                existing = load_json(result_file)
                if existing.get('status') == 'success':
                    log(f"Skipping {model_name} NADI few-shot - already completed")
                    continue
            
            result = evaluate_binary_fewshot(model_name, model_path, test_data, train_data, nadi_output, "NADI")
            
            result_dir.mkdir(parents=True, exist_ok=True)
            save_json(result, result_file)
            log(f"Results saved to {result_file}")
    else:
        log(f"NADI Binary data not found", "WARN")
    
    # ========================================
    # SUMMARY
    # ========================================
    log("\n" + "="*60)
    log("ALL MISSING EXPERIMENTS COMPLETED")
    log(f"Finished: {datetime.now().isoformat()}")
    log("="*60)


if __name__ == "__main__":
    main()
