#!/usr/bin/env python3
"""
ALLaM-7B Evaluation for Multi-class Arabic Dialect Classification
Model: humain-ai/ALLaM-7B-Instruct-preview (Saudi Arabia's first Arabic LLM)
"""
import json
import os
import sys
import argparse
import random
import torch
import gc
from datetime import datetime
from collections import Counter
from sklearn.metrics import accuracy_score, f1_score, classification_report, confusion_matrix
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
import warnings
warnings.filterwarnings("ignore")

RANDOM_SEED = 42
random.seed(RANDOM_SEED)

# Valid dialect codes (18 classes)
VALID_DIALECTS = ['AE', 'BH', 'DZ', 'EG', 'IQ', 'JO', 'KW', 'LB', 'LY', 'MA', 'OM', 'PL', 'QA', 'SA', 'SD', 'SY', 'TN', 'YE']

DIALECT_NAMES = {
    'AE': 'الإمارات', 'BH': 'البحرين', 'DZ': 'الجزائر', 'EG': 'مصر',
    'IQ': 'العراق', 'JO': 'الأردن', 'KW': 'الكويت', 'LB': 'لبنان',
    'LY': 'ليبيا', 'MA': 'المغرب', 'OM': 'عمان', 'PL': 'فلسطين',
    'QA': 'قطر', 'SA': 'السعودية', 'SD': 'السودان', 'SY': 'سوريا',
    'TN': 'تونس', 'YE': 'اليمن'
}

DIALECT_NAMES_EN = {
    'AE': 'UAE', 'BH': 'Bahrain', 'DZ': 'Algeria', 'EG': 'Egypt',
    'IQ': 'Iraq', 'JO': 'Jordan', 'KW': 'Kuwait', 'LB': 'Lebanon',
    'LY': 'Libya', 'MA': 'Morocco', 'OM': 'Oman', 'PL': 'Palestine',
    'QA': 'Qatar', 'SA': 'Saudi', 'SD': 'Sudan', 'SY': 'Syria',
    'TN': 'Tunisia', 'YE': 'Yemen'
}

def log(message, level="INFO"):
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    print(f"[{timestamp}] [{level}] {message}")
    sys.stdout.flush()

def load_data(filepath):
    with open(filepath, 'r', encoding='utf-8') as f:
        data = json.load(f)
    return data

def create_prompt_zero_shot(text):
    """Arabic prompt for ALLaM - zero-shot"""
    dialect_list = ', '.join(VALID_DIALECTS)
    prompt = f"""صنف النص التالي إلى إحدى اللهجات العربية التالية:
{dialect_list}

النص: {text}

أجب برمز اللهجة فقط (حرفين). مثال: EG أو SA أو SD
الجواب:"""
    return prompt

def create_prompt_few_shot(text, examples):
    """Arabic prompt for ALLaM - few-shot with examples"""
    dialect_list = ', '.join(VALID_DIALECTS)
    
    example_text = ""
    for ex in examples:
        example_text += f"النص: {ex['text'][:80]}\nالجواب: {ex['label']}\n\n"
    
    prompt = f"""صنف النصوص إلى إحدى اللهجات العربية التالية:
{dialect_list}

أمثلة:
{example_text}
النص: {text}

أجب برمز اللهجة فقط (حرفين).
الجواب:"""
    return prompt

def parse_response(response):
    """Extract dialect code from model response"""
    response = response.strip().upper()
    
    # Direct match - check first
    for code in VALID_DIALECTS:
        if response == code:
            return code
    
    # Check first word
    first_word = response.split()[0] if response.split() else ""
    first_word = ''.join(c for c in first_word if c.isalpha())[:2].upper()
    if first_word in VALID_DIALECTS:
        return first_word
    
    # Check if any valid code appears at start
    for code in VALID_DIALECTS:
        if response.startswith(code):
            return code
    
    # Check if response contains exactly one valid code
    found_codes = [code for code in VALID_DIALECTS if code in response]
    if len(found_codes) == 1:
        return found_codes[0]
    
    # Arabic country name mapping
    arabic_mapping = {
        'سودان': 'SD', 'السودان': 'SD', 'سوداني': 'SD', 'السوداني': 'SD',
        'مصر': 'EG', 'مصري': 'EG', 'المصري': 'EG',
        'سعودي': 'SA', 'السعودية': 'SA', 'سعودية': 'SA',
        'اماراتي': 'AE', 'الإمارات': 'AE', 'إماراتي': 'AE',
        'بحريني': 'BH', 'البحرين': 'BH',
        'جزائري': 'DZ', 'الجزائر': 'DZ',
        'عراقي': 'IQ', 'العراق': 'IQ',
        'أردني': 'JO', 'الأردن': 'JO',
        'كويتي': 'KW', 'الكويت': 'KW',
        'لبناني': 'LB', 'لبنان': 'LB',
        'ليبي': 'LY', 'ليبيا': 'LY',
        'مغربي': 'MA', 'المغرب': 'MA',
        'عماني': 'OM', 'عمان': 'OM',
        'فلسطيني': 'PL', 'فلسطين': 'PL',
        'قطري': 'QA', 'قطر': 'QA',
        'سوري': 'SY', 'سوريا': 'SY',
        'تونسي': 'TN', 'تونس': 'TN',
        'يمني': 'YE', 'اليمن': 'YE',
    }
    
    response_lower = response.lower()
    for ar_name, code in arabic_mapping.items():
        if ar_name in response or ar_name in response_lower:
            return code
    
    return None

def evaluate_model(model, tokenizer, test_data, train_data, method, device, num_examples=18):
    """Evaluate ALLaM on test data"""
    
    # Prepare few-shot examples (one per dialect)
    examples = []
    if method == "few-shot":
        for dialect in VALID_DIALECTS:
            dialect_samples = [x for x in train_data if x['label'] == dialect]
            if dialect_samples:
                examples.append(random.choice(dialect_samples))
        log(f"Using {len(examples)} few-shot examples")
    
    predictions = []
    labels = []
    parse_failures = 0
    
    log(f"Evaluating {len(test_data)} samples ({method})...")
    start_time = datetime.now()
    
    for i, item in enumerate(test_data):
        if method == "zero-shot":
            prompt = create_prompt_zero_shot(item['text'])
        else:
            prompt = create_prompt_few_shot(item['text'], examples)
        
        # Format with chat template
        messages = [{"role": "user", "content": prompt}]
        formatted = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        
        try:
            inputs = tokenizer(formatted, return_tensors="pt", truncation=True, max_length=2048)
            inputs = {k: v.to(device) for k, v in inputs.items()}
            
            with torch.no_grad():
                outputs = model.generate(
                    **inputs,
                    max_new_tokens=10,
                    do_sample=False,
                    pad_token_id=tokenizer.eos_token_id,
                )
            
            response = tokenizer.decode(outputs[0][inputs['input_ids'].shape[1]:], skip_special_tokens=True)
            pred = parse_response(response)
            
            if pred is None:
                parse_failures += 1
                pred = "EG"  # Default to most common
            
            predictions.append(pred)
            labels.append(item['label'])
            
        except Exception as e:
            log(f"Error on sample {i}: {e}", "WARN")
            predictions.append("EG")
            labels.append(item['label'])
            parse_failures += 1
        
        if (i + 1) % 100 == 0:
            elapsed = (datetime.now() - start_time).total_seconds()
            rate = (i + 1) / elapsed
            remaining = (len(test_data) - i - 1) / rate / 60
            log(f"  {i+1}/{len(test_data)} ({rate:.1f}/sec, ~{remaining:.1f} min left)")
    
    eval_time = (datetime.now() - start_time).total_seconds()
    
    # Calculate metrics
    accuracy = accuracy_score(labels, predictions)
    f1_macro = f1_score(labels, predictions, average='macro', zero_division=0)
    f1_per_class = f1_score(labels, predictions, average=None, labels=VALID_DIALECTS, zero_division=0)
    f1_SD = f1_per_class[VALID_DIALECTS.index('SD')]
    parse_rate = (len(test_data) - parse_failures) / len(test_data) * 100
    
    results = {
        "model_name": "allam-7b",
        "model_path": "humain-ai/ALLaM-7B-Instruct-preview",
        "method": method,
        "metrics": {
            "accuracy": accuracy,
            "f1_macro": f1_macro,
            "f1_SD": f1_SD,
            "f1_per_class": {d: float(f) for d, f in zip(VALID_DIALECTS, f1_per_class)}
        },
        "parse_rate": parse_rate,
        "eval_time_minutes": eval_time / 60,
        "timestamp": datetime.now().isoformat()
    }
    
    return results

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=str, required=True, choices=["baseline", "augmented"])
    parser.add_argument("--methods", nargs="+", default=["zero-shot", "few-shot"])
    parser.add_argument("--gpu", type=int, default=0)
    args = parser.parse_args()
    
    log("=" * 60)
    log("ALLaM-7B MULTICLASS EVALUATION")
    log("=" * 60)
    log(f"Dataset: {args.dataset}")
    log(f"Methods: {args.methods}")
    log(f"GPU: {args.gpu}")
    
    os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    # Load data
    if args.dataset == "baseline":
        train_path = "data/splits/Multiclass-Baseline/train.json"
        test_path = "data/splits/Multiclass-Baseline/test.json"
        output_dir = "results/multiclass/multiclass-baseline-LLM"
    else:
        train_path = "data/splits/Multiclass-Augmented/train.json"
        test_path = "data/splits/Multiclass-Augmented/test.json"
        output_dir = "results/multiclass/multiclass-augmented-LLM"
    
    train_data = load_data(train_path)
    test_data = load_data(test_path)
    log(f"Train: {len(train_data)}, Test: {len(test_data)}")
    
    # Load model with 4-bit quantization
    log("Loading ALLaM-7B model...")
    quant_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_compute_dtype=torch.float16,
        bnb_4bit_use_double_quant=True,
        bnb_4bit_quant_type="nf4"
    )
    
    tokenizer = AutoTokenizer.from_pretrained("humain-ai/ALLaM-7B-Instruct-preview")
    model = AutoModelForCausalLM.from_pretrained(
        "humain-ai/ALLaM-7B-Instruct-preview",
        quantization_config=quant_config,
        device_map="auto",
        trust_remote_code=True
    )
    
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    
    log("Model loaded successfully")
    
    # Evaluate
    all_results = []
    for method in args.methods:
        results = evaluate_model(model, tokenizer, test_data, train_data, method, device)
        
        # Save results
        method_dir = os.path.join(output_dir, f"allam-7b_{method}")
        os.makedirs(method_dir, exist_ok=True)
        
        with open(os.path.join(method_dir, "results.json"), 'w') as f:
            json.dump(results, f, indent=2)
        
        log(f"Results saved to {method_dir}")
        log(f"  Accuracy:   {results['metrics']['accuracy']:.4f}")
        log(f"  F1 Macro:   {results['metrics']['f1_macro']:.4f}")
        log(f"  F1 SD:      {results['metrics']['f1_SD']:.4f}")
        log(f"  Parse Rate: {results['parse_rate']:.1f}%")
        
        all_results.append(results)
    
    # Cleanup
    del model
    gc.collect()
    torch.cuda.empty_cache()
    
    # Summary
    log("=" * 60)
    log("ALLaM-7B EVALUATION COMPLETE - SUMMARY")
    log("=" * 60)
    for r in all_results:
        log(f"allam-7b ({r['method']:10}) | Acc: {r['metrics']['accuracy']:.4f} | F1: {r['metrics']['f1_macro']:.4f} | F1_SD: {r['metrics']['f1_SD']:.4f} | Parse: {r['parse_rate']:.1f}%")
    log("=" * 60)

if __name__ == "__main__":
    main()
