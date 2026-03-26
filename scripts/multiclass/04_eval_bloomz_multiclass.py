#!/usr/bin/env python3
"""
BLOOMZ-7B Multi-class Classification Evaluation Script
BLOOMZ is multilingual and supports Arabic well.
Used in GPTAraEval (EMNLP 2023) for Arabic dialect tasks.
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
from sklearn.metrics import accuracy_score, f1_score, classification_report
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
import warnings
warnings.filterwarnings("ignore")

RANDOM_SEED = 42
random.seed(RANDOM_SEED)

# 18 Arabic dialect labels
LABELS = ["AE", "BH", "DZ", "EG", "IQ", "JO", "KW", "LB", "LY", "MA", "OM", "PL", "QA", "SA", "SD", "SY", "TN", "YE"]

LABEL_NAMES = {
    "AE": "UAE (Emirati)", "BH": "Bahrain", "DZ": "Algeria", "EG": "Egypt",
    "IQ": "Iraq", "JO": "Jordan", "KW": "Kuwait", "LB": "Lebanon",
    "LY": "Libya", "MA": "Morocco", "OM": "Oman", "PL": "Palestine",
    "QA": "Qatar", "SA": "Saudi Arabia", "SD": "Sudan", "SY": "Syria",
    "TN": "Tunisia", "YE": "Yemen"
}

def log(message, level="INFO"):
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    print(f"[{timestamp}] [{level}] {message}")
    sys.stdout.flush()

def load_dataset_json(filepath):
    with open(filepath, 'r', encoding='utf-8') as f:
        data = json.load(f)
    log(f"Loaded {len(data):,} samples from {filepath}")
    return data

def create_prompt_zero_shot(text):
    label_list = ", ".join(LABELS)
    prompt = f"""Classify the following Arabic text into one of these 18 dialect codes:
{label_list}

AE=UAE, BH=Bahrain, DZ=Algeria, EG=Egypt, IQ=Iraq, JO=Jordan, KW=Kuwait, LB=Lebanon, LY=Libya, MA=Morocco, OM=Oman, PL=Palestine, QA=Qatar, SA=Saudi Arabia, SD=Sudan, SY=Syria, TN=Tunisia, YE=Yemen

Text: {text}

The dialect code is:"""
    return prompt

def create_prompt_few_shot(text, examples):
    example_text = ""
    for ex in examples:
        example_text += f"Text: {ex['text'][:100]}\nDialect: {ex['label']}\n\n"
    
    prompt = f"""Classify Arabic text into dialect codes.

Examples:
{example_text}
Text: {text}

The dialect code is:"""
    return prompt

def get_few_shot_examples(train_data, n_per_class=1):
    """Get n examples per dialect class"""
    examples = []
    class_examples = {label: [] for label in LABELS}
    
    for item in train_data:
        label = item.get('label', item.get('dialect'))
        if label in class_examples and len(class_examples[label]) < n_per_class:
            class_examples[label].append(item)
    
    for label in LABELS:
        examples.extend(class_examples[label])
    
    return examples

def parse_prediction(response):
    """Parse model response to extract dialect code"""
    response = response.strip().upper()
    
    # Direct match
    for label in LABELS:
        if response == label:
            return label
    
    # Search in response
    for label in LABELS:
        if label in response.split():
            return label
        if response.startswith(label):
            return label
    
    # Search for country names
    response_lower = response.lower()
    for code, name in LABEL_NAMES.items():
        if name.lower() in response_lower:
            return code
        if code.lower() in response_lower:
            return code
    
    return None

def load_bloomz_model(gpu_id, use_4bit=True):
    """Load BLOOMZ-7B model with quantization"""
    model_path = "bigscience/bloomz-7b1"
    
    log(f"Loading BLOOMZ-7B from {model_path}")
    log(f"GPU: {gpu_id}, 4-bit: {use_4bit}")
    
    # Tokenizer
    tokenizer = AutoTokenizer.from_pretrained(model_path)
    
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    
    # Quantization
    if use_4bit:
        bnb_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.float16,
            bnb_4bit_use_double_quant=True
        )
    else:
        bnb_config = None
    
    # Model
    model = AutoModelForCausalLM.from_pretrained(
        model_path,
        quantization_config=bnb_config,
        device_map={"": gpu_id},
        torch_dtype=torch.float16
    )
    
    model.eval()
    log("BLOOMZ-7B loaded successfully")
    
    return model, tokenizer

def generate_response(model, tokenizer, prompt, device):
    """Generate response from BLOOMZ"""
    inputs = tokenizer(
        prompt,
        return_tensors="pt",
        truncation=True,
        max_length=2048
    ).to(device)
    
    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=20,
            do_sample=False,
            pad_token_id=tokenizer.pad_token_id,
            eos_token_id=tokenizer.eos_token_id
        )
    
    response = tokenizer.decode(
        outputs[0][inputs['input_ids'].shape[1]:],
        skip_special_tokens=True
    )
    
    return response.strip()

def evaluate(model, tokenizer, test_data, method, few_shot_examples, device):
    """Run evaluation"""
    predictions = []
    true_labels = []
    parse_failures = 0
    
    log(f"Evaluating {len(test_data):,} samples ({method})...")
    
    start_time = datetime.now()
    
    for i, item in enumerate(test_data):
        text = item.get('text', item.get('sentence', ''))[:500]
        true_label = item.get('label', item.get('dialect'))
        
        # Create prompt
        if method == "zero-shot":
            prompt = create_prompt_zero_shot(text)
        else:
            prompt = create_prompt_few_shot(text, few_shot_examples)
        
        # Generate
        response = generate_response(model, tokenizer, prompt, device)
        
        # Parse
        pred = parse_prediction(response)
        if pred is None:
            parse_failures += 1
            pred = "EG"  # Default
        
        predictions.append(pred)
        true_labels.append(true_label)
        
        # Progress
        if (i + 1) % 100 == 0:
            elapsed = (datetime.now() - start_time).total_seconds()
            rate = (i + 1) / elapsed
            remaining = (len(test_data) - i - 1) / rate / 60
            log(f"  Processed {i+1:,}/{len(test_data):,} ({rate:.1f} samples/sec, ~{remaining:.1f} min remaining)")
    
    # Metrics
    accuracy = accuracy_score(true_labels, predictions)
    f1_macro = f1_score(true_labels, predictions, average='macro', zero_division=0)
    f1_per_class = f1_score(true_labels, predictions, average=None, labels=LABELS, zero_division=0)
    
    sd_idx = LABELS.index("SD")
    f1_sd = f1_per_class[sd_idx]
    
    parse_rate = (1 - parse_failures / len(test_data)) * 100
    
    elapsed_total = (datetime.now() - start_time).total_seconds()
    log(f"Completed in {elapsed_total:.2f} seconds ({elapsed_total/60:.2f} minutes)")
    
    return {
        "accuracy": float(accuracy),
        "f1_macro": float(f1_macro),
        "f1_SD": float(f1_sd),
        "f1_per_class": {label: float(f1_per_class[i]) for i, label in enumerate(LABELS)},
        "parse_rate": float(parse_rate),
        "parse_failures": parse_failures,
        "total_samples": len(test_data)
    }

def main():
    parser = argparse.ArgumentParser(description="BLOOMZ-7B Multi-class Evaluation")
    parser.add_argument("--dataset", type=str, default="baseline", choices=["baseline", "augmented"])
    parser.add_argument("--methods", nargs="+", default=["zero-shot", "few-shot"])
    parser.add_argument("--gpu", type=int, default=1)
    parser.add_argument("--no-4bit", action="store_true")
    
    args = parser.parse_args()
    
    # Set GPU
    os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu)
    device = "cuda:0"
    
    log("=" * 60)
    log("BLOOMZ-7B MULTI-CLASS DIALECT CLASSIFICATION")
    log("=" * 60)
    log(f"Dataset: multiclass-{args.dataset}")
    log(f"Methods: {args.methods}")
    log(f"GPU: {args.gpu}")
    log(f"4-bit quantization: {not args.no_4bit}")
    
    # Paths
    if args.dataset == "baseline":
        train_path = "data/splits/Multiclass-Baseline/train.json"
        test_path = "data/splits/Multiclass-Baseline/test.json"
        output_dir = "results/multiclass/multiclass-baseline-LLM"
    else:
        train_path = "data/splits/Multiclass-Augmented/train.json"
        test_path = "data/splits/Multiclass-Augmented/test.json"
        output_dir = "results/multiclass/multiclass-augmented-LLM"
    
    os.makedirs(output_dir, exist_ok=True)
    
    # Load data
    train_data = load_dataset_json(train_path)
    test_data = load_dataset_json(test_path)
    
    # Test distribution
    dist = Counter(item.get('label') for item in test_data)
    log(f"SD samples in test: {dist.get('SD', 0)}")
    
    # Few-shot examples
    few_shot_examples = get_few_shot_examples(train_data, n_per_class=1)
    log(f"Few-shot examples: {len(few_shot_examples)}")
    
    # Load model
    log("Loading BLOOMZ-7B model...")
    model, tokenizer = load_bloomz_model(0, use_4bit=not args.no_4bit)
    
    # Results
    all_results = []
    
    for method in args.methods:
        log("=" * 60)
        log(f"Evaluating bloomz-7b ({method})")
        log("=" * 60)
        
        metrics = evaluate(model, tokenizer, test_data, method, few_shot_examples, device)
        
        result = {
            "model_name": "bloomz-7b",
            "model_path": "bigscience/bloomz-7b1",
            "method": method,
            "dataset": f"multiclass-{args.dataset}",
            "metrics": metrics,
            "parse_rate": metrics["parse_rate"],
            "timestamp": datetime.now().isoformat()
        }
        
        # Save
        result_dir = os.path.join(output_dir, f"bloomz-7b_{method}")
        os.makedirs(result_dir, exist_ok=True)
        
        with open(os.path.join(result_dir, "results.json"), 'w') as f:
            json.dump(result, f, indent=2)
        
        log(f"Results saved to {result_dir}/results.json")
        log(f"  Accuracy:   {metrics['accuracy']:.4f}")
        log(f"  F1 Macro:   {metrics['f1_macro']:.4f}")
        log(f"  F1 SD:      {metrics['f1_SD']:.4f}")
        log(f"  Parse Rate: {metrics['parse_rate']:.1f}%")
        
        all_results.append(result)
    
    # Cleanup
    del model
    del tokenizer
    gc.collect()
    torch.cuda.empty_cache()
    
    # Summary
    log("=" * 60)
    log("BLOOMZ-7B EVALUATION COMPLETE - SUMMARY")
    log("=" * 60)
    
    for r in all_results:
        m = r["metrics"]
        log(f"bloomz-7b ({r['method']:<10}) | Acc: {m['accuracy']:.4f} | F1: {m['f1_macro']:.4f} | F1_SD: {m['f1_SD']:.4f} | Parse: {m['parse_rate']:.1f}%")
    
    log("=" * 60)

if __name__ == "__main__":
    main()
