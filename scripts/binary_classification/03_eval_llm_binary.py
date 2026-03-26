#!/usr/bin/env python3
"""
LLM Binary Classification Evaluation Script
Evaluates LLMs (zero-shot and few-shot) on SD vs ARA classification.

Author: Research Team
Date: January 2026
"""

import json
import os
import sys
import argparse
import random
import torch
from datetime import datetime
from collections import Counter
from sklearn.metrics import accuracy_score, f1_score, classification_report, confusion_matrix
from transformers import AutoTokenizer, AutoModelForCausalLM
import warnings
warnings.filterwarnings("ignore")

RANDOM_SEED = 42
random.seed(RANDOM_SEED)

# VERIFIED CORRECT PATHS
MODELS = {
    "allam-7b": "humain-ai/ALLaM-7B-Instruct-preview",
    "qwen2.5-7b": "Qwen/Qwen2.5-7B-Instruct",
    "mistral-7b": "mistralai/Mistral-7B-Instruct-v0.2",
    "acegpt-7b": "FreedomIntelligence/AceGPT-7B-chat",
    "bloomz-7b": "bigscience/bloomz-7b1",
    "jais-13b": "inceptionai/jais-13b-chat",
}

LABEL2ID = {"ARA": 0, "SD": 1}


def log(message, level="INFO"):
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    print(f"[{timestamp}] [{level}] {message}")
    sys.stdout.flush()


def load_dataset_json(filepath):
    with open(filepath, 'r', encoding='utf-8') as f:
        data = json.load(f)
    log(f"Loaded {len(data)} samples from {filepath}")
    return data



def create_prompt_zero_shot_jais(text):
    """Arabic prompt for Jais"""
    prompt = f"""### Instruction:
صنف النص التالي: هل هو باللهجة السودانية (SD) أم لهجة عربية أخرى (ARA)؟
النص: {text}
أجب بـ SD أو ARA فقط.

### Response:"""
    return prompt

def create_prompt_few_shot_jais(text, examples):
    """Arabic few-shot prompt for Jais"""
    example_text = ""
    for ex in examples:
        example_text += f"النص: {ex['text'][:80]}\nالجواب: {ex['label']}\n\n"
    prompt = f"""### Instruction:
صنف النصوص إلى SD (سوداني) أو ARA (عربي آخر).

أمثلة:
{example_text}
النص: {text}
أجب بـ SD أو ARA فقط.

### Response:"""
    return prompt

def create_prompt_zero_shot(text):
    prompt = f"""You are an Arabic dialect classifier. Your task is to classify Arabic text as either:
- "SD" for Sudanese Arabic dialect
- "ARA" for any other Arabic dialect (Egyptian, Saudi, Moroccan, etc.)

Text to classify: {text}

Respond with exactly one word: either "SD" or "ARA".
Answer:"""
    return prompt


def create_prompt_few_shot(text, examples):
    example_text = ""
    for ex in examples:
        example_text += f"Text: {ex['text'][:100]}\nAnswer: {ex['label']}\n\n"
    
    prompt = f"""You are an Arabic dialect classifier. Classify texts as either "SD" (Sudanese Arabic) or "ARA" (Other Arabic dialects).

Examples:
{example_text}
Now classify this text:
Text: {text}

Respond with exactly one word: either "SD" or "ARA".
Answer:"""
    return prompt


def parse_response(response, model_name=""):
    response_orig = response.strip()
    response = response_orig.upper()
    # Direct match
    if response == "SD":
        return "SD"
    if response == "ARA":
        return "ARA"
    # Check first word
    first_word = response.split()[0] if response.split() else ""
    if first_word == "SD":
        return "SD"
    if first_word == "ARA":
        return "ARA"
    # Contains check
    if "SD" in response and "ARA" not in response:
        return "SD"
    if "ARA" in response and "SD" not in response:
        return "ARA"
    # Keywords
    if "SUDANESE" in response or "SUDAN" in response:
        return "SD"
    # Arabic keywords for Jais
    if "jais" in model_name.lower():
        if "سودان" in response_orig or "سوداني" in response_orig:
            return "SD"
        if "مصر" in response_orig or "عرب" in response_orig:
            return "ARA"
    return None  # Parse failure

def evaluate_model(model_name, model_path, test_data, train_data, output_dir, gpu_id=0, method="zero-shot", num_examples=6):
    log(f"=" * 60)
    log(f"Evaluating {model_name} ({method})")
    log(f"Model path: {model_path}")
    log(f"=" * 60)
    
    os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu_id)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    log(f"Using device: {device} (GPU {gpu_id})")
    
    # Load model
    log(f"Loading model...")
    try:
        tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
        model = AutoModelForCausalLM.from_pretrained(
            model_path,
            torch_dtype=torch.float16,
            device_map="auto",
            trust_remote_code=True
        )
        
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token
        
        log(f"Model loaded successfully")
            
    except Exception as e:
        log(f"Error loading model: {e}", "ERROR")
        return None
    
    # Prepare few-shot examples if needed
    examples = []
    if method == "few-shot":
        sd_examples = [x for x in train_data if x['label'] == 'SD']
        ara_examples = [x for x in train_data if x['label'] == 'ARA']
        random.shuffle(sd_examples)
        random.shuffle(ara_examples)
        examples = sd_examples[:num_examples//2] + ara_examples[:num_examples//2]
        random.shuffle(examples)
        log(f"Using {len(examples)} few-shot examples ({num_examples//2} SD, {num_examples//2} ARA)")
    
    # Evaluate
    predictions = []
    labels = []
    parse_failures = 0
    
    log(f"Evaluating on {len(test_data)} samples...")
    start_time = datetime.now()
    
    for i, item in enumerate(test_data):
        # Use Jais-specific prompts
        if "jais" in model_name.lower():
            if method == "zero-shot":
                prompt = create_prompt_zero_shot_jais(item['text'])
            else:
                prompt = create_prompt_few_shot_jais(item['text'], examples)
        else:
            if method == "zero-shot":
                prompt = create_prompt_zero_shot(item['text'])
            else:
                prompt = create_prompt_few_shot(item['text'], examples)

        try:
            inputs = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=1024)
            inputs = {k: v.to(device) for k, v in inputs.items()}
            
            with torch.no_grad():
                gen_kwargs = {
                    "max_new_tokens": 10,
                    "do_sample": False,
                    "pad_token_id": tokenizer.pad_token_id,
                }
                # Jais needs use_cache=False to avoid bug
                if "jais" in model_name.lower():
                    gen_kwargs["use_cache"] = False
                outputs = model.generate(**inputs, **gen_kwargs)
            
            response = tokenizer.decode(outputs[0][inputs['input_ids'].shape[1]:], skip_special_tokens=True)
            pred = parse_response(response, model_name)
            
            if pred is None:
                parse_failures += 1
                pred = "ARA"  # Default to majority class on parse failure
            
            predictions.append(pred)
            labels.append(item['label'])
            
        except Exception as e:
            log(f"Error on sample {i}: {e}", "WARN")
            predictions.append("ARA")
            labels.append(item['label'])
            parse_failures += 1
        
        if (i + 1) % 200 == 0:
            elapsed = (datetime.now() - start_time).total_seconds()
            rate = (i + 1) / elapsed
            remaining = (len(test_data) - i - 1) / rate
            log(f"  Processed {i+1}/{len(test_data)} ({rate:.1f} samples/sec, ~{remaining/60:.1f} min remaining)")
    
    eval_time = (datetime.now() - start_time).total_seconds()
    log(f"Evaluation completed in {eval_time:.2f} seconds ({eval_time/60:.2f} minutes)")
    
    # Calculate metrics
    pred_ids = [LABEL2ID[p] for p in predictions]
    label_ids = [LABEL2ID[l] for l in labels]
    
    accuracy = accuracy_score(label_ids, pred_ids)
    f1_macro = f1_score(label_ids, pred_ids, average='macro')
    f1_per_class = f1_score(label_ids, pred_ids, average=None)
    report = classification_report(label_ids, pred_ids, target_names=["ARA", "SD"], output_dict=True)
    conf_matrix = confusion_matrix(label_ids, pred_ids).tolist()
    
    parse_rate = (len(test_data) - parse_failures) / len(test_data) * 100
    
    results = {
        "model_name": model_name,
        "model_path": model_path,
        "method": method,
        "num_examples": num_examples if method == "few-shot" else 0,
        "eval_time_seconds": eval_time,
        "eval_time_minutes": eval_time / 60,
        "test_samples": len(test_data),
        "parse_failures": parse_failures,
        "parse_rate": parse_rate,
        "metrics": {
            "accuracy": float(accuracy),
            "f1_macro": float(f1_macro),
            "f1_ARA": float(f1_per_class[0]),
            "f1_SD": float(f1_per_class[1]),
        },
        "classification_report": report,
        "confusion_matrix": conf_matrix,
    }
    
    # Save results
    model_output_dir = os.path.join(output_dir, f"{model_name}_{method}")
    os.makedirs(model_output_dir, exist_ok=True)
    
    results_path = os.path.join(model_output_dir, "results.json")
    with open(results_path, 'w') as f:
        json.dump(results, f, indent=2)
    
    log(f"Results saved to {results_path}")
    log(f"  Accuracy:   {accuracy:.4f}")
    log(f"  F1 Macro:   {f1_macro:.4f}")
    log(f"  F1 SD:      {f1_per_class[1]:.4f}")
    log(f"  F1 ARA:     {f1_per_class[0]:.4f}")
    log(f"  Parse Rate: {parse_rate:.1f}%")
    
    # Clean up
    del model
    torch.cuda.empty_cache()
    
    return results


def main():
    parser = argparse.ArgumentParser(description="Evaluate LLMs for binary classification")
    parser.add_argument("--dataset", type=str, required=True, choices=["qadi", "nadi"],
                        help="Dataset to evaluate on")
    parser.add_argument("--models", type=str, nargs="+", default=list(MODELS.keys()),
                        help="Models to evaluate")
    parser.add_argument("--methods", type=str, nargs="+", default=["zero-shot", "few-shot"],
                        help="Methods to use")
    parser.add_argument("--gpu", type=int, default=0, help="GPU ID")
    parser.add_argument("--output_dir", type=str, default="results/binary_classification",
                        help="Output directory")
    args = parser.parse_args()
    
    log("=" * 60)
    log("LLM BINARY CLASSIFICATION EVALUATION")
    log("=" * 60)
    log(f"Dataset: {args.dataset.upper()}-Binary")
    log(f"Models: {args.models}")
    log(f"Methods: {args.methods}")
    log(f"GPU: {args.gpu}")
    
    # Load data
    data_dir = "data/splits/Binary-Classification-Balanced"
    train_file = os.path.join(data_dir, f"{args.dataset.upper()}-Binary_train.json")
    test_file = os.path.join(data_dir, f"{args.dataset.upper()}-Binary_test.json")
    
    if not os.path.exists(train_file):
        log(f"Train file not found: {train_file}", "ERROR")
        sys.exit(1)
    if not os.path.exists(test_file):
        log(f"Test file not found: {test_file}", "ERROR")
        sys.exit(1)
    
    train_data = load_dataset_json(train_file)
    test_data = load_dataset_json(test_file)
    
    # Distribution
    test_dist = Counter([x['label'] for x in test_data])
    log(f"Test distribution: {dict(test_dist)}")
    
    output_dir = os.path.join(args.output_dir, f"{args.dataset.upper()}-Binary-LLM")
    os.makedirs(output_dir, exist_ok=True)
    
    all_results = []
    for model_name in args.models:
        if model_name not in MODELS:
            log(f"Unknown model: {model_name}", "WARN")
            continue
        
        for method in args.methods:
            results = evaluate_model(
                model_name, MODELS[model_name], 
                test_data, train_data, 
                output_dir, args.gpu, method
            )
            if results:
                all_results.append(results)
            
            torch.cuda.empty_cache()
    
    # Summary
    log("=" * 60)
    log("EVALUATION COMPLETE - SUMMARY")
    log("=" * 60)
    
    for r in all_results:
        log(f"{r['model_name']:15} ({r['method']:10}) | Acc: {r['metrics']['accuracy']:.4f} | F1: {r['metrics']['f1_macro']:.4f} | F1_SD: {r['metrics']['f1_SD']:.4f} | Parse: {r['parse_rate']:.1f}%")
    
    summary = {"results": all_results}
    summary_path = os.path.join(output_dir, "summary.json")
    with open(summary_path, 'w') as f:
        json.dump(summary, f, indent=2)
    log(f"Summary saved to {summary_path}")
    log("=" * 60)


if __name__ == "__main__":
    main()
