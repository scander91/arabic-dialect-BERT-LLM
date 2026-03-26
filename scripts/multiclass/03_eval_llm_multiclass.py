#!/usr/bin/env python3
"""
LLM Multi-class Classification Evaluation Script
Evaluates LLMs (zero-shot and few-shot) on 18 Arabic dialect classification.
Uses 4-bit quantization for 16GB GPUs.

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
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
import warnings
warnings.filterwarnings("ignore")

RANDOM_SEED = 42
random.seed(RANDOM_SEED)

# Model paths
MODELS = {
    "qwen2.5-7b": "Qwen/Qwen2.5-7B-Instruct",
    "mistral-7b": "mistralai/Mistral-7B-Instruct-v0.2",
    "acegpt-7b": "FreedomIntelligence/AceGPT-7B-chat",
}

# 18 Arabic dialect labels
LABELS = ["AE", "BH", "DZ", "EG", "IQ", "JO", "KW", "LB", "LY", "MA", "OM", "PL", "QA", "SA", "SD", "SY", "TN", "YE"]
LABEL2ID = {label: i for i, label in enumerate(LABELS)}
ID2LABEL = {i: label for i, label in enumerate(LABELS)}

# Country names for prompts
LABEL_NAMES = {
    "AE": "UAE (Emirati)",
    "BH": "Bahrain",
    "DZ": "Algeria",
    "EG": "Egypt",
    "IQ": "Iraq",
    "JO": "Jordan",
    "KW": "Kuwait",
    "LB": "Lebanon",
    "LY": "Libya",
    "MA": "Morocco",
    "OM": "Oman",
    "PL": "Palestine",
    "QA": "Qatar",
    "SA": "Saudi Arabia",
    "SD": "Sudan",
    "SY": "Syria",
    "TN": "Tunisia",
    "YE": "Yemen"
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
    prompt = f"""You are an Arabic dialect classifier. Classify the following Arabic text into one of these 18 dialect codes:
{label_list}

Where:
AE=UAE, BH=Bahrain, DZ=Algeria, EG=Egypt, IQ=Iraq, JO=Jordan, KW=Kuwait, LB=Lebanon, LY=Libya, MA=Morocco, OM=Oman, PL=Palestine, QA=Qatar, SA=Saudi Arabia, SD=Sudan, SY=Syria, TN=Tunisia, YE=Yemen

Text: {text}

Respond with ONLY the two-letter dialect code (e.g., EG, SD, SA).
Answer:"""
    return prompt


def create_prompt_few_shot(text, examples):
    label_list = ", ".join(LABELS)
    example_text = ""
    for ex in examples:
        example_text += f"Text: {ex['text'][:80]}\nAnswer: {ex['label']}\n\n"

    prompt = f"""You are an Arabic dialect classifier. Classify Arabic text into one of these 18 dialect codes:
{label_list}

Examples:
{example_text}
Now classify this text:
Text: {text}

Respond with ONLY the two-letter dialect code.
Answer:"""
    return prompt


def parse_response(response):
    response = response.strip().upper()
    
    # Direct match
    if response in LABELS:
        return response
    
    # Check first word/token
    first_word = response.split()[0] if response.split() else ""
    # Remove punctuation
    first_word = ''.join(c for c in first_word if c.isalnum())
    if first_word in LABELS:
        return first_word
    
    # Check if any label is in response
    for label in LABELS:
        if label in response.split():
            return label
    
    # Check for country names
    response_lower = response.lower()
    if "sudan" in response_lower:
        return "SD"
    if "egypt" in response_lower:
        return "EG"
    if "saudi" in response_lower:
        return "SA"
    if "morocco" in response_lower or "moroccan" in response_lower:
        return "MA"
    if "algeria" in response_lower:
        return "DZ"
    if "tunisia" in response_lower:
        return "TN"
    if "iraq" in response_lower:
        return "IQ"
    if "jordan" in response_lower:
        return "JO"
    if "lebanon" in response_lower:
        return "LB"
    if "syria" in response_lower:
        return "SY"
    if "yemen" in response_lower:
        return "YE"
    if "libya" in response_lower:
        return "LY"
    if "kuwait" in response_lower:
        return "KW"
    if "qatar" in response_lower:
        return "QA"
    if "bahrain" in response_lower:
        return "BH"
    if "oman" in response_lower:
        return "OM"
    if "palest" in response_lower:
        return "PL"
    if "emir" in response_lower or "uae" in response_lower:
        return "AE"
    
    return None  # Parse failure


def evaluate_model(model_name, model_path, test_data, train_data, output_dir, gpu_id=0, method="zero-shot", num_examples=18, use_4bit=True):
    log(f"=" * 60)
    log(f"Evaluating {model_name} ({method})")
    log(f"Model path: {model_path}")
    log(f"4-bit quantization: {use_4bit}")
    log(f"=" * 60)

    os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu_id)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    log(f"Using device: {device} (GPU {gpu_id})")

    # Load model with 4-bit quantization
    log(f"Loading model...")
    try:
        tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
        
        if use_4bit:
            quantization_config = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_compute_dtype=torch.float16,
                bnb_4bit_use_double_quant=True,
                bnb_4bit_quant_type="nf4"
            )
            model = AutoModelForCausalLM.from_pretrained(
                model_path,
                quantization_config=quantization_config,
                device_map="auto",
                trust_remote_code=True
            )
        else:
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

    # Prepare few-shot examples if needed (1 per dialect)
    examples = []
    if method == "few-shot":
        for label in LABELS:
            label_examples = [x for x in train_data if x['label'] == label]
            if label_examples:
                examples.append(random.choice(label_examples))
        random.shuffle(examples)
        log(f"Using {len(examples)} few-shot examples (1 per dialect)")

    # Evaluate
    predictions = []
    labels = []
    parse_failures = 0

    log(f"Evaluating on {len(test_data):,} samples...")
    start_time = datetime.now()

    for i, item in enumerate(test_data):
        if method == "zero-shot":
            prompt = create_prompt_zero_shot(item['text'])
        else:
            prompt = create_prompt_few_shot(item['text'], examples)

        try:
            inputs = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=1024)
            inputs = {k: v.to(model.device) for k, v in inputs.items()}

            with torch.no_grad():
                outputs = model.generate(
                    **inputs,
                    max_new_tokens=10,
                    do_sample=False,
                    pad_token_id=tokenizer.pad_token_id,
                )

            response = tokenizer.decode(outputs[0][inputs['input_ids'].shape[1]:], skip_special_tokens=True)
            pred = parse_response(response)

            if pred is None:
                parse_failures += 1
                pred = "EG"  # Default to common dialect on parse failure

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
            remaining = (len(test_data) - i - 1) / rate
            log(f"  Processed {i+1:,}/{len(test_data):,} ({rate:.1f} samples/sec, ~{remaining/60:.1f} min remaining)")

    eval_time = (datetime.now() - start_time).total_seconds()
    log(f"Evaluation completed in {eval_time:.2f} seconds ({eval_time/60:.2f} minutes)")

    # Calculate metrics
    pred_ids = [LABEL2ID[p] for p in predictions]
    label_ids = [LABEL2ID[l] for l in labels]

    accuracy = accuracy_score(label_ids, pred_ids)
    f1_macro = f1_score(label_ids, pred_ids, average='macro')
    f1_per_class = f1_score(label_ids, pred_ids, average=None, labels=list(range(len(LABELS))))
    report = classification_report(label_ids, pred_ids, target_names=LABELS, output_dict=True, zero_division=0)
    conf_matrix = confusion_matrix(label_ids, pred_ids, labels=list(range(len(LABELS)))).tolist()

    parse_rate = (len(test_data) - parse_failures) / len(test_data) * 100

    # F1 for Sudan specifically
    sd_idx = LABEL2ID["SD"]
    f1_sd = float(f1_per_class[sd_idx]) if sd_idx < len(f1_per_class) else 0.0

    results = {
        "model_name": model_name,
        "model_path": model_path,
        "method": method,
        "use_4bit": use_4bit,
        "num_examples": len(examples) if method == "few-shot" else 0,
        "eval_time_seconds": eval_time,
        "eval_time_minutes": eval_time / 60,
        "test_samples": len(test_data),
        "parse_failures": parse_failures,
        "parse_rate": parse_rate,
        "metrics": {
            "accuracy": float(accuracy),
            "f1_macro": float(f1_macro),
            "f1_SD": f1_sd,
        },
        "f1_per_class": {LABELS[i]: float(f1_per_class[i]) for i in range(len(LABELS))},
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
    log(f"  F1 SD:      {f1_sd:.4f}")
    log(f"  Parse Rate: {parse_rate:.1f}%")

    # Clean up
    del model
    torch.cuda.empty_cache()

    return results


def main():
    parser = argparse.ArgumentParser(description="Evaluate LLMs for multi-class dialect classification")
    parser.add_argument("--dataset", type=str, required=True, choices=["baseline", "augmented"],
                        help="Dataset to evaluate on")
    parser.add_argument("--models", type=str, nargs="+", default=list(MODELS.keys()),
                        help="Models to evaluate")
    parser.add_argument("--methods", type=str, nargs="+", default=["zero-shot", "few-shot"],
                        help="Methods to use")
    parser.add_argument("--gpu", type=int, default=0, help="GPU ID")
    parser.add_argument("--no-4bit", action="store_true", help="Disable 4-bit quantization")
    parser.add_argument("--output_dir", type=str, default="results/multiclass",
                        help="Output directory")
    args = parser.parse_args()

    log("=" * 60)
    log("LLM MULTI-CLASS DIALECT CLASSIFICATION EVALUATION")
    log("=" * 60)
    log(f"Dataset: multiclass-{args.dataset}")
    log(f"Models: {args.models}")
    log(f"Methods: {args.methods}")
    log(f"GPU: {args.gpu}")
    log(f"4-bit quantization: {not args.no_4bit}")

    # Load data
    data_dir = f"data/splits/Multiclass-{'Baseline' if args.dataset == 'baseline' else 'Augmented'}"
    train_file = os.path.join(data_dir, "train.json")
    test_file = os.path.join(data_dir, "test.json")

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
    log(f"SD samples in test: {test_dist.get('SD', 0)}")

    output_dir = os.path.join(args.output_dir, f"multiclass-{args.dataset}-LLM")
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
                output_dir, args.gpu, method,
                use_4bit=not args.no_4bit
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
