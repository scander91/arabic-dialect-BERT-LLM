#!/usr/bin/env python3
"""
LLM Multi-class Classification Evaluation Script (v2)
Uses 4-bit quantization + CPU offload for 16GB GPUs.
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

MODELS = {
    "qwen2.5-7b": "Qwen/Qwen2.5-7B-Instruct",
    "mistral-7b": "mistralai/Mistral-7B-Instruct-v0.2",
    "acegpt-7b": "FreedomIntelligence/AceGPT-7B-chat",
}

LABELS = ["AE", "BH", "DZ", "EG", "IQ", "JO", "KW", "LB", "LY", "MA", "OM", "PL", "QA", "SA", "SD", "SY", "TN", "YE"]
LABEL2ID = {label: i for i, label in enumerate(LABELS)}
ID2LABEL = {i: label for i, label in enumerate(LABELS)}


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
    prompt = f"""Classify this Arabic text into one dialect code:
{label_list}

Text: {text}

Answer with ONLY the two-letter code:"""
    return prompt


def create_prompt_few_shot(text, examples):
    example_text = ""
    for ex in examples:
        example_text += f"Text: {ex['text'][:60]}\nAnswer: {ex['label']}\n\n"

    prompt = f"""Classify Arabic dialect. Examples:
{example_text}
Text: {text}

Answer:"""
    return prompt


def parse_response(response):
    response = response.strip().upper()
    
    if response in LABELS:
        return response
    
    first_word = response.split()[0] if response.split() else ""
    first_word = ''.join(c for c in first_word if c.isalnum())
    if first_word in LABELS:
        return first_word
    
    for label in LABELS:
        if label in response.split():
            return label
    
    country_map = {
        "sudan": "SD", "egypt": "EG", "saudi": "SA", "morocco": "MA",
        "algeria": "DZ", "tunisia": "TN", "iraq": "IQ", "jordan": "JO",
        "lebanon": "LB", "syria": "SY", "yemen": "YE", "libya": "LY",
        "kuwait": "KW", "qatar": "QA", "bahrain": "BH", "oman": "OM",
        "palest": "PL", "emir": "AE", "uae": "AE"
    }
    response_lower = response.lower()
    for key, val in country_map.items():
        if key in response_lower:
            return val
    
    return None


def evaluate_model(model_name, model_path, test_data, train_data, output_dir, gpu_id=0, method="zero-shot"):
    log(f"=" * 60)
    log(f"Evaluating {model_name} ({method})")
    log(f"=" * 60)

    os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu_id)
    
    log(f"Loading model with 4-bit + CPU offload...")
    try:
        tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
        
        quantization_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_compute_dtype=torch.float16,
            bnb_4bit_use_double_quant=True,
            bnb_4bit_quant_type="nf4",
            llm_int8_enable_fp32_cpu_offload=True
        )
        
        model = AutoModelForCausalLM.from_pretrained(
            model_path,
            quantization_config=quantization_config,
            device_map="auto",
            trust_remote_code=True,
            max_memory={0: "14GiB", "cpu": "30GiB"}
        )

        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token

        log(f"Model loaded successfully")

    except Exception as e:
        log(f"Error loading model: {e}", "ERROR")
        return None

    # Few-shot examples
    examples = []
    if method == "few-shot":
        for label in LABELS:
            label_examples = [x for x in train_data if x['label'] == label]
            if label_examples:
                examples.append(random.choice(label_examples))
        random.shuffle(examples)
        log(f"Using {len(examples)} few-shot examples")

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
            inputs = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=512)
            inputs = {k: v.to(model.device) for k, v in inputs.items()}

            with torch.no_grad():
                outputs = model.generate(
                    **inputs,
                    max_new_tokens=5,
                    do_sample=False,
                    pad_token_id=tokenizer.pad_token_id,
                )

            response = tokenizer.decode(outputs[0][inputs['input_ids'].shape[1]:], skip_special_tokens=True)
            pred = parse_response(response)

            if pred is None:
                parse_failures += 1
                pred = "EG"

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
            log(f"  {i+1:,}/{len(test_data):,} ({rate:.1f}/sec, ~{remaining/60:.1f}min left)")

    eval_time = (datetime.now() - start_time).total_seconds()
    log(f"Done in {eval_time/60:.2f} minutes")

    # Metrics
    pred_ids = [LABEL2ID[p] for p in predictions]
    label_ids = [LABEL2ID[l] for l in labels]

    accuracy = accuracy_score(label_ids, pred_ids)
    f1_macro = f1_score(label_ids, pred_ids, average='macro')
    f1_per_class = f1_score(label_ids, pred_ids, average=None, labels=list(range(len(LABELS))))
    report = classification_report(label_ids, pred_ids, target_names=LABELS, output_dict=True, zero_division=0)
    conf_matrix = confusion_matrix(label_ids, pred_ids, labels=list(range(len(LABELS)))).tolist()

    parse_rate = (len(test_data) - parse_failures) / len(test_data) * 100
    f1_sd = float(f1_per_class[LABEL2ID["SD"]])

    results = {
        "model_name": model_name,
        "method": method,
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

    model_output_dir = os.path.join(output_dir, f"{model_name}_{method}")
    os.makedirs(model_output_dir, exist_ok=True)
    results_path = os.path.join(model_output_dir, "results.json")
    with open(results_path, 'w') as f:
        json.dump(results, f, indent=2)

    log(f"Acc: {accuracy:.4f} | F1: {f1_macro:.4f} | F1_SD: {f1_sd:.4f} | Parse: {parse_rate:.1f}%")

    del model
    torch.cuda.empty_cache()

    return results


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=str, required=True, choices=["baseline", "augmented"])
    parser.add_argument("--models", type=str, nargs="+", default=list(MODELS.keys()))
    parser.add_argument("--methods", type=str, nargs="+", default=["zero-shot", "few-shot"])
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--output_dir", type=str, default="results/multiclass")
    args = parser.parse_args()

    log("=" * 60)
    log("LLM MULTI-CLASS EVALUATION (4-bit + CPU offload)")
    log("=" * 60)

    data_dir = f"data/splits/Multiclass-{'Baseline' if args.dataset == 'baseline' else 'Augmented'}"
    train_data = load_dataset_json(os.path.join(data_dir, "train.json"))
    test_data = load_dataset_json(os.path.join(data_dir, "test.json"))

    output_dir = os.path.join(args.output_dir, f"multiclass-{args.dataset}-LLM")
    os.makedirs(output_dir, exist_ok=True)

    all_results = []
    for model_name in args.models:
        if model_name not in MODELS:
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

    log("=" * 60)
    log("SUMMARY")
    for r in all_results:
        log(f"{r['model_name']:15} ({r['method']:10}) | Acc: {r['metrics']['accuracy']:.4f} | F1: {r['metrics']['f1_macro']:.4f}")
    
    with open(os.path.join(output_dir, "summary.json"), 'w') as f:
        json.dump({"results": all_results}, f, indent=2)


if __name__ == "__main__":
    main()
