#!/usr/bin/env python3
"""
LLM Sentiment Analysis on Sudanese Sentiment Dataset
Models: Jais-7B, Qwen2.5-7B, Mistral-7B
Methods: Zero-shot, Few-shot (5 examples)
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

# ============================================
# CONFIGURATION
# ============================================

MODELS = {
    "mistral-7b": "mistralai/Mistral-7B-Instruct-v0.2",
    # # "qwen2.5-7b": "Qwen/Qwen2.5-7B-Instruct",  # ALREADY DONE  # ALREADY DONE
    "jais-13b": "core42/jais-13b-chat",
}

LABELS = ["NEGATIVE", "OBJECTIVE", "POSITIVE"]
VALID_OUTPUTS = ["NEGATIVE", "OBJECTIVE", "POSITIVE", "NEG", "OBJ", "POS"]

DATA_DIR = Path("data/splits/Sudanese-Sentiment")
OUTPUT_DIR = Path("results/sentiment_bert_llm_comparison")

# Config
MAX_NEW_TOKENS = 20
SEED = 42
MAX_TEST_SAMPLES = None  # Set to number like 200 for quick test, None for full

random.seed(SEED)
np.random.seed(SEED)

# ============================================
# PROMPTS
# ============================================

ZERO_SHOT_PROMPT = """Classify the sentiment of the following Arabic text.
The sentiment must be one of: POSITIVE, NEGATIVE, or OBJECTIVE.

Text: {text}

Answer with ONLY one word (POSITIVE, NEGATIVE, or OBJECTIVE):"""

FEW_SHOT_TEMPLATE = """Classify the sentiment of Arabic text.
The sentiment must be one of: POSITIVE, NEGATIVE, or OBJECTIVE.

Examples:
{examples}

Now classify this text:
Text: {text}

Answer with ONLY one word (POSITIVE, NEGATIVE, or OBJECTIVE):"""

# ============================================
# HELPER FUNCTIONS
# ============================================

def load_data():
    """Load train and test data"""
    print("Loading data...")
    
    with open(DATA_DIR / "train.json") as f:
        train_data = json.load(f)
    
    with open(DATA_DIR / "test.json") as f:
        test_data = json.load(f)
    
    if MAX_TEST_SAMPLES:
        test_data = random.sample(test_data, min(MAX_TEST_SAMPLES, len(test_data)))
    
    print(f"  Train: {len(train_data)} samples")
    print(f"  Test: {len(test_data)} samples")
    
    return train_data, test_data


def get_few_shot_examples(train_data, n_per_class=2):
    """Get balanced few-shot examples"""
    examples = []
    
    for label in LABELS:
        label_samples = [x for x in train_data if x['label'] == label]
        # Select short examples (cleaner)
        label_samples.sort(key=lambda x: len(x['text']))
        selected = label_samples[:n_per_class]
        examples.extend(selected)
    
    # Shuffle
    random.shuffle(examples)
    
    # Format
    formatted = []
    for ex in examples:
        formatted.append(f"Text: {ex['text'][:200]}\nSentiment: {ex['label']}")
    
    return "\n\n".join(formatted)


def parse_output(output):
    """Parse LLM output to sentiment label"""
    output = output.strip().upper()
    
    # Direct match
    if output in LABELS:
        return output
    
    # Check if any label is in output
    for label in LABELS:
        if label in output:
            return label
    
    # Short forms
    if "NEG" in output:
        return "NEGATIVE"
    if "POS" in output:
        return "POSITIVE"
    if "OBJ" in output or "NEUT" in output:
        return "OBJECTIVE"
    
    # First word check
    first_word = output.split()[0] if output.split() else ""
    for label in LABELS:
        if label in first_word:
            return label
    
    return None  # Parse failed


def evaluate_llm(model_name, model_path, test_data, few_shot_examples, method="zero-shot"):
    """Evaluate LLM on sentiment task"""
    
    print(f"\n{'='*60}")
    print(f"MODEL: {model_name} ({method})")
    print(f"{'='*60}")
    
    result = {
        'model_name': model_name,
        'model_path': model_path,
        'method': method,
        'timestamp': datetime.now().isoformat(),
    }
    
    try:
        # Load model
        print(f"Loading {model_name}...")
        tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
        model = AutoModelForCausalLM.from_pretrained(
            model_path,
            torch_dtype=torch.float16,
            device_map="auto",
            trust_remote_code=True
        )
        
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token
        
        model.eval()
        print(f"  Model loaded successfully")
        
        # Evaluate
        predictions = []
        labels = []
        parse_failures = 0
        
        print(f"Evaluating {len(test_data)} samples...")
        
        for sample in tqdm(test_data, desc=f"{model_name} {method}"):
            text = sample['text'][:500]  # Truncate long texts
            true_label = sample['label']
            
            # Create prompt
            if method == "zero-shot":
                prompt = ZERO_SHOT_PROMPT.format(text=text)
            else:  # few-shot
                prompt = FEW_SHOT_TEMPLATE.format(
                    examples=few_shot_examples,
                    text=text
                )
            
            # Generate
            inputs = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=2048)
            inputs = {k: v.to(model.device) for k, v in inputs.items()}
            
            with torch.no_grad():
                outputs = model.generate(
                    **inputs,
                    max_new_tokens=MAX_NEW_TOKENS,
                    temperature=0.1,
                    do_sample=False,
                    pad_token_id=tokenizer.pad_token_id,
                )
            
            # Decode only new tokens
            generated = tokenizer.decode(
                outputs[0][inputs['input_ids'].shape[1]:], 
                skip_special_tokens=True
            )
            
            # Parse output
            pred_label = parse_output(generated)
            
            if pred_label is None:
                parse_failures += 1
                pred_label = "NEGATIVE"  # Default to majority class
            
            predictions.append(pred_label)
            labels.append(true_label)
        
        # Calculate metrics
        label_to_id = {l: i for i, l in enumerate(LABELS)}
        y_true = [label_to_id[l] for l in labels]
        y_pred = [label_to_id[l] for l in predictions]
        
        result['accuracy'] = accuracy_score(y_true, y_pred)
        result['macro_f1'] = f1_score(y_true, y_pred, average='macro')
        result['weighted_f1'] = f1_score(y_true, y_pred, average='weighted')
        
        f1_per_class = f1_score(y_true, y_pred, average=None)
        result['f1_negative'] = f1_per_class[0]
        result['f1_objective'] = f1_per_class[1]
        result['f1_positive'] = f1_per_class[2]
        
        result['parse_failures'] = parse_failures
        result['parse_rate'] = 1 - (parse_failures / len(test_data))
        result['total_samples'] = len(test_data)
        
        result['confusion_matrix'] = confusion_matrix(y_true, y_pred).tolist()
        result['classification_report'] = classification_report(
            y_true, y_pred, target_names=LABELS, output_dict=True
        )
        
        print(f"\n  Results for {model_name} ({method}):")
        print(f"    Accuracy:     {result['accuracy']:.4f}")
        print(f"    Macro-F1:     {result['macro_f1']:.4f}")
        print(f"    F1-NEG:       {result['f1_negative']:.4f}")
        print(f"    F1-OBJ:       {result['f1_objective']:.4f}")
        print(f"    F1-POS:       {result['f1_positive']:.4f}")
        print(f"    Parse Rate:   {result['parse_rate']:.4f}")
        print(f"    Parse Fails:  {parse_failures}/{len(test_data)}")
        
        result['status'] = 'success'
        
        # Clean up
        del model, tokenizer
        torch.cuda.empty_cache()
        
    except Exception as e:
        print(f"  ERROR: {e}")
        result['status'] = 'error'
        result['error'] = str(e)
        import traceback
        result['traceback'] = traceback.format_exc()
        
        # Try to clean up
        try:
            del model, tokenizer
            torch.cuda.empty_cache()
        except:
            pass
    
    return result


def main():
    """Main function"""
    print("="*60)
    print("LLM SENTIMENT ANALYSIS EXPERIMENT")
    print(f"Started: {datetime.now().isoformat()}")
    print("="*60)
    
    # Create output directory
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    
    # Load data
    train_data, test_data = load_data()
    
    # Prepare few-shot examples
    few_shot_examples = get_few_shot_examples(train_data, n_per_class=2)
    print(f"\nFew-shot examples prepared (6 total, 2 per class)")
    
    # Run experiments
    # Load existing successful results
    all_results = []
    results_file = OUTPUT_DIR / "llm_results.json"
    if results_file.exists():
        with open(results_file) as f:
            existing = json.load(f)
        # Keep only successful results for models we are NOT re-running
        models_to_run = set(MODELS.keys())
        all_results = [r for r in existing if r.get("status") == "success" and r.get("model_name") not in models_to_run]
        print(f"  Loaded {len(all_results)} existing successful results")
    
    for model_name, model_path in MODELS.items():
        # Zero-shot
        result = evaluate_llm(
            model_name=model_name,
            model_path=model_path,
            test_data=test_data,
            few_shot_examples=few_shot_examples,
            method="zero-shot"
        )
        all_results.append(result)
        
        # Save intermediate
        with open(OUTPUT_DIR / "llm_results.json", 'w') as f:
            json.dump(all_results, f, indent=2, ensure_ascii=False)
        
        # Few-shot
        result = evaluate_llm(
            model_name=model_name,
            model_path=model_path,
            test_data=test_data,
            few_shot_examples=few_shot_examples,
            method="few-shot"
        )
        all_results.append(result)
        
        # Save intermediate
        with open(OUTPUT_DIR / "llm_results.json", 'w') as f:
            json.dump(all_results, f, indent=2, ensure_ascii=False)
        print(f"  Results saved to {OUTPUT_DIR}/llm_results.json")
    
    # Print summary
    print("\n" + "="*60)
    print("SUMMARY")
    print("="*60)
    print(f"{'Model':<20} {'Method':<12} {'Acc':>8} {'Macro-F1':>10} {'Parse%':>8}")
    print("-"*60)
    
    for r in all_results:
        if r['status'] == 'success':
            print(f"{r['model_name']:<20} {r['method']:<12} {r['accuracy']:>8.4f} {r['macro_f1']:>10.4f} {r['parse_rate']*100:>7.1f}%")
        else:
            print(f"{r['model_name']:<20} {r['method']:<12} {'FAILED':>8}")
    
    print("\n" + "="*60)
    print(f"Completed: {datetime.now().isoformat()}")
    print("="*60)


if __name__ == "__main__":
    main()
