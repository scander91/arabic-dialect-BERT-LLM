#!/usr/bin/env python3
"""
Run JAIS-13B Sentiment with CORRECT model path
"""

import os
import json
import torch
import random
import numpy as np
from datetime import datetime
from pathlib import Path
from tqdm import tqdm

from transformers import AutoModelForCausalLM, AutoTokenizer
from sklearn.metrics import f1_score, accuracy_score, classification_report, confusion_matrix

import warnings
warnings.filterwarnings("ignore")

RANDOM_SEED = 42
random.seed(RANDOM_SEED)
np.random.seed(RANDOM_SEED)

# CORRECT PATH!
MODEL_NAME = "jais-13b"
MODEL_PATH = "inceptionai/jais-13b-chat"  # This is the CORRECT path

LABELS = ["NEGATIVE", "OBJECTIVE", "POSITIVE"]

DATA_DIR = Path("data/splits/Sudanese-Sentiment")
OUTPUT_DIR = Path("results/sentiment_bert_llm_comparison")

# Arabic prompts for JAIS
ZERO_SHOT_PROMPT_AR = """### Instruction:
صنف المشاعر في النص العربي التالي.
المشاعر يجب أن تكون: POSITIVE (إيجابي) أو NEGATIVE (سلبي) أو OBJECTIVE (محايد).

النص: {text}

أجب بكلمة واحدة فقط (POSITIVE أو NEGATIVE أو OBJECTIVE):

### Response:"""

FEW_SHOT_PROMPT_AR = """### Instruction:
صنف المشاعر في النص العربي.
المشاعر: POSITIVE (إيجابي)، NEGATIVE (سلبي)، OBJECTIVE (محايد).

أمثلة:
{examples}

الآن صنف هذا النص:
النص: {text}

أجب بكلمة واحدة فقط (POSITIVE أو NEGATIVE أو OBJECTIVE):

### Response:"""


def load_json(filepath):
    with open(filepath, 'r', encoding='utf-8') as f:
        return json.load(f)

def save_json(data, filepath):
    with open(filepath, 'w', encoding='utf-8') as f:
        json.dump(data, f, indent=2, ensure_ascii=False)

def parse_output(output):
    output = output.strip().upper()
    
    for label in LABELS:
        if label in output:
            return label
    
    if "NEG" in output or "سلب" in output:
        return "NEGATIVE"
    if "POS" in output or "إيجاب" in output:
        return "POSITIVE"
    if "OBJ" in output or "NEUT" in output or "محايد" in output:
        return "OBJECTIVE"
    
    return None

def get_few_shot_examples(train_data, n_per_class=2):
    examples = []
    for label in LABELS:
        label_samples = [x for x in train_data if x['label'] == label]
        label_samples.sort(key=lambda x: len(x['text']))
        examples.extend(label_samples[:n_per_class])
    
    random.shuffle(examples)
    
    formatted = []
    for ex in examples:
        formatted.append(f"النص: {ex['text'][:200]}\nالمشاعر: {ex['label']}")
    
    return "\n\n".join(formatted)

def main():
    print("="*60)
    print(f"JAIS-13B SENTIMENT ANALYSIS")
    print(f"Model: {MODEL_PATH}")
    print("="*60)
    
    # Load data
    train_data = load_json(DATA_DIR / "train.json")
    test_data = load_json(DATA_DIR / "test.json")
    print(f"Loaded: {len(train_data)} train, {len(test_data)} test")
    
    # Prepare examples
    few_shot_examples = get_few_shot_examples(train_data, n_per_class=2)
    
    # Load model
    print(f"\nLoading {MODEL_NAME}...")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_PATH,
        torch_dtype=torch.float16,
        device_map="auto",
        trust_remote_code=True,
        load_in_4bit=True
    )
    
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    
    model.eval()
    print("Model loaded successfully!")
    
    # Load existing results
    results_file = OUTPUT_DIR / "llm_results.json"
    all_results = load_json(results_file)
    
    # Remove old JAIS-13B results
    all_results = [r for r in all_results if r.get('model_name') != 'jais-13b']
    
    # Run both methods
    for method in ["zero-shot", "few-shot"]:
        print(f"\n{'='*60}")
        print(f"Running {method}...")
        print("="*60)
        
        start_time = datetime.now()
        predictions = []
        labels = []
        parse_failures = 0
        
        for sample in tqdm(test_data, desc=f"JAIS-13B {method}"):
            text = sample['text'][:500]
            true_label = sample['label']
            
            if method == "zero-shot":
                prompt = ZERO_SHOT_PROMPT_AR.format(text=text)
            else:
                prompt = FEW_SHOT_PROMPT_AR.format(examples=few_shot_examples, text=text)
            
            inputs = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=2048)
            inputs = {k: v.to(model.device) for k, v in inputs.items()}
            
            with torch.no_grad():
                outputs = model.generate(
                    **inputs,
                    max_new_tokens=20,
                    temperature=0.1,
                    do_sample=False,
                    pad_token_id=tokenizer.pad_token_id,
                    use_cache=False  # JAIS needs this
                )
            
            generated = tokenizer.decode(
                outputs[0][inputs['input_ids'].shape[1]:],
                skip_special_tokens=True
            )
            
            pred_label = parse_output(generated)
            
            if pred_label is None:
                parse_failures += 1
                pred_label = "NEGATIVE"
            
            predictions.append(pred_label)
            labels.append(true_label)
        
        eval_time = (datetime.now() - start_time).total_seconds()
        
        # Calculate metrics
        label_to_id = {l: i for i, l in enumerate(LABELS)}
        y_true = [label_to_id[l] for l in labels]
        y_pred = [label_to_id[l] for l in predictions]
        
        f1_per_class = f1_score(y_true, y_pred, average=None)
        
        result = {
            'model_name': MODEL_NAME,
            'model_path': MODEL_PATH,
            'method': method,
            'timestamp': datetime.now().isoformat(),
            'accuracy': float(accuracy_score(y_true, y_pred)),
            'macro_f1': float(f1_score(y_true, y_pred, average='macro')),
            'weighted_f1': float(f1_score(y_true, y_pred, average='weighted')),
            'f1_negative': float(f1_per_class[0]),
            'f1_objective': float(f1_per_class[1]),
            'f1_positive': float(f1_per_class[2]),
            'eval_time_seconds': eval_time,
            'eval_time_minutes': eval_time / 60,
            'parse_failures': parse_failures,
            'parse_rate': 1 - (parse_failures / len(test_data)),
            'total_samples': len(test_data),
            'confusion_matrix': confusion_matrix(y_true, y_pred).tolist(),
            'classification_report': classification_report(y_true, y_pred, target_names=LABELS, output_dict=True),
            'status': 'success'
        }
        
        all_results.append(result)
        
        print(f"\nResults for {method}:")
        print(f"  Accuracy:   {result['accuracy']:.4f}")
        print(f"  Macro-F1:   {result['macro_f1']:.4f}")
        print(f"  Parse Rate: {result['parse_rate']:.4f}")
        print(f"  Time:       {result['eval_time_minutes']:.2f} min")
        
        # Save after each method
        save_json(all_results, results_file)
        print(f"Results saved!")
    
    # Cleanup
    del model, tokenizer
    torch.cuda.empty_cache()
    
    print("\n" + "="*60)
    print("JAIS-13B SENTIMENT COMPLETED!")
    print("="*60)

if __name__ == "__main__":
    main()
