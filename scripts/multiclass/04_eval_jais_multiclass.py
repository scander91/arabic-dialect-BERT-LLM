#!/usr/bin/env python3
"""Jais-13B Multi-class Classification Evaluation - Fixed version"""
import json, os, sys, argparse, random, torch, gc
from datetime import datetime
from collections import Counter
from sklearn.metrics import accuracy_score, f1_score
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
import warnings
warnings.filterwarnings("ignore")

random.seed(42)
LABELS = ["AE", "BH", "DZ", "EG", "IQ", "JO", "KW", "LB", "LY", "MA", "OM", "PL", "QA", "SA", "SD", "SY", "TN", "YE"]

def log(msg, level="INFO"):
    print(f"[{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}] [{level}] {msg}")
    sys.stdout.flush()

def load_data(path):
    with open(path, 'r') as f: data = json.load(f)
    log(f"Loaded {len(data):,} samples from {path}")
    return data

def create_prompt_zero_shot(text):
    return f"""أنت مصنف للهجات العربية. صنف النص إلى: {", ".join(LABELS)}

النص: {text}

أجب برمز اللهجة فقط (مثل: SD, EG):"""

def create_prompt_few_shot(text, examples):
    ex = "\n".join([f"النص: {e['text'][:80]}\nاللهجة: {e['label']}" for e in examples])
    return f"""صنف النص العربي:\n\n{ex}\n\nالنص: {text}\n\nاللهجة:"""

def get_examples(data, n=1):
    exs = {l: [] for l in LABELS}
    for item in data:
        l = item.get('label')
        if l in exs and len(exs[l]) < n: exs[l].append(item)
    return [e for l in LABELS for e in exs[l]]

def parse(response):
    r = response.strip().upper()
    for l in LABELS:
        if r == l or r.startswith(l) or l in r.split(): return l
    return None

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", default="baseline", choices=["baseline", "augmented"])
    parser.add_argument("--methods", nargs="+", default=["zero-shot", "few-shot"])
    parser.add_argument("--gpu", type=int, default=2)
    parser.add_argument("--no-4bit", action="store_true")
    args = parser.parse_args()
    
    os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu)
    device = "cuda:0"
    
    log("=" * 60)
    log("JAIS-13B MULTI-CLASS DIALECT CLASSIFICATION")
    log(f"Dataset: {args.dataset}, GPU: {args.gpu}, 4-bit: {not args.no_4bit}")
    log("=" * 60)
    
    base = "data/splits/Multiclass-Baseline" if args.dataset == "baseline" else "data/splits/Multiclass-Augmented"
    out_dir = f"results/multiclass/multiclass-{args.dataset}-LLM"
    os.makedirs(out_dir, exist_ok=True)
    
    train_data = load_data(f"{base}/train.json")
    test_data = load_data(f"{base}/test.json")
    examples = get_examples(train_data)
    log(f"Few-shot examples: {len(examples)}")
    
    log("Loading Jais-13B...")
    tokenizer = AutoTokenizer.from_pretrained("inceptionai/jais-13b-chat", trust_remote_code=True)
    if tokenizer.pad_token is None: tokenizer.pad_token = tokenizer.eos_token
    
    bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", 
                             bnb_4bit_compute_dtype=torch.float16, bnb_4bit_use_double_quant=True) if not args.no_4bit else None
    model = AutoModelForCausalLM.from_pretrained("inceptionai/jais-13b-chat", quantization_config=bnb,
                                                  device_map={"": 0}, torch_dtype=torch.float16, trust_remote_code=True)
    model.eval()
    log("Jais-13B loaded!")
    
    all_results = []
    
    for method in args.methods:
        log(f"\n{'='*60}\nEvaluating jais-13b ({method})\n{'='*60}")
        preds, labels, fails = [], [], 0
        start = datetime.now()
        
        for i, item in enumerate(test_data):
            text = item.get('text', '')[:500]
            true = item.get('label')
            prompt = create_prompt_zero_shot(text) if method == "zero-shot" else create_prompt_few_shot(text, examples)
            
            # Format for Jais
            formatted = f"### Instruction:\n{prompt}\n\n### Response:"
            
            inputs = tokenizer(formatted, return_tensors="pt", truncation=True, max_length=2048).to(device)
            
            try:
                with torch.no_grad():
                    # Key fix: use_cache=False to avoid the past_key_values bug
                    out = model.generate(
                        **inputs, 
                        max_new_tokens=20, 
                        do_sample=False,
                        use_cache=False,  # FIX: Disable cache to avoid Jais bug
                        pad_token_id=tokenizer.pad_token_id, 
                        eos_token_id=tokenizer.eos_token_id
                    )
                resp = tokenizer.decode(out[0][inputs['input_ids'].shape[1]:], skip_special_tokens=True).strip()
            except Exception as e:
                log(f"Generation error at sample {i}: {e}", "WARN")
                resp = ""
            
            pred = parse(resp)
            if pred is None: 
                fails += 1
                pred = "EG"
            preds.append(pred)
            labels.append(true)
            
            if (i+1) % 100 == 0:
                elapsed = (datetime.now() - start).total_seconds()
                rate = (i+1) / elapsed
                remaining = (len(test_data) - i - 1) / rate / 60
                log(f"  {i+1:,}/{len(test_data):,} ({rate:.1f}/sec, ~{remaining:.1f} min left)")
        
        acc = accuracy_score(labels, preds)
        f1 = f1_score(labels, preds, average='macro', zero_division=0)
        f1_all = f1_score(labels, preds, average=None, labels=LABELS, zero_division=0)
        f1_sd = f1_all[LABELS.index("SD")]
        parse_rate = (1 - fails/len(test_data)) * 100
        elapsed_total = (datetime.now() - start).total_seconds()
        
        result = {
            "model_name": "jais-13b", 
            "model_path": "inceptionai/jais-13b-chat",
            "method": method, 
            "dataset": f"multiclass-{args.dataset}",
            "metrics": {
                "accuracy": float(acc), 
                "f1_macro": float(f1), 
                "f1_SD": float(f1_sd), 
                "parse_rate": float(parse_rate),
                "f1_per_class": {l: float(f1_all[i]) for i, l in enumerate(LABELS)}
            },
            "parse_rate": float(parse_rate),
            "timestamp": datetime.now().isoformat()
        }
        
        result_dir = f"{out_dir}/jais-13b_{method}"
        os.makedirs(result_dir, exist_ok=True)
        with open(f"{result_dir}/results.json", 'w') as f: 
            json.dump(result, f, indent=2)
        
        log(f"Results saved to {result_dir}/results.json")
        log(f"  Accuracy:   {acc:.4f}")
        log(f"  F1 Macro:   {f1:.4f}")
        log(f"  F1 SD:      {f1_sd:.4f}")
        log(f"  Parse Rate: {parse_rate:.1f}%")
        log(f"  Time:       {elapsed_total/60:.2f} minutes")
        
        all_results.append(result)
    
    del model, tokenizer
    gc.collect()
    torch.cuda.empty_cache()
    
    log("\n" + "="*60)
    log("JAIS-13B EVALUATION COMPLETE - SUMMARY")
    log("="*60)
    for r in all_results:
        m = r["metrics"]
        log(f"jais-13b ({r['method']:<10}) | Acc: {m['accuracy']:.4f} | F1: {m['f1_macro']:.4f} | F1_SD: {m['f1_SD']:.4f} | Parse: {m['parse_rate']:.1f}%")
    log("="*60)

if __name__ == "__main__": 
    main()
