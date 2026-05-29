"""
LoRA Adapter Merging — Fixed Implementation
============================================
EEE 598 Generative AI — Final Project
Koustubh Sadalagi

Key fix: LoRA inject now computes ΔW = (α/r) × B @ A
         and adds it directly to the weight matrix.
         No longer tries to inject lora_A/lora_B as separate params.

Based on:
  - "Editing Models with Task Arithmetic" (Ilharco et al., ICLR 2023)
  - "Resolving Interference When Merging Models" (Yadav et al., NeurIPS 2023)

Usage:
  python lora_adapter_merge.py \
    --sst2_dir  ./checkpoints/sst2 \
    --mrpc_dir  ./checkpoints/mrpc \
    --cola_dir  ./checkpoints/cola_v3 \
    --output_dir ./merged_results
"""

import os
import sys
import json
import argparse
import torch
import torch.nn.functional as F
import numpy as np
from torch.utils.data import DataLoader
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    DataCollatorWithPadding,
)
from datasets import load_dataset
from sklearn.metrics import matthews_corrcoef, f1_score, accuracy_score

# ─────────────────────────────────────────────────────────────
# ARGUMENT PARSING
# ─────────────────────────────────────────────────────────────

def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--sst2_dir",   default="./checkpoints/sst2")
    parser.add_argument("--mrpc_dir",   default="./checkpoints/mrpc")
    parser.add_argument("--cola_dir",   default="./checkpoints/cola_v3")
    parser.add_argument("--output_dir", default="./merged_results")
    parser.add_argument("--batch_size", type=int,   default=32)
    parser.add_argument("--max_length", type=int,   default=128)
    parser.add_argument("--lora_alpha", type=float, default=16.0)
    parser.add_argument("--lora_r",     type=int,   default=8)
    parser.add_argument("--ties_k",     type=float, default=0.2)
    parser.add_argument("--device",     default="cuda" if torch.cuda.is_available() else "cpu")
    return parser.parse_args()

# ─────────────────────────────────────────────────────────────
# STEP 1 — EXTRACT LoRA WEIGHTS FROM CHECKPOINT
# ─────────────────────────────────────────────────────────────

def extract_lora_weights(checkpoint_dir):
    """
    Load a checkpoint and extract LoRA A/B matrices and classifier weights.
    Returns: lora_weights, classifier_weights
    """
    print(f"\n  Loading: {checkpoint_dir}")

    bin_path  = os.path.join(checkpoint_dir, "pytorch_model.bin")
    safe_path = os.path.join(checkpoint_dir, "model.safetensors")

    if os.path.exists(bin_path):
        state_dict = torch.load(bin_path, map_location="cpu")
    elif os.path.exists(safe_path):
        from safetensors.torch import load_file
        state_dict = load_file(safe_path)
    else:
        raise FileNotFoundError(f"No checkpoint found in {checkpoint_dir}")

    lora_weights       = {}
    classifier_weights = {}

    for key, val in state_dict.items():
        if "lora_A" in key or "lora_B" in key:
            lora_weights[key] = val.clone().float()
        elif "classifier" in key:
            classifier_weights[key] = val.clone().float()

    # Print sample keys so we can verify
    print(f"    LoRA matrices found:   {len(lora_weights)}")
    print(f"    Classifier keys found: {len(classifier_weights)}")
    if lora_weights:
        for k in list(lora_weights.keys())[:2]:
            print(f"      sample key: {k}  shape={tuple(lora_weights[k].shape)}")
    if classifier_weights:
        for k in list(classifier_weights.keys())[:2]:
            print(f"      classifier: {k}  shape={tuple(classifier_weights[k].shape)}")

    return lora_weights, classifier_weights

# ─────────────────────────────────────────────────────────────
# STEP 2 — COSINE SIMILARITY BETWEEN ADAPTERS
# ─────────────────────────────────────────────────────────────

def compute_similarity(adapter1, adapter2, name1, name2):
    vec1 = torch.cat([v.flatten() for v in adapter1.values()])
    vec2 = torch.cat([v.flatten() for v in adapter2.values()])
    sim  = F.cosine_similarity(vec1.unsqueeze(0), vec2.unsqueeze(0)).item()

    print(f"\n  Similarity [{name1}] vs [{name2}]: {sim:+.4f}", end="  ")
    if abs(sim) < 0.2:
        print("→ ORTHOGONAL (merging should work well)")
    elif abs(sim) < 0.5:
        print("→ MILD OVERLAP (small accuracy drop expected)")
    else:
        print("→ HIGH OVERLAP (significant interference possible)")
    return sim

# ─────────────────────────────────────────────────────────────
# STEP 3 — MERGING METHODS
# ─────────────────────────────────────────────────────────────

def simple_average_merge(adapters_dict, weights=None):
    """Weighted average of LoRA A and B matrices."""
    names = list(adapters_dict.keys())
    if weights is None:
        weights = {n: 1.0 / len(names) for n in names}

    all_keys = list(adapters_dict[names[0]].keys())
    merged   = {}
    for key in all_keys:
        val = torch.zeros_like(adapters_dict[names[0]][key])
        w_total = 0.0
        for name in names:
            if key in adapters_dict[name]:
                val     += weights[name] * adapters_dict[name][key]
                w_total += weights[name]
        merged[key] = val / w_total
    return merged


def ties_merge(adapters_dict, k=0.2, weights=None):
    """
    TIES Merging: Trim → Elect Sign → Merge
    Only parameters that agree in sign are averaged.
    Prevents destructive interference between task vectors.
    """
    names = list(adapters_dict.keys())
    if weights is None:
        weights = {n: 1.0 / len(names) for n in names}

    all_keys = list(adapters_dict[names[0]].keys())
    merged   = {}

    for key in all_keys:
        trimmed = {}

        # ── TRIM: keep top-k% by magnitude, zero out the rest ────────
        for name in names:
            if key not in adapters_dict[name]:
                continue
            t         = adapters_dict[name][key]
            threshold = torch.quantile(t.abs().float(), 1.0 - k)
            trimmed[name] = t * (t.abs() >= threshold).float()

        # ── ELECT SIGN: dominant sign at each parameter position ──────
        sign_vote = sum(weights[n] * trimmed[n] for n in trimmed)
        elected   = torch.sign(sign_vote)

        # ── MERGE: average only agreeing parameters ───────────────────
        numerator   = torch.zeros_like(adapters_dict[names[0]][key])
        denominator = torch.zeros_like(adapters_dict[names[0]][key])

        for name in trimmed:
            t     = trimmed[name]
            agree = (torch.sign(t) == elected) | (t == 0)
            numerator   += weights[name] * t * agree.float()
            denominator += weights[name] * agree.float()

        denominator = denominator.clamp(min=1e-8)
        merged[key] = numerator / denominator

    return merged

# ─────────────────────────────────────────────────────────────
# STEP 4 — INJECT MERGED LoRA INTO STANDARD MODEL  ← KEY FIX
# ─────────────────────────────────────────────────────────────

def build_model_with_lora(base_model_name, merged_lora, classifier_weights,
                           num_labels, device, alpha=16.0, r=8):
    """
    THE CORRECT WAY TO INJECT LoRA:

    A standard HuggingFace model has no lora_A / lora_B parameters.
    Instead of trying to set those keys (which don't exist), we:

      1. Load clean RoBERTa-base
      2. For each LoRA layer:
           ΔW = (α / r) × B @ A
           model.weight += ΔW
      3. Overwrite classifier head with task-specific weights

    This produces a model equivalent to the original LoRA-trained model
    but in standard HuggingFace format.
    """
    scale = alpha / r

    # Load fresh base model
    model = AutoModelForSequenceClassification.from_pretrained(
        base_model_name, num_labels=num_labels, ignore_mismatched_sizes=True
    ).to(device)

    state = model.state_dict()

    # ── Group lora_A and lora_B by parent key ────────────────────────
    lora_A = {}
    lora_B = {}
    for key in merged_lora:
        if "lora_A" in key:
            parent = key.replace(".lora_A", "")
            lora_A[parent] = merged_lora[key]
        elif "lora_B" in key:
            parent = key.replace(".lora_B", "")
            lora_B[parent] = merged_lora[key]

    # ── Inject: weight += (α/r) × B @ A ─────────────────────────────
    injected = 0
    for parent in lora_A:
        if parent not in lora_B:
            continue
        weight_key = parent + ".weight"
        if weight_key not in state:
            print(f"    WARNING: weight key not found: {weight_key}")
            continue

        A = lora_A[parent].to(device).float()   # (r, d_in)
        B = lora_B[parent].to(device).float()   # (d_out, r)
        delta_W = scale * (B @ A)               # (d_out, d_in)

        orig_dtype = state[weight_key].dtype
        state[weight_key] = (state[weight_key].float() + delta_W).to(orig_dtype)
        injected += 1

    print(f"    LoRA layers injected: {injected}")

    # ── Load task-specific classifier head ───────────────────────────
    clf_loaded = 0
    for key, val in classifier_weights.items():
        if key in state:
            state[key] = val.to(device).to(state[key].dtype)
            clf_loaded += 1
    print(f"    Classifier keys loaded: {clf_loaded}")

    model.load_state_dict(state)
    return model

# ─────────────────────────────────────────────────────────────
# STEP 5 — LOAD DATASETS
# ─────────────────────────────────────────────────────────────

TASK_CONFIG = {
    "sst2": {
        "config":     "sst2",
        "text_keys":  ["sentence"],
        "label_key":  "label",
        "metric":     "accuracy",
        "num_labels": 2,
        "split":      "validation",
    },
    "mrpc": {
        "config":     "mrpc",
        "text_keys":  ["sentence1", "sentence2"],
        "label_key":  "label",
        "metric":     "f1_accuracy",
        "num_labels": 2,
        "split":      "validation",
    },
    "cola": {
        "config":     "cola",
        "text_keys":  ["sentence"],
        "label_key":  "label",
        "metric":     "mcc",
        "num_labels": 2,
        "split":      "validation",
    },
}

def load_eval_dataset(task_name, tokenizer, max_length, batch_size):
    cfg      = TASK_CONFIG[task_name]
    dataset  = load_dataset("glue", cfg["config"])
    split    = dataset[cfg["split"]]
    keys     = cfg["text_keys"]

    def tokenize(examples):
        if len(keys) == 1:
            return tokenizer(examples[keys[0]], truncation=True, max_length=max_length)
        return tokenizer(examples[keys[0]], examples[keys[1]],
                         truncation=True, max_length=max_length)

    tokenized = split.map(tokenize, batched=True)
    tokenized = tokenized.rename_column(cfg["label_key"], "labels")
    tokenized.set_format("torch", columns=["input_ids", "attention_mask", "labels"])
    collator  = DataCollatorWithPadding(tokenizer)
    return DataLoader(tokenized, batch_size=batch_size, collate_fn=collator)

# ─────────────────────────────────────────────────────────────
# STEP 6 — EVALUATE
# ─────────────────────────────────────────────────────────────

def evaluate(model, dataloader, task_name, device):
    model.eval()
    preds, labels = [], []
    with torch.no_grad():
        for batch in dataloader:
            batch   = {k: v.to(device) for k, v in batch.items()}
            outputs = model(**batch)
            preds.extend(torch.argmax(outputs.logits, dim=-1).cpu().numpy())
            labels.extend(batch["labels"].cpu().numpy())

    metric = TASK_CONFIG[task_name]["metric"]
    if metric == "accuracy":
        return {"accuracy": accuracy_score(labels, preds) * 100}
    elif metric == "f1_accuracy":
        return {"f1":       f1_score(labels, preds, average="binary") * 100,
                "accuracy": accuracy_score(labels, preds) * 100}
    elif metric == "mcc":
        return {"mcc":      matthews_corrcoef(labels, preds) * 100}

# ─────────────────────────────────────────────────────────────
# STEP 7 — LAMBDA SWEEP
# ─────────────────────────────────────────────────────────────

def lambda_sweep(adapter1, clf1, adapter2, clf2,
                 loader1, loader2, task1, task2,
                 tokenizer, device, alpha, r, n_steps=11):
    print(f"\n  Lambda Sweep: {task1} (λ) + {task2} (1−λ)")
    print(f"  {'λ':>5} | {task1:>10} | {task2:>10}")
    print(f"  {'─'*5}-+-{'─'*10}-+-{'─'*10}")

    lambdas = np.linspace(0.0, 1.0, n_steps)
    results = []

    for lam in lambdas:
        w   = {task1: float(lam), task2: float(1.0 - lam)}
        mrg = simple_average_merge({task1: adapter1, task2: adapter2}, weights=w)

        m1 = build_model_with_lora(
            "roberta-base", mrg, clf1,
            TASK_CONFIG[task1]["num_labels"], device, alpha, r
        )
        s1 = list(evaluate(m1, loader1, task1, device).values())[0]

        m2 = build_model_with_lora(
            "roberta-base", mrg, clf2,
            TASK_CONFIG[task2]["num_labels"], device, alpha, r
        )
        s2 = list(evaluate(m2, loader2, task2, device).values())[0]

        results.append({"lambda": float(lam), task1: s1, task2: s2})
        print(f"  {lam:>5.2f} | {s1:>9.2f}% | {s2:>9.2f}%")

        # Free GPU memory
        del m1, m2
        torch.cuda.empty_cache()

    best = max(results, key=lambda x: (x[task1] + x[task2]) / 2)
    print(f"\n  Best λ={best['lambda']:.2f}  {task1}={best[task1]:.2f}%  {task2}={best[task2]:.2f}%")
    return results

# ─────────────────────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────────────────────

def main():
    args = parse_args()
    os.makedirs(args.output_dir, exist_ok=True)

    print("=" * 60)
    print("  LoRA ADAPTER MERGING — EEE 598")
    print("  Koustubh Sadalagi")
    print("=" * 60)
    print(f"  Device: {args.device}  |  α={args.lora_alpha}  |  r={args.lora_r}")

    # ── Load adapters ─────────────────────────────────────────
    print("\n─── STEP 1: Loading Adapters ───")
    adapters, classifiers = {}, {}

    for task, path in [("sst2", args.sst2_dir),
                        ("mrpc", args.mrpc_dir),
                        ("cola", args.cola_dir)]:
        if os.path.exists(path):
            lora, clf = extract_lora_weights(path)
            if lora:
                adapters[task]    = lora
                classifiers[task] = clf
        else:
            print(f"  Skipping {task} — path not found: {path}")

    available = list(adapters.keys())
    print(f"\n  Adapters ready: {available}")
    if len(available) < 2:
        print("  Need at least 2 adapters. Exiting.")
        sys.exit(1)

    # ── Cosine similarity ─────────────────────────────────────
    print("\n─── STEP 2: Adapter Similarity ───")
    sims = {}
    for i, t1 in enumerate(available):
        for t2 in available[i+1:]:
            s = compute_similarity(adapters[t1], adapters[t2], t1, t2)
            sims[f"{t1}_vs_{t2}"] = s

    # ── Load tokenizer and eval data ──────────────────────────
    print("\n─── STEP 3: Loading Eval Data ───")
    tokenizer   = AutoTokenizer.from_pretrained("roberta-base")
    eval_loaders = {}
    for task in available:
        print(f"  {task}...", end=" ", flush=True)
        eval_loaders[task] = load_eval_dataset(
            task, tokenizer, args.max_length, args.batch_size
        )
        print("done")

    # ── Individual baselines ──────────────────────────────────
    print("\n─── STEP 4: Individual Adapter Baselines ───")
    baselines = {}
    for task in available:
        print(f"\n  Evaluating {task}...")
        model = build_model_with_lora(
            "roberta-base",
            adapters[task], classifiers[task],
            TASK_CONFIG[task]["num_labels"],
            args.device, args.lora_alpha, args.lora_r
        )
        scores = evaluate(model, eval_loaders[task], task, args.device)
        baselines[task] = scores
        print(f"  ✓ {task}: {scores}")
        del model
        torch.cuda.empty_cache()

    # ── Merge experiments ─────────────────────────────────────
    print("\n─── STEP 5: Two-Task Merge (SST-2 + MRPC) ───")
    results_table = []

    if "sst2" in adapters and "mrpc" in adapters:
        for merge_name, merged in [
            ("Simple Average", simple_average_merge(
                {"sst2": adapters["sst2"], "mrpc": adapters["mrpc"]})),
            ("TIES (k=0.2)", ties_merge(
                {"sst2": adapters["sst2"], "mrpc": adapters["mrpc"]}, k=0.2)),
            ("TIES (k=0.4)", ties_merge(
                {"sst2": adapters["sst2"], "mrpc": adapters["mrpc"]}, k=0.4)),
        ]:
            print(f"\n  ── {merge_name} ──")
            row = {"merge_method": merge_name, "tasks_merged": "sst2+mrpc"}

            for eval_task, eval_clf in [("sst2", classifiers["sst2"]),
                                         ("mrpc", classifiers["mrpc"])]:
                model = build_model_with_lora(
                    "roberta-base", merged, eval_clf,
                    TASK_CONFIG[eval_task]["num_labels"],
                    args.device, args.lora_alpha, args.lora_r
                )
                scores = evaluate(model, eval_loaders[eval_task], eval_task, args.device)
                metric_val   = list(scores.values())[0]
                baseline_val = list(baselines[eval_task].values())[0]
                retention    = (metric_val / baseline_val * 100) if baseline_val > 0 else 0
                row[f"{eval_task}_score"]     = metric_val
                row[f"{eval_task}_retention"] = retention
                print(f"    {eval_task}: {scores}  (retention: {retention:.1f}%)")
                del model
                torch.cuda.empty_cache()

            results_table.append(row)

    # ── Three-task merge ──────────────────────────────────────
    if all(t in adapters for t in ["sst2", "mrpc", "cola"]):
        print("\n─── STEP 6: Three-Task Merge (SST-2 + MRPC + CoLA) ───")
        for merge_name, merged in [
            ("Simple Average", simple_average_merge(
                {t: adapters[t] for t in ["sst2", "mrpc", "cola"]})),
            ("TIES (k=0.2)", ties_merge(
                {t: adapters[t] for t in ["sst2", "mrpc", "cola"]}, k=0.2)),
        ]:
            print(f"\n  ── {merge_name} ──")
            row = {"merge_method": merge_name, "tasks_merged": "sst2+mrpc+cola"}

            for eval_task, eval_clf in [("sst2", classifiers["sst2"]),
                                         ("mrpc", classifiers["mrpc"]),
                                         ("cola", classifiers["cola"])]:
                model = build_model_with_lora(
                    "roberta-base", merged, eval_clf,
                    TASK_CONFIG[eval_task]["num_labels"],
                    args.device, args.lora_alpha, args.lora_r
                )
                scores = evaluate(model, eval_loaders[eval_task], eval_task, args.device)
                metric_val   = list(scores.values())[0]
                baseline_val = list(baselines[eval_task].values())[0]
                retention    = (metric_val / baseline_val * 100) if baseline_val > 0 else 0
                row[f"{eval_task}_score"]     = metric_val
                row[f"{eval_task}_retention"] = retention
                print(f"    {eval_task}: {scores}  (retention: {retention:.1f}%)")
                del model
                torch.cuda.empty_cache()

            results_table.append(row)

    # ── Lambda sweep ──────────────────────────────────────────
    if "sst2" in adapters and "mrpc" in adapters:
        print("\n─── STEP 7: Lambda Sweep ───")
        sweep = lambda_sweep(
            adapters["sst2"], classifiers["sst2"],
            adapters["mrpc"], classifiers["mrpc"],
            eval_loaders["sst2"], eval_loaders["mrpc"],
            "sst2", "mrpc",
            tokenizer, args.device, args.lora_alpha, args.lora_r
        )

    # ── Final summary ─────────────────────────────────────────
    print("\n" + "=" * 60)
    print("  FINAL RESULTS")
    print("=" * 60)

    print("\n  BASELINES (individual adapters):")
    for task, scores in baselines.items():
        k = list(scores.keys())[0]
        v = list(scores.values())[0]
        print(f"    {task:>6}: {k} = {v:.2f}")

    print(f"\n  MERGED RESULTS:")
    print(f"  {'Method':<20} {'Tasks':<16} {'SST2':>7} {'Ret%':>6} {'MRPC':>7} {'Ret%':>6} {'CoLA':>7} {'Ret%':>6}")
    print(f"  {'─'*20} {'─'*16} {'─'*7} {'─'*6} {'─'*7} {'─'*6} {'─'*7} {'─'*6}")
    for row in results_table:
        s1 = f"{row.get('sst2_score', 0):.2f}"
        r1 = f"{row.get('sst2_retention', 0):.1f}"
        s2 = f"{row.get('mrpc_score', 0):.2f}"
        r2 = f"{row.get('mrpc_retention', 0):.1f}"
        s3 = f"{row.get('cola_score', '-')}"
        r3 = f"{row.get('cola_retention', '-')}"
        if isinstance(row.get('cola_score'), float):
            s3 = f"{row['cola_score']:.2f}"
            r3 = f"{row['cola_retention']:.1f}"
        print(f"  {row['merge_method']:<20} {row['tasks_merged']:<16} "
              f"{s1:>7} {r1:>6} {s2:>7} {r2:>6} {s3:>7} {r3:>6}")

    print(f"\n  Retention% = merged / individual × 100")
    print(f"  >97% Excellent | >93% Good | >88% Acceptable | <88% Interference")

    # ── Save JSON ─────────────────────────────────────────────
    output = {
        "baselines":            baselines,
        "adapter_similarities": sims,
        "merged_results":       results_table,
        "lambda_sweep":         sweep if "sst2" in adapters and "mrpc" in adapters else [],
    }
    out_path = os.path.join(args.output_dir, "merge_results.json")
    with open(out_path, "w") as f:
        json.dump(output, f, indent=2)
    print(f"\n  Results saved → {out_path}")
    print("=" * 60)


if __name__ == "__main__":
    main()
