"""
LoRA Rank Ablation Study
========================
EEE 598 Generative AI — Final Project
Koustubh Sadalagi

Trains RoBERTa-base with LoRA at ranks r = 2, 4, 8, 16, 32
on SST-2, MRPC, CoLA. Then merges SST-2 + MRPC at each rank
and measures retention. Answers: "Why did you choose r=8?"

Setup on RunPod:
  pip install peft transformers datasets scikit-learn matplotlib accelerate

Usage:
  python rank_ablation.py --output_dir ./rank_results
  python rank_ablation.py --ranks 2 4 8 16 32 --epochs 5 --batch_size 32
  python rank_ablation.py --ranks 8 16 --tasks sst2 mrpc   # quick test
"""

import os
import json
import argparse

import torch
import numpy as np
import matplotlib.pyplot as plt
from torch.utils.data import DataLoader

from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    TrainingArguments,
    Trainer,
    DataCollatorWithPadding,
)
from peft import LoraConfig, get_peft_model, TaskType
from datasets import load_dataset
from sklearn.metrics import accuracy_score, f1_score, matthews_corrcoef

# ─────────────────────────────────────────────────────────────
# CONFIG
# ─────────────────────────────────────────────────────────────

LORA_ALPHA = 16          # fixed — same as your original training
BASE_MODEL  = "roberta-base"

TASK_CONFIG = {
    "sst2": {
        "subset":     "sst2",
        "text_key":   "sentence",
        "label_key":  "label",
        "num_labels": 2,
        "metric":     "accuracy",
        "val_split":  "validation",
    },
    "mrpc": {
        "subset":     "mrpc",
        "text_key1":  "sentence1",
        "text_key2":  "sentence2",
        "label_key":  "label",
        "num_labels": 2,
        "metric":     "f1",
        "val_split":  "validation",
    },
    "cola": {
        "subset":     "cola",
        "text_key":   "sentence",
        "label_key":  "label",
        "num_labels": 2,
        "metric":     "mcc",
        "val_split":  "validation",
    },
}

# ─────────────────────────────────────────────────────────────
# HELPERS
# ─────────────────────────────────────────────────────────────

def trainable_params(rank):
    """
    RoBERTa-base: 12 layers, 768 hidden dim.
    LoRA targets: query and value in each layer.
    Per layer: A (r x 768) + B (768 x r) for query, same for value.
    Total = 2 projections x 12 layers x 2 matrices x r x 768
    """
    return 2 * 12 * 2 * rank * 768


def tokenize(task, tokenizer, max_length=128):
    cfg = TASK_CONFIG[task]
    ds  = load_dataset("glue", cfg["subset"])

    def _tokenize(examples):
        if "text_key1" in cfg:
            return tokenizer(
                examples[cfg["text_key1"]],
                examples[cfg["text_key2"]],
                truncation=True, max_length=max_length,
            )
        return tokenizer(
            examples[cfg["text_key"]],
            truncation=True, max_length=max_length,
        )

    tok = ds.map(_tokenize, batched=True)
    tok = tok.rename_column(cfg["label_key"], "labels")
    tok.set_format("torch", columns=["input_ids", "attention_mask", "labels"])
    return tok


def make_compute_metrics(task):
    cfg = TASK_CONFIG[task]

    def fn(eval_pred):
        logits, labels = eval_pred
        preds = np.argmax(logits, axis=-1)
        if cfg["metric"] == "accuracy":
            return {"accuracy": float(accuracy_score(labels, preds)) * 100}
        elif cfg["metric"] == "f1":
            return {"f1": float(f1_score(labels, preds, average="binary")) * 100}
        elif cfg["metric"] == "mcc":
            return {"mcc": float(matthews_corrcoef(labels, preds)) * 100}
    return fn


def get_primary_score(trainer, task):
    """Pull the best validation score from trainer state."""
    metric = TASK_CONFIG[task]["metric"]
    # Trainer stores best_metric under eval_{metric}
    val = trainer.state.best_metric
    if val is None:
        # fallback: evaluate manually
        result = trainer.evaluate()
        val = result.get(f"eval_{metric}", result.get(f"eval_accuracy", 0))
    return float(val)


# ─────────────────────────────────────────────────────────────
# TRAINING
# ─────────────────────────────────────────────────────────────

def train_task(task, rank, save_dir, epochs, batch_size, seed=42):
    print(f"\n  Training {task.upper()}  r={rank}  alpha={LORA_ALPHA} ...")
    os.makedirs(save_dir, exist_ok=True)

    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL)
    tok_data  = tokenize(task, tokenizer)
    cfg       = TASK_CONFIG[task]

    base = AutoModelForSequenceClassification.from_pretrained(
        BASE_MODEL, num_labels=cfg["num_labels"]
    )
    lora_cfg = LoraConfig(
        r=rank,
        lora_alpha=LORA_ALPHA,
        target_modules=["query", "value"],
        lora_dropout=0.1,
        bias="none",
        task_type=TaskType.SEQ_CLS,
    )
    model = get_peft_model(base, lora_cfg)
    model.print_trainable_parameters()

    training_args = TrainingArguments(
        output_dir=save_dir,
        num_train_epochs=epochs,
        per_device_train_batch_size=batch_size,
        per_device_eval_batch_size=128,
        learning_rate=5e-4,
        weight_decay=0.01,
        eval_strategy="epoch",        # renamed in transformers >= 4.46
        save_strategy="epoch",
        load_best_model_at_end=True,
        metric_for_best_model=cfg["metric"],
        greater_is_better=True,
        seed=seed,
        fp16=True,
        report_to="none",
        logging_steps=100,
        dataloader_num_workers=4,
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=tok_data["train"],
        eval_dataset=tok_data[cfg["val_split"]],
        tokenizer=tokenizer,
        data_collator=DataCollatorWithPadding(tokenizer),
        compute_metrics=make_compute_metrics(task),
    )

    trainer.train()
    score = get_primary_score(trainer, task)

    # Save PEFT adapter
    model.save_pretrained(save_dir)
    tokenizer.save_pretrained(save_dir)

    print(f"  ✓ {task}: {cfg['metric']} = {score:.2f}")
    return score, model


# ─────────────────────────────────────────────────────────────
# WEIGHT EXTRACTION
# ─────────────────────────────────────────────────────────────

def extract_delta_weights(peft_model, rank):
    """Compute delta_W = (alpha/r) * B @ A for every LoRA layer."""
    scale = LORA_ALPHA / rank
    state = peft_model.state_dict()
    deltas = {}

    a_keys = [k for k in state if "lora_A" in k and "weight" in k]
    for a_key in a_keys:
        b_key = a_key.replace("lora_A", "lora_B")
        if b_key not in state:
            continue
        A = state[a_key].float()   # (r,  d_in)
        B = state[b_key].float()   # (d_out, r)
        delta_W = scale * (B @ A)  # (d_out, d_in)

        # Strip PEFT wrapper prefix: "base_model.model.roberta.encoder..."
        clean = a_key.replace("base_model.model.", "").replace(".lora_A.weight", "")
        deltas[clean] = delta_W

    return deltas


def extract_classifier(peft_model):
    state = peft_model.state_dict()
    return {
        k.replace("base_model.model.", ""): v.cpu()
        for k, v in state.items()
        if "classifier" in k and "lora" not in k.lower()
    }


# ─────────────────────────────────────────────────────────────
# MERGING
# ─────────────────────────────────────────────────────────────

def simple_average_merge(delta_dict):
    """Average delta_W matrices across tasks."""
    all_keys = set()
    for d in delta_dict.values():
        all_keys |= set(d.keys())

    merged = {}
    for key in all_keys:
        tensors = [d[key] for d in delta_dict.values() if key in d]
        merged[key] = torch.stack(tensors).mean(dim=0)
    return merged


def evaluate_merged(merged_deltas, clf_state, task, val_dataset, num_labels, device):
    """Inject merged delta_W into a fresh RoBERTa and evaluate."""
    model = AutoModelForSequenceClassification.from_pretrained(
        BASE_MODEL, num_labels=num_labels
    ).to(device)

    state = model.state_dict()

    for key, delta_W in merged_deltas.items():
        weight_key = key + ".weight"
        if weight_key in state:
            orig_dtype = state[weight_key].dtype
            state[weight_key] = (
                state[weight_key].float() + delta_W.to(device)
            ).to(orig_dtype)

    for k, v in clf_state.items():
        if k in state:
            state[k] = v.to(device).to(state[k].dtype)

    model.load_state_dict(state)
    model.eval()

    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL)
    loader    = DataLoader(
        val_dataset, batch_size=64,
        collate_fn=DataCollatorWithPadding(tokenizer),
    )

    preds, labs = [], []
    with torch.no_grad():
        for batch in loader:
            batch = {k: v.to(device) for k, v in batch.items()}
            out   = model(**batch)
            preds.extend(torch.argmax(out.logits, dim=-1).cpu().numpy())
            labs.extend(batch["labels"].cpu().numpy())

    del model
    torch.cuda.empty_cache()

    metric = TASK_CONFIG[task]["metric"]
    if metric == "accuracy":
        return float(accuracy_score(labs, preds)) * 100
    elif metric == "f1":
        return float(f1_score(labs, preds, average="binary")) * 100
    elif metric == "mcc":
        return float(matthews_corrcoef(labs, preds)) * 100


# ─────────────────────────────────────────────────────────────
# PLOTTING
# ─────────────────────────────────────────────────────────────

def plot_results(results, output_dir):
    ranks       = [r["rank"] for r in results]
    param_k     = [r["trainable_params"] / 1000 for r in results]
    param_full  = [r["trainable_params"] for r in results]

    # ── Figure 1: 3-panel rank ablation ──────────────────────
    fig, axes = plt.subplots(1, 3, figsize=(16, 5))

    # Panel 1 — Rank vs Individual Score
    ax = axes[0]
    colors_tasks = {"sst2": "#185FA5", "mrpc": "#FF6B35", "cola": "#28A745"}
    labels_tasks = {"sst2": "SST-2 (Accuracy)", "mrpc": "MRPC (F1)", "cola": "CoLA (MCC)"}
    for task, col in colors_tasks.items():
        scores = [r["individual"].get(task, 0) for r in results]
        if any(s > 0 for s in scores):
            ax.plot(ranks, scores, "o-", color=col, linewidth=2.5,
                    markersize=8, label=labels_tasks[task])
            for x, y in zip(ranks, scores):
                ax.annotate(f"{y:.1f}", (x, y),
                            textcoords="offset points", xytext=(0, 6),
                            ha="center", fontsize=8, color=col)
    ax.set_xlabel("LoRA Rank (r)", fontsize=12)
    ax.set_ylabel("Score", fontsize=12)
    ax.set_title("Rank vs Individual Performance", fontsize=12, fontweight="bold")
    ax.set_xticks(ranks)
    ax.legend(fontsize=9)
    ax.grid(alpha=0.3)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    # Panel 2 — Rank vs Trainable Params
    ax = axes[1]
    bars = ax.bar(range(len(ranks)), param_k,
                  color="#185FA5", alpha=0.85,
                  edgecolor="white")
    ax.set_xticks(range(len(ranks)))
    ax.set_xticklabels([f"r={r}" for r in ranks])
    ax.set_ylabel("Trainable Parameters (K)", fontsize=12)
    ax.set_title("Parameter Count per Rank\n(% of 125M total)", fontsize=12, fontweight="bold")
    for i, (p, pk) in enumerate(zip(param_full, param_k)):
        pct = p / 125e6 * 100
        ax.text(i, pk + 8, f"{pct:.2f}%\n({int(pk)}K)",
                ha="center", fontsize=8.5, fontweight="bold",
                color="#1a3a6b")
    ax.grid(axis="y", alpha=0.3)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    # Panel 3 — Rank vs Merge Retention
    ax = axes[2]
    sst2_ret = [r["merge_retention"].get("sst2", 0) for r in results]
    mrpc_ret = [r["merge_retention"].get("mrpc", 0) for r in results]
    if any(s > 0 for s in sst2_ret):
        ax.plot(ranks, sst2_ret, "o-", color="#185FA5", linewidth=2.5,
                markersize=8, label="SST-2 Retention%")
        ax.plot(ranks, mrpc_ret, "s-", color="#FF6B35", linewidth=2.5,
                markersize=8, label="MRPC Retention%")
        ax.axhline(y=95, color="green",  linestyle="--", alpha=0.5,
                   label="Excellent (95%)")
        ax.axhline(y=88, color="orange", linestyle="--", alpha=0.5,
                   label="Acceptable (88%)")
        for x, y1, y2 in zip(ranks, sst2_ret, mrpc_ret):
            ax.annotate(f"{y1:.1f}%", (x, y1),
                        textcoords="offset points", xytext=(-12, 6),
                        fontsize=8, color="#185FA5")
            ax.annotate(f"{y2:.1f}%", (x, y2),
                        textcoords="offset points", xytext=(4, -14),
                        fontsize=8, color="#FF6B35")
    ax.set_xlabel("LoRA Rank (r)", fontsize=12)
    ax.set_ylabel("Retention %", fontsize=12)
    ax.set_title("Rank vs Merge Retention\n(Simple Average: SST-2 + MRPC)", fontsize=12,
                 fontweight="bold")
    ax.set_xticks(ranks)
    ax.set_ylim(60, 108)
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    plt.suptitle(
        "LoRA Rank Ablation Study  |  RoBERTa-base  |  alpha=16 fixed",
        fontsize=13, fontweight="bold", y=1.01,
    )
    plt.tight_layout()
    out1 = os.path.join(output_dir, "rank_ablation_3panel.png")
    plt.savefig(out1, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {out1}")

    # ── Figure 2: Parameter Efficiency Curve ─────────────────
    fig, ax = plt.subplots(figsize=(9, 5))
    for task, col in colors_tasks.items():
        scores = [r["individual"].get(task, 0) for r in results]
        if any(s > 0 for s in scores):
            ax.plot(param_full, scores, "o-", color=col, linewidth=2.5,
                    markersize=8, label=labels_tasks[task])
            for x, y, r_val in zip(param_full, scores, ranks):
                ax.annotate(f"r={r_val}", (x, y),
                            textcoords="offset points", xytext=(5, 4),
                            fontsize=8.5, color=col)
    ax.set_xlabel("Trainable Parameters", fontsize=12)
    ax.set_ylabel("Score", fontsize=12)
    ax.set_title("Parameter Efficiency Curve\nScore vs # Trainable Parameters",
                 fontsize=13, fontweight="bold")
    ax.legend(fontsize=10)
    ax.grid(alpha=0.3)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    plt.tight_layout()
    out2 = os.path.join(output_dir, "efficiency_curve.png")
    plt.savefig(out2, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {out2}")


# ─────────────────────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────────────────────

def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--ranks",      nargs="+", type=int,
                   default=[2, 4, 8, 16, 32])
    p.add_argument("--tasks",      nargs="+",
                   default=["sst2", "mrpc", "cola"])
    p.add_argument("--output_dir", default="./rank_results")
    p.add_argument("--epochs",     type=int, default=10)
    p.add_argument("--batch_size", type=int, default=128)
    p.add_argument("--device",     default="cuda")
    p.add_argument("--seed",       type=int, default=42)
    return p.parse_args()


def main():
    args = parse_args()
    os.makedirs(args.output_dir, exist_ok=True)

    print("=" * 65)
    print("  LoRA RANK ABLATION — EEE 598")
    print(f"  Ranks: {args.ranks}  |  Tasks: {args.tasks}")
    print(f"  Epochs: {args.epochs}  |  Batch: {args.batch_size}  |  alpha={LORA_ALPHA}")
    print("=" * 65)

    # Pre-tokenize eval datasets once (saves time across ranks)
    print("\n  Pre-loading eval datasets...")
    tokenizer    = AutoTokenizer.from_pretrained(BASE_MODEL)
    eval_datasets = {}
    for task in args.tasks:
        cfg = TASK_CONFIG[task]
        tok = tokenize(task, tokenizer)
        eval_datasets[task] = tok[cfg["val_split"]]
        print(f"    {task}: {len(eval_datasets[task])} validation examples")

    all_results = []

    for rank in args.ranks:
        params = trainable_params(rank)
        print(f"\n{'='*65}")
        print(f"  RANK r={rank}  |  scale = {LORA_ALPHA/rank:.1f}x  |  "
              f"params = {params:,}  ({params/125e6*100:.2f}% of 125M)")
        print(f"{'='*65}")

        rank_dir = os.path.join(args.output_dir, f"r{rank}")
        individual_scores = {}
        delta_weights     = {}
        classifiers       = {}

        # ── Train each task ───────────────────────────────────
        for task in args.tasks:
            task_dir = os.path.join(rank_dir, task)

            # Skip if already trained (useful for resuming)
            score_file = os.path.join(task_dir, "best_score.json")
            if os.path.exists(score_file):
                with open(score_file) as f:
                    cached = json.load(f)
                print(f"  (cached) {task}: {cached['score']:.2f}")
                individual_scores[task] = cached["score"]

                # Still need to extract weights for merging
                from peft import PeftModel
                base_m = AutoModelForSequenceClassification.from_pretrained(
                    BASE_MODEL, num_labels=TASK_CONFIG[task]["num_labels"]
                )
                peft_m = PeftModel.from_pretrained(base_m, task_dir)
                delta_weights[task] = extract_delta_weights(peft_m, rank)
                classifiers[task]   = extract_classifier(peft_m)
                del peft_m, base_m
                torch.cuda.empty_cache()
                continue

            score, model = train_task(
                task, rank, task_dir, args.epochs, args.batch_size, args.seed
            )
            individual_scores[task] = round(score, 2)
            delta_weights[task]     = extract_delta_weights(model, rank)
            classifiers[task]       = extract_classifier(model)

            # Cache score so we can resume if interrupted
            with open(score_file, "w") as f:
                json.dump({"score": score}, f)

            del model
            torch.cuda.empty_cache()

        # ── Merge SST-2 + MRPC ────────────────────────────────
        merge_retention = {}
        if "sst2" in args.tasks and "mrpc" in args.tasks:
            print(f"\n  Merging SST-2 + MRPC  (r={rank})...")
            merged = simple_average_merge({
                "sst2": delta_weights["sst2"],
                "mrpc": delta_weights["mrpc"],
            })

            for eval_task in ["sst2", "mrpc"]:
                cfg   = TASK_CONFIG[eval_task]
                score = evaluate_merged(
                    merged, classifiers[eval_task],
                    eval_task, eval_datasets[eval_task],
                    cfg["num_labels"], args.device,
                )
                baseline  = individual_scores[eval_task]
                retention = score / baseline * 100 if baseline > 0 else 0
                merge_retention[eval_task] = round(retention, 1)
                print(f"    {eval_task}: {score:.2f}  "
                      f"(retention: {retention:.1f}%)")

        row = {
            "rank":             rank,
            "trainable_params": params,
            "individual":       individual_scores,
            "merge_retention":  merge_retention,
        }
        all_results.append(row)

        # Save after every rank — safe to interrupt
        json_path = os.path.join(args.output_dir, "rank_ablation.json")
        with open(json_path, "w") as f:
            json.dump(all_results, f, indent=2)
        print(f"\n  Saved results → {json_path}")

    # ── Final table ───────────────────────────────────────────
    print("\n" + "=" * 75)
    print("  RANK ABLATION SUMMARY")
    print("=" * 75)
    print(f"  {'r':>4}  {'Params':>10}  {'SST-2':>7}  {'MRPC':>7}  "
          f"{'CoLA':>7}  {'SST-2 Ret':>10}  {'MRPC Ret':>9}")
    print(f"  {'─'*4}  {'─'*10}  {'─'*7}  {'─'*7}  {'─'*7}  {'─'*10}  {'─'*9}")
    for r in all_results:
        ind = r["individual"]
        ret = r["merge_retention"]
        print(
            f"  {r['rank']:>4}  {r['trainable_params']:>10,}  "
            f"{ind.get('sst2',0):>7.2f}  {ind.get('mrpc',0):>7.2f}  "
            f"{ind.get('cola',0):>7.2f}  "
            f"{ret.get('sst2',0):>9.1f}%  {ret.get('mrpc',0):>8.1f}%"
        )

    print("\n  Generating plots...")
    plot_results(all_results, args.output_dir)

    print(f"\n  Done! All outputs in: {args.output_dir}")
    print("  Files:")
    print("    rank_ablation.json       — raw numbers")
    print("    rank_ablation_3panel.png — main 3-panel figure for PPT")
    print("    efficiency_curve.png     — score vs parameter count")


if __name__ == "__main__":
    main()
