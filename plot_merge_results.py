"""
Plot Merge Results — Generates graphs for presentation
=======================================================
Run this AFTER lora_adapter_merge.py has completed.

Usage:
  python plot_merge_results.py --results_dir ./merged_results

Produces:
  1. merge_comparison_bar.png   — bar chart: individual vs merged accuracy
  2. lambda_sweep.png           — line chart: accuracy vs merge ratio
  3. adapter_similarity.png     — heatmap: cosine similarity between adapters
  4. retention_chart.png        — retention % for each merge method
"""

import json
import argparse
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import os

def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--results_dir", default="./merged_results")
    parser.add_argument("--sweep_json",  default="./merged_results/lambda_sweep.json")
    return parser.parse_args()

def plot_merge_comparison(results, output_dir):
    """Bar chart comparing individual vs merged adapter accuracy."""

    baselines = results.get("baseline_scores") or results.get("baselines", {})
    merged    = results.get("merged_results", [])

    tasks  = ["sst2", "mrpc", "cola"]
    labels = ["SST-2\n(Accuracy)", "MRPC\n(F1)", "CoLA\n(MCC)"]

    # Individual adapter scores
    ind_scores = []
    for t in tasks:
        if t in baselines:
            val = baselines[t]
            # baselines[t] may be a dict {"accuracy": 94.6} or a plain number
            if isinstance(val, dict):
                ind_scores.append(list(val.values())[0])
            else:
                ind_scores.append(float(val))
        else:
            ind_scores.append(0)

    # Two-task merged scores (simple avg)
    avg_2task = next((r for r in merged if r["tasks_merged"] == "sst2+mrpc"
                      and r["merge_method"] == "Simple Average"), None)
    # Two-task merged scores (TIES)
    ties_2task = next((r for r in merged if r["tasks_merged"] == "sst2+mrpc"
                       and "TIES" in r["merge_method"] and "0.2" in r["merge_method"]), None)

    x = np.arange(len(tasks))
    width = 0.25

    fig, ax = plt.subplots(figsize=(10, 6))

    bars1 = ax.bar(x - width, ind_scores, width,
                   label="Individual Adapter", color="#185FA5", alpha=0.9)

    if avg_2task:
        avg_scores = [avg_2task.get(f"{t}_score", 0) for t in tasks]
        bars2 = ax.bar(x, avg_scores, width,
                       label="Simple Average Merge", color="#FF6B35", alpha=0.9)

    if ties_2task:
        ties_scores = [ties_2task.get(f"{t}_score", 0) for t in tasks]
        bars3 = ax.bar(x + width, ties_scores, width,
                       label="TIES Merge (k=0.2)", color="#28A745", alpha=0.9)

    # Add value labels on bars
    def label_bars(bars):
        for bar in bars:
            h = bar.get_height()
            if h > 0:
                ax.annotate(f"{h:.1f}",
                            xy=(bar.get_x() + bar.get_width() / 2, h),
                            xytext=(0, 3), textcoords="offset points",
                            ha='center', va='bottom', fontsize=8)

    label_bars(bars1)
    if avg_2task: label_bars(bars2)
    if ties_2task: label_bars(bars3)

    ax.set_xlabel("GLUE Task", fontsize=12)
    ax.set_ylabel("Score", fontsize=12)
    ax.set_title("Individual vs Merged LoRA Adapter Performance\n"
                 "RoBERTa-base | r=8 | α=16", fontsize=13, fontweight='bold')
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=11)
    ax.legend(fontsize=10)
    ax.set_ylim(0, 105)
    ax.grid(axis='y', alpha=0.3)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)

    plt.tight_layout()
    out = os.path.join(output_dir, "merge_comparison_bar.png")
    plt.savefig(out, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  Saved: {out}")

def plot_retention(results, output_dir):
    """Horizontal bar chart showing retention % for each merge method."""

    merged = results.get("merged_results", [])
    tasks  = ["sst2", "mrpc", "cola"]

    fig, axes = plt.subplots(1, len(tasks), figsize=(14, 5))
    colors = ["#185FA5", "#FF6B35", "#28A745", "#9B59B6", "#E74C3C"]

    for idx, task in enumerate(tasks):
        ax = axes[idx]
        methods = []
        retentions = []

        for row in merged:
            if f"{task}_retention" in row:
                methods.append(row["merge_method"])
                retentions.append(row[f"{task}_retention"])

        if not methods:
            ax.set_visible(False)
            continue

        y_pos = np.arange(len(methods))
        bar_colors = [colors[i % len(colors)] for i in range(len(methods))]
        bars = ax.barh(y_pos, retentions, color=bar_colors, alpha=0.85)

        # Add value labels
        for bar, val in zip(bars, retentions):
            ax.text(bar.get_width() - 1, bar.get_y() + bar.get_height()/2,
                    f"{val:.1f}%", ha='right', va='center',
                    color='white', fontsize=9, fontweight='bold')

        ax.axvline(x=95, color='green', linestyle='--', alpha=0.6, label='95% threshold')
        ax.axvline(x=88, color='orange', linestyle='--', alpha=0.6, label='88% threshold')
        ax.set_xlim(60, 102)
        ax.set_yticks(y_pos)
        ax.set_yticklabels([m.replace(" ", "\n") for m in methods], fontsize=8)
        ax.set_xlabel("Retention %", fontsize=10)
        ax.set_title(f"{task.upper()}\n(vs individual adapter)", fontsize=11, fontweight='bold')
        ax.grid(axis='x', alpha=0.3)
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)

    # Add legend to last visible axis
    green_line = plt.Line2D([0], [0], color='green', linestyle='--', label='95% (Excellent)')
    orange_line = plt.Line2D([0], [0], color='orange', linestyle='--', label='88% (Acceptable)')
    fig.legend(handles=[green_line, orange_line],
               loc='lower center', ncol=2, fontsize=9, bbox_to_anchor=(0.5, -0.05))

    fig.suptitle("Accuracy Retention After Adapter Merging\n"
                 "100% = no accuracy lost from merging",
                 fontsize=13, fontweight='bold')
    plt.tight_layout()
    out = os.path.join(output_dir, "retention_chart.png")
    plt.savefig(out, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  Saved: {out}")

def plot_similarity_heatmap(results, output_dir):
    """Heatmap of cosine similarities between all adapter pairs."""

    sims = results.get("adapter_similarities", {})
    if not sims:
        print("  No similarity data found.")
        return

    tasks = list(set(
        t for pair in sims.keys() for t in pair.split("_vs_")
    ))
    n = len(tasks)

    matrix = np.eye(n)  # diagonal = 1.0 (self-similarity)
    for i, t1 in enumerate(tasks):
        for j, t2 in enumerate(tasks):
            if i != j:
                key1 = f"{t1}_vs_{t2}"
                key2 = f"{t2}_vs_{t1}"
                if key1 in sims:
                    matrix[i][j] = sims[key1]
                    matrix[j][i] = sims[key1]
                elif key2 in sims:
                    matrix[i][j] = sims[key2]
                    matrix[j][i] = sims[key2]

    fig, ax = plt.subplots(figsize=(6, 5))
    im = ax.imshow(matrix, cmap='RdYlGn', vmin=-1, vmax=1, aspect='auto')
    plt.colorbar(im, ax=ax, label='Cosine Similarity')

    task_labels = [t.upper() for t in tasks]
    ax.set_xticks(range(n))
    ax.set_yticks(range(n))
    ax.set_xticklabels(task_labels, fontsize=11)
    ax.set_yticklabels(task_labels, fontsize=11)

    for i in range(n):
        for j in range(n):
            val = matrix[i][j]
            color = 'white' if abs(val) > 0.6 else 'black'
            ax.text(j, i, f"{val:.3f}", ha='center', va='center',
                    fontsize=11, color=color, fontweight='bold')

    ax.set_title("LoRA Adapter Cosine Similarity\n"
                 "~0 = orthogonal (good for merging)\n"
                 "~1 = similar (redundant merge)",
                 fontsize=11, fontweight='bold')

    plt.tight_layout()
    out = os.path.join(output_dir, "adapter_similarity_heatmap.png")
    plt.savefig(out, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  Saved: {out}")

def plot_lambda_sweep(sweep_data, output_dir):
    """Line plot of accuracy vs lambda for two-task merge."""

    if not sweep_data:
        print("  No lambda sweep data found.")
        return

    lambdas  = [r["lambda"] for r in sweep_data]
    sst2_acc = [r.get("sst2", 0) for r in sweep_data]
    mrpc_acc = [r.get("mrpc", 0) for r in sweep_data]
    avg_acc  = [(s + m) / 2 for s, m in zip(sst2_acc, mrpc_acc)]

    fig, ax = plt.subplots(figsize=(9, 5))

    ax.plot(lambdas, sst2_acc, 'o-', color='#185FA5',
            linewidth=2.5, markersize=7, label='SST-2 Accuracy')
    ax.plot(lambdas, mrpc_acc, 's-', color='#FF6B35',
            linewidth=2.5, markersize=7, label='MRPC F1')
    ax.plot(lambdas, avg_acc, '^--', color='#28A745',
            linewidth=2, markersize=6, alpha=0.7, label='Average')

    # Mark the best lambda
    best_idx = np.argmax(avg_acc)
    ax.axvline(x=lambdas[best_idx], color='gray', linestyle=':', alpha=0.8)
    ax.annotate(f"Best λ={lambdas[best_idx]:.1f}",
                xy=(lambdas[best_idx], avg_acc[best_idx]),
                xytext=(10, -15), textcoords='offset points',
                fontsize=9, color='gray')

    # Mark individual adapter scores (λ=1.0 → pure SST-2, λ=0.0 → pure MRPC)
    ax.annotate("← Pure MRPC", xy=(0.0, mrpc_acc[0]),
                xytext=(5, 5), textcoords='offset points', fontsize=8, color='#FF6B35')
    ax.annotate("Pure SST-2 →", xy=(1.0, sst2_acc[-1]),
                xytext=(-65, 5), textcoords='offset points', fontsize=8, color='#185FA5')

    ax.set_xlabel("λ (weight of SST-2 adapter)", fontsize=12)
    ax.set_ylabel("Score", fontsize=12)
    ax.set_title("Lambda Sweep: Optimal SST-2 / MRPC Merge Ratio\n"
                 "λ=0 → pure MRPC adapter | λ=1 → pure SST-2 adapter",
                 fontsize=12, fontweight='bold')
    ax.legend(fontsize=10)
    ax.set_xlim(-0.05, 1.05)
    ax.grid(alpha=0.3)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)

    plt.tight_layout()
    out = os.path.join(output_dir, "lambda_sweep.png")
    plt.savefig(out, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  Saved: {out}")

def main():
    args = parse_args()

    results_path = os.path.join(args.results_dir, "merge_results.json")
    if not os.path.exists(results_path):
        print(f"ERROR: Results file not found at {results_path}")
        print("Run lora_adapter_merge.py first.")
        return

    with open(results_path) as f:
        results = json.load(f)

    # Lambda sweep may be in the main JSON or a separate file
    sweep_data = results.get("lambda_sweep") or None
    sweep_path = os.path.join(args.results_dir, "lambda_sweep.json")
    if not sweep_data and os.path.exists(sweep_path):
        with open(sweep_path) as f:
            sweep_data = json.load(f)

    print("\n  Generating presentation graphs...")
    print("─" * 45)

    plot_merge_comparison(results, args.results_dir)
    plot_retention(results, args.results_dir)
    plot_similarity_heatmap(results, args.results_dir)
    if sweep_data:
        plot_lambda_sweep(sweep_data, args.results_dir)

    print("\n  All graphs saved to:", args.results_dir)
    print("  Copy these PNG files for your PowerPoint slides.")

if __name__ == "__main__":
    main()
