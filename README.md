# LoRA Adapter Merge

Research-style implementation for merging multiple task-specific LoRA adapters into a single model using weight-space merging and task arithmetic ideas.

The project evaluates adapter merging across GLUE-style tasks and compares retention across individual adapters, naive merges, and interference-aware strategies.

## Highlights

- Extracts LoRA A/B matrices from fine-tuned checkpoints.
- Injects LoRA deltas directly into base model weights.
- Supports multi-task adapter merging.
- Includes ablation and visualization scripts.
- Produces retention charts, merge comparison plots, lambda sweeps, and similarity heatmaps.

## Tech Stack

Python, PyTorch, Hugging Face Transformers, Datasets, NumPy, scikit-learn, Matplotlib.

## Files

- `lora_adapter_merge.py`: main adapter merge and evaluation pipeline.
- `rank_ablation.py`: rank and configuration ablation experiments.
- `plot_merge_results.py`: result visualization.
- `infer.py`: lightweight inference helper.
- `results/`: saved charts and JSON summary.

## Example

```bash
python lora_adapter_merge.py \
  --sst2_dir ./checkpoints/sst2 \
  --mrpc_dir ./checkpoints/mrpc \
  --cola_dir ./checkpoints/cola_v3 \
  --output_dir ./merged_results
```

Checkpoints are intentionally ignored by Git because model weights are large.

## What This Demonstrates

- Parameter-efficient fine-tuning.
- LoRA internals and delta-weight reconstruction.
- Model merging and multi-task interference analysis.
- ML experiment design and visualization.

