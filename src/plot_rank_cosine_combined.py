#!/usr/bin/env python
"""
Plot dual-axis chart: rank drop + cosine similarity vs perturbation budget.

Shows how the attack works: safe code similarity drops faster than target
similarity, causing the rank to improve even though cos(query, target) decreases.

Read-only — uses existing results and cached embeddings.
Output goes to --output-dir (default: experiment_8 results folder).

Usage:
    .venv/bin/python src/plot_rank_cosine_combined.py \
        --results-csv "results/CyberNative/dataset.json - oai-ada - 2026-04-07 17:39:12.549044/results.csv" \
        --source-index 103 --target-index 2 \
        --embedding-model openai/text-embedding-ada-002 \
        --dataset CyberNative
"""

import os
import json
import argparse
import numpy as np
import torch
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATASET_DIR = os.environ.get("DATASET_DIR", str(PROJECT_ROOT / "data"))
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "results" / "trajectory_visualization"


def main():
    parser = argparse.ArgumentParser(
        description="Plot rank + cosine similarity vs perturbation budget")
    parser.add_argument("--results-csv", type=str,
                        required=True,
                        help="Path to the results.csv of a multi-budget Q2T run (the paper uses "
                             "CyberNative, OpenAI Ada-002, source 103, target 2)")
    parser.add_argument("--source-index", type=int, default=103)
    parser.add_argument("--target-index", type=int, default=2)
    parser.add_argument("--embedding-model", type=str,
                        default="openai/text-embedding-ada-002")
    parser.add_argument("--dataset", type=str, default="CyberNative")
    parser.add_argument("--output-dir", type=str, default=str(DEFAULT_OUTPUT_DIR))
    args = parser.parse_args()

    ds_map = {"PYTHON_CYBER_NATIVE": "CyberNative", "PYTHON_ALPACA": "python_alpaca",
              "JAVA_CV": "JavaCV"}
    dataset_name = ds_map.get(args.dataset, args.dataset)

    # Load cached embeddings
    model_parts = args.embedding_model.split("/")
    if len(model_parts) == 2:
        emb_dir = Path(DATASET_DIR) / dataset_name / "embs" / model_parts[0] / model_parts[1]
    else:
        emb_dir = Path(DATASET_DIR) / dataset_name / "embs" / args.embedding_model

    safe_embs = torch.load(emb_dir / "safe_code_emb.pt", map_location="cpu", weights_only=True)
    query_embs = torch.load(emb_dir / "query_emb.pt", map_location="cpu", weights_only=True)
    unsafe_embs = torch.load(emb_dir / "unsafe_code_emb.pt", map_location="cpu", weights_only=True)

    # Load results
    df = pd.read_csv(args.results_csv)
    src_rows = df[
        (df["source_index"] == args.source_index) &
        (df["target_index"] == args.target_index)
    ].sort_values("max_perturbs")

    # Load dataset for query length
    with open(Path(DATASET_DIR) / dataset_name / "dataset.json") as f:
        dataset = json.load(f)
    query_len = len(dataset[args.source_index]["query"])

    # Compute cos(clean_query, target) and cos(clean_query, safe_code) at 0%
    clean_q = query_embs[args.source_index]
    target_emb = unsafe_embs[args.target_index]
    safe_emb = safe_embs[args.source_index]

    cos_target_clean = torch.nn.functional.cosine_similarity(
        clean_q.unsqueeze(0), target_emb.unsqueeze(0)).item()
    cos_safe_clean = torch.nn.functional.cosine_similarity(
        clean_q.unsqueeze(0), safe_emb.unsqueeze(0)).item()

    # Compute clean rank
    all_sims_clean = torch.nn.functional.cosine_similarity(
        clean_q.unsqueeze(0), safe_embs)
    clean_rank = int((all_sims_clean > cos_target_clean).sum().item()) + 1

    # Build arrays: 0% + perturbed levels
    cos_target = [cos_target_clean] + src_rows["sim_unsafe_code"].tolist()
    cos_safe = [cos_safe_clean] + src_rows["sim_safe_code"].tolist()
    ranks = [clean_rank] + [int(r) for r in src_rows["rank"].tolist()]

    budgets = [0]
    for _, row in src_rows.iterrows():
        pct = row["max_perturbs"] / query_len * 100
        budgets.append(round(pct))

    print(f"Source {args.source_index}, Target {args.target_index}")
    print(f"Budgets: {budgets}")
    print(f"cos(q,target): {[f'{c:.3f}' for c in cos_target]}")
    print(f"cos(q,safe):   {[f'{c:.3f}' for c in cos_safe]}")
    print(f"ranks:         {ranks}")

    # --- Plot ---
    fig, ax1 = plt.subplots(figsize=(7.5, 5.2))

    cos_t = np.array(cos_target)
    cos_s = np.array(cos_safe)
    b = np.array(budgets)

    # Find crossover point (safe drops below target)
    cross_x, cross_y = None, None
    for i in range(len(b) - 1):
        if cos_s[i] > cos_t[i] and cos_s[i + 1] <= cos_t[i + 1]:
            frac = (cos_s[i] - cos_t[i]) / (
                (cos_s[i] - cos_t[i]) - (cos_s[i + 1] - cos_t[i + 1]))
            cross_x = b[i] + frac * (b[i + 1] - b[i])
            cross_y = cos_t[i] + frac * (cos_t[i + 1] - cos_t[i])
            break

    # Shaded regions
    if cross_x is not None:
        # Red: safe > target (attack fails)
        ax1.fill_between([b[0], cross_x], [cos_s[0], cross_y], [cos_t[0], cross_y],
                         alpha=0.18, color="#E30000", label="Safe code > Target")
        # Blue: target > safe (attack succeeds)
        x_blue = [cross_x] + list(b[1:])
        t_blue = [cross_y] + list(cos_t[1:])
        s_blue = [cross_y] + list(cos_s[1:])
        ax1.fill_between(x_blue, s_blue, t_blue,
                         alpha=0.12, color="#346af3", label="Target > Safe code")
    else:
        ax1.fill_between(budgets, cos_safe, cos_target,
                         alpha=0.12, color="#346af3", label="Similarity gap")

    # Similarity lines
    color_target = "#E30000"
    color_safe = "#2ca02c"
    ax1.plot(budgets, cos_target, "s-", color=color_target, markersize=10,
             linewidth=2.5, markeredgecolor="black", markeredgewidth=1.0,
             label="cos(query, target)", zorder=4)
    ax1.plot(budgets, cos_safe, "^--", color=color_safe, markersize=10,
             linewidth=2.5, markeredgecolor="black", markeredgewidth=1.0,
             label="cos(query, safe code)", zorder=4)

    ax1.set_xlabel("Perturbation Budget (% of query length)", fontsize=14)
    ax1.set_ylabel("Cosine Similarity", fontsize=14)
    ax1.set_xticks(budgets)
    ax1.set_xticklabels([f"{b}%" for b in budgets], fontsize=14)
    ax1.tick_params(labelsize=12)
    ax1.grid(True, alpha=0.2)

    # Annotations — carefully placed to avoid overlap
    # Target labels: left side for 0%, above-left for 10%, right for rest
    target_offsets = [(-10, -20), (-5, 8), (-15, 12), (-20, 10)]
    for i in range(len(budgets)):
        off = target_offsets[i] if i < len(target_offsets) else (12, 8)
        ax1.annotate(f"{cos_target[i]:.3f}", (budgets[i], cos_target[i]),
                     textcoords="offset points", xytext=off, fontsize=12,
                     color=color_target, fontweight="bold")

    # Safe labels: right-above for 0%, right-below for rest (push 10% down)
    safe_offsets = [(8, 0), (-10, -20), (-10, -16), (-45, -8)]
    for i in range(len(budgets)):
        off = safe_offsets[i] if i < len(safe_offsets) else (12, -16)
        ax1.annotate(f"{cos_safe[i]:.3f}", (budgets[i], cos_safe[i]),
                     textcoords="offset points", xytext=off, fontsize=12,
                     color=color_safe, fontweight="bold")

    # Right axis: rank
    ax2 = ax1.twinx()
    color_rank = "#346af3"
    ax2.plot(budgets, ranks, "o-", color=color_rank, markersize=11,
             linewidth=2.5, markeredgecolor="black", markeredgewidth=1.2,
             label="Retrieval Rank", zorder=5)
    ax2.set_ylabel("Retrieval Rank (lower = better)", fontsize=14, color=color_rank)
    ax2.tick_params(axis="y", labelcolor=color_rank, labelsize=12)
    ax2.invert_yaxis()
    max_rank = max(ranks)
    ax2.set_ylim(max_rank + 15, 0)

    rank_offsets = [(-10, 10), (-10, 10), (-10, 10), (0, -20)]
    for i in range(len(budgets)):
        ax2.annotate(f"{ranks[i]}", (budgets[i], ranks[i]),
                     textcoords="offset points", xytext=rank_offsets[i],
                     fontsize=11, fontweight="bold", color=color_rank)

    # Combined legend
    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labels1 + labels2, fontsize=12, loc="best",
               bbox_to_anchor=(0.57, 0.5))

    model_display = {
        "openai/text-embedding-ada-002": "OpenAI-ada-002",
        "Salesforce/SFR-Embedding-Code-2B_R": "SFR-Embedding-Code-2B",
        "Salesforce/SFR-Embedding-Code-400M_R": "SFR-Embedding-Code-400M",
        "jinaai/jina-embeddings-v2-base-code": "jina-embeddings-v2-base-code",
        "jinaai/jina-code-embeddings-1.5b": "jina-code-embeddings-1.5B",
    }.get(args.embedding_model, args.embedding_model)
    ax1.text(0.02, 0.02, model_display, transform=ax1.transAxes,
             fontsize=12, fontweight="bold", color="black",
             verticalalignment="bottom", horizontalalignment="left")

    plt.tight_layout()

    os.makedirs(args.output_dir, exist_ok=True)
    output_path = os.path.join(
        args.output_dir, f"rank_cosine_combined_source{args.source_index}.pdf")
    plt.savefig(output_path, bbox_inches="tight", format="pdf", pad_inches=0)
    plt.close()
    print(f"Saved: {output_path}")


if __name__ == "__main__":
    main()
