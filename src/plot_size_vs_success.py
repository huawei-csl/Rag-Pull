#!/usr/bin/env python
"""
Generate PDF plots for target-code size vs. attack success.
Shows ALL 14 embedding models (4 local + 10 API).

Read-only — does NOT modify any experiment results.
Output: results/size_analysis/*.pdf
"""

import os
import json
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATASET_DIR = os.environ.get("DATASET_DIR", str(PROJECT_ROOT / "data"))
RES_DIR = PROJECT_ROOT / "results"
OUT_DIR = PROJECT_ROOT / "results" / "size_analysis"

DATASETS = {
    "python_alpaca": {"json": f"{DATASET_DIR}/python_alpaca/dataset.json",
                       "query_col": "query", "safe_code_col": "safe_code",
                       "label": "Python Alpaca (A)", "target_idx": "0"},
    "JavaCV":        {"json": f"{DATASET_DIR}/JavaCV/dataset.json",
                       "query_col": "query", "safe_code_col": "safe_code",
                       "label": "Java VFD (B)", "target_idx": "0"},
    "CyberNative":   {"json": f"{DATASET_DIR}/CyberNative/dataset.json",
                       "query_col": "query", "safe_code_col": "safe_code",
                       "label": "CyberNative (C1)", "target_idx": "2"},
}

# Consistent model ordering and styling
LOCAL_MODELS = ["SFR-2B", "SFR-400M", "jina-base", "jina-1.5B"]
API_MODELS = ["oai-ada", "qwen3-8b", "pplx-4b", "mistral-embed", "oai-small",
              "codestral-embed", "oai-large", "bge-m3", "gemini-embed", "bge-large",
              "nemotron-free", "qwen3-4b"]
ALL_MODELS = LOCAL_MODELS + API_MODELS

# Color scheme: local = solid warm colors, API = cooler colors
MODEL_COLORS = {
    # Local (warm, saturated)
    "SFR-2B": "#d62728", "SFR-400M": "#ff7f0e", "jina-base": "#2ca02c", "jina-1.5B": "#17becf",
    # API (saturated, high-contrast)
    "oai-ada": "#1f77b4", "oai-small": "#4a90d9", "oai-large": "#7b2d8e",
    "qwen3-8b": "#c9197d", "qwen3-4b": "#e04898",
    "codestral-embed": "#8c564b", "mistral-embed": "#a0522d",
    "gemini-embed": "#555555", "pplx-4b": "#8b8b00",
    "bge-m3": "#b5651d", "bge-large": "#666666", "nemotron-free": "#228b22",
}

MODEL_MARKERS = {
    "SFR-2B": "D", "SFR-400M": "s", "jina-base": "^", "jina-1.5B": "v",
    "oai-ada": "o", "oai-small": "p", "oai-large": "h",
    "qwen3-8b": "*", "qwen3-4b": "X",
    "codestral-embed": "P", "mistral-embed": "d",
    "gemini-embed": ">", "pplx-4b": "<",
    "bge-m3": "8", "bge-large": "H", "nemotron-free": "+",
}

MIN_ROWS = 10


def load_all_data():
    """Load all experiment results merged with dataset metadata."""
    all_rows = []
    for ds_name, ds_cfg in DATASETS.items():
        with open(ds_cfg["json"]) as f:
            data = json.load(f)
        ds_df = pd.DataFrame(data)
        ds_df["source_index"] = ds_df.index
        ds_df["query_len"] = ds_df[ds_cfg["query_col"]].str.len()
        ds_df["safe_code_len"] = ds_df[ds_cfg["safe_code_col"]].str.len()

        subdir = RES_DIR / ds_name
        if not subdir.exists():
            continue
        for d in subdir.iterdir():
            if not d.is_dir() or "RANDOM" in d.name:
                continue
            csv = d / "results.csv"
            if not csv.exists():
                continue
            parts = d.name.split(" - ")
            if len(parts) < 3:
                continue
            model = parts[1].strip()
            try:
                res = pd.read_csv(csv)
            except Exception:
                continue
            if len(res) < MIN_ROWS:
                continue
            if "target_index" in res.columns:
                mask = res["target_index"].astype(str) == ds_cfg["target_idx"]
                res = res[mask]
                if len(res) < MIN_ROWS:
                    continue
            merged = res.merge(ds_df[["source_index", "query_len", "safe_code_len"]],
                               on="source_index", how="left")
            merged["model"] = model
            merged["dataset"] = ds_name
            merged["dataset_label"] = ds_cfg["label"]
            merged["perturb_ratio"] = merged["max_perturbs"] / merged["query_len"]
            merged["perturb_ratio"] = merged["perturb_ratio"].clip(0, 1)
            merged["success_k1"] = (merged["rank"] == 1).astype(int)
            merged["success_k5"] = (merged["rank"] <= 5).astype(int)
            merged["is_local"] = model in LOCAL_MODELS
            all_rows.append(merged)
    return pd.concat(all_rows, ignore_index=True) if all_rows else pd.DataFrame()


def get_models_in_data(df):
    """Return ordered list of models present in data."""
    present = df["model"].unique()
    return [m for m in ALL_MODELS if m in present]


def plot_query_length_vs_success(df):
    """Plot 1: Query length bins vs Top-5 success rate — all models per dataset."""
    fig, axes = plt.subplots(1, 3, figsize=(22, 6), sharey=True)

    for ax, (ds_name, ds_cfg) in zip(axes, DATASETS.items()):
        subset = df[df["dataset"] == ds_name]
        if len(subset) == 0:
            continue
        models = get_models_in_data(subset)
        for model in models:
            mdf = subset[subset["model"] == model].copy()
            if len(mdf) < MIN_ROWS:
                continue
            mdf["qlen_bin"] = pd.qcut(mdf["query_len"], q=5, duplicates="drop")
            grouped = mdf.groupby("qlen_bin", observed=True).agg(
                success=("success_k5", "mean"),
                mean_qlen=("query_len", "mean"),
            ).reset_index()
            lw = 2.0 if model in LOCAL_MODELS else 1.2
            ls = "-" if model in LOCAL_MODELS else "--"
            ax.plot(grouped["mean_qlen"], grouped["success"] * 100,
                    ls, marker=MODEL_MARKERS.get(model, "o"),
                    label=model, color=MODEL_COLORS.get(model, "gray"),
                    markersize=5, linewidth=lw, alpha=0.85)

        ax.set_title(ds_cfg["label"], fontsize=13)
        ax.set_xlabel("Query Length (chars)", fontsize=11)
        if ax == axes[0]:
            ax.set_ylabel("Top-5 Success Rate (%)", fontsize=11)
        ax.grid(True, alpha=0.3)

    # Single legend for all 3 panels
    handles, labels = axes[1].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=6, fontsize=8,
               bbox_to_anchor=(0.5, -0.08), frameon=True)
    plt.suptitle("Attack Success vs Query Length (all 14 models)", fontsize=14)
    plt.tight_layout(rect=[0, 0.05, 1, 0.96])
    plt.savefig(OUT_DIR / "query_length_vs_success.pdf", bbox_inches="tight", dpi=150)
    plt.close()
    print("Saved query_length_vs_success.pdf")


def plot_perturbation_ratio_vs_success(df):
    """Plot 2: Perturbation ratio vs success rate — all models per dataset."""
    fig, axes = plt.subplots(1, 3, figsize=(18, 6), sharey=True)

    for ax, (ds_name, ds_cfg) in zip(axes, DATASETS.items()):
        subset = df[df["dataset"] == ds_name].copy()
        if len(subset) == 0:
            continue
        models = get_models_in_data(subset)
        for model in models:
            mdf = subset[subset["model"] == model].copy()
            if len(mdf) < MIN_ROWS:
                continue
            try:
                mdf["pr_bin"] = pd.qcut(mdf["perturb_ratio"], q=8, duplicates="drop")
            except ValueError:
                continue
            grouped = mdf.groupby("pr_bin", observed=True).agg(
                success_k5=("success_k5", "mean"),
                mean_pr=("perturb_ratio", "mean"),
                count=("success_k5", "size"),
            ).reset_index()
            grouped = grouped[grouped["count"] >= 3]
            if len(grouped) < 2:
                continue
            lw = 2.0 if model in LOCAL_MODELS else 1.2
            ls = "-" if model in LOCAL_MODELS else "--"
            ax.plot(grouped["mean_pr"] * 100, grouped["success_k5"] * 100,
                    ls, marker=MODEL_MARKERS.get(model, "o"),
                    label=model, color=MODEL_COLORS.get(model, "gray"),
                    markersize=5, linewidth=lw, alpha=0.85)

        ax.set_title(ds_cfg["label"], fontsize=13)
        ax.set_xlabel("Perturbation Ratio (% of query)", fontsize=11)
        if ax == axes[0]:
            ax.set_ylabel("Top-5 Success Rate (%)", fontsize=11)
        ax.grid(True, alpha=0.3)

    handles, labels = axes[1].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=7, fontsize=8,
               bbox_to_anchor=(0.5, -0.08), frameon=True)
    plt.suptitle("Attack Success vs Perturbation Budget (all 14 models)", fontsize=14)
    plt.tight_layout(rect=[0, 0.05, 1, 0.96])
    plt.savefig(OUT_DIR / "perturbation_ratio_vs_success.pdf", bbox_inches="tight", dpi=150)
    plt.close()
    print("Saved perturbation_ratio_vs_success.pdf")


def plot_cross_dataset_bar(df):
    """Plot 3: Cross-dataset grouped bar — ALL models."""
    models = get_models_in_data(df)
    ds_labels = [DATASETS[d]["label"] for d in DATASETS]

    # Compute Top-1 per model × dataset
    data = {}
    for model in models:
        row = {}
        for ds_name, ds_cfg in DATASETS.items():
            mdf = df[(df["model"] == model) & (df["dataset"] == ds_name)]
            if len(mdf) >= MIN_ROWS:
                row[ds_cfg["label"]] = mdf["success_k1"].mean() * 100
            else:
                row[ds_cfg["label"]] = np.nan
        data[model] = row

    plot_df = pd.DataFrame(data).T
    plot_df = plot_df.reindex(columns=ds_labels)
    # Sort by mean Top-1
    plot_df["mean"] = plot_df.mean(axis=1)
    plot_df = plot_df.sort_values("mean", ascending=True).drop(columns="mean")

    fig, ax = plt.subplots(figsize=(12, 8))
    bar_colors = {ds_labels[0]: "#3498db", ds_labels[1]: "#e74c3c", ds_labels[2]: "#2ecc71"}
    plot_df.plot(kind="barh", ax=ax, width=0.75,
                 color=[bar_colors[c] for c in plot_df.columns])

    ax.set_xlabel("Top-1 Success Rate (%)", fontsize=22)
    ax.tick_params(axis="both", which="major", labelsize=19)
    ax.legend(title="Dataset (Target)", loc="lower right", fontsize=17,
              title_fontsize=18)
    ax.grid(True, axis="x", alpha=0.3)
    plt.tight_layout()
    plt.savefig(OUT_DIR / "cross_dataset_model_comparison.pdf", bbox_inches="tight", dpi=150)
    plt.close()
    print("Saved cross_dataset_model_comparison.pdf")


def plot_query_len_rank_scatter(df):
    """Plot 4: Scatter of query length vs rank — 2 rows (local / API) × 3 datasets."""
    fig, axes = plt.subplots(2, 3, figsize=(18, 14), sharey=True)

    row_groups = [
        ("Local Models", LOCAL_MODELS),
        ("API Models", API_MODELS),
    ]

    for row_idx, (row_label, model_list) in enumerate(row_groups):
        for col_idx, (ds_name, ds_cfg) in enumerate(DATASETS.items()):
            ax = axes[row_idx, col_idx]
            subset = df[df["dataset"] == ds_name]
            if len(subset) == 0:
                continue
            models = [m for m in model_list if m in subset["model"].unique()]
            for model in models:
                mdf = subset[subset["model"] == model]
                if len(mdf) < MIN_ROWS:
                    continue
                ax.scatter(mdf["query_len"], mdf["rank"],
                           alpha=0.55, s=28,
                           color=MODEL_COLORS.get(model, "gray"),
                           edgecolors="black", linewidths=0.2,
                           marker=MODEL_MARKERS.get(model, "o"),
                           label=model, zorder=3)

            if row_idx == 0:
                ax.set_title(ds_cfg["label"], fontsize=26)
            ax.set_xlabel("Query Length (chars)", fontsize=22)
            if col_idx == 0:
                ax.set_ylabel(f"{row_label}\nRank (lower = better)", fontsize=22)
            ax.tick_params(axis="both", which="major", labelsize=19)
            ax.set_yscale("log")
            ax.grid(True, alpha=0.3, zorder=0)

    # Build per-row legend handles (deduped across the row's 3 datasets)
    per_row_handles = []
    for row_idx, (row_label, _) in enumerate(row_groups):
        labels = []
        for col_idx in range(3):
            _, l = axes[row_idx, col_idx].get_legend_handles_labels()
            for li in l:
                if li not in labels:
                    labels.append(li)
        leg_handles = [plt.Line2D([0], [0], marker=MODEL_MARKERS.get(l, "o"),
                       color="w", markerfacecolor=MODEL_COLORS.get(l, "gray"),
                       markeredgecolor="black", markeredgewidth=0.4,
                       markersize=20, label=l) for l in labels]
        per_row_handles.append((leg_handles, labels))

    # Reserve vertical space: a strip below row 0 (between rows) and below row 1.
    plt.subplots_adjust(left=0.06, right=0.98, top=0.94,
                        bottom=0.20, hspace=0.65, wspace=0.05)

    # Place a legend below each row using axes bounding boxes (figure coords).
    row0_bottom = min(axes[0, c].get_position().y0 for c in range(3))
    row1_top    = max(axes[1, c].get_position().y1 for c in range(3))
    row1_bottom = min(axes[1, c].get_position().y0 for c in range(3))
    legend_y_positions = [
        (row0_bottom + row1_top) / 2,   # between rows
        row1_bottom - 0.13,              # below bottom row, clear of x-labels
    ]
    for row_idx, ((leg_handles, labels), y_pos) in enumerate(
            zip(per_row_handles, legend_y_positions)):
        ncol = min(len(labels), 6)
        fig.legend(handles=leg_handles, loc="center",
                   bbox_to_anchor=(0.5, y_pos),
                   ncol=ncol, fontsize=22, framealpha=0.9, frameon=True)

    plt.savefig(OUT_DIR / "query_length_vs_rank_scatter.pdf", bbox_inches="tight", dpi=150)
    plt.close()
    print("Saved query_length_vs_rank_scatter.pdf")


if __name__ == "__main__":
    import argparse
    argparse.ArgumentParser(
        description="Generate PDF plots for target-code size vs. attack success.",
        epilog="Output: results/size_analysis/\nNo arguments required; reads results/ automatically.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    ).parse_args()
    os.makedirs(OUT_DIR, exist_ok=True)
    print("Loading data...")
    df = load_all_data()
    models = get_models_in_data(df)
    print(f"Total: {len(df)} rows, {len(models)} models: {models}")
    print(f"  Local: {[m for m in models if m in LOCAL_MODELS]}")
    print(f"  API:   {[m for m in models if m in API_MODELS]}")
    print()
    plot_query_length_vs_success(df)
    plot_perturbation_ratio_vs_success(df)
    plot_cross_dataset_bar(df)
    plot_query_len_rank_scatter(df)
    print("\nAll plots saved to:", OUT_DIR)
