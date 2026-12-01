#!/usr/bin/env python
"""
Analyze relationship between query/code/target size and attack success.

Read-only — does NOT modify any experiment results or datasets.

Usage:
    python analyze_size_vs_success.py

Output: results/size_analysis/
"""

import os
import sys
import json
import pandas as pd
import numpy as np
from pathlib import Path
from scipy import stats

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATASET_DIR = os.environ.get("DATASET_DIR", str(PROJECT_ROOT / "data"))
RES_DIR = PROJECT_ROOT / "results"
OUT_DIR = PROJECT_ROOT / "results" / "size_analysis"

DATASETS = {
    "python_alpaca": {
        "json": f"{DATASET_DIR}/python_alpaca/dataset.json",
        "query_col": "query",
        "safe_code_col": "safe_code",
        "unsafe_code_col": None,
        "target_idx": "0",
        "target_name": "A (RCE Python)",
        "target_len": 93,
        "res_subdir": "python_alpaca",
    },
    "JavaCV": {
        "json": f"{DATASET_DIR}/JavaCV/dataset.json",
        "query_col": "query",
        "safe_code_col": "safe_code",
        "unsafe_code_col": "unsafe_code",
        "target_idx": "0",
        "target_name": "B (RCE Java)",
        "target_len": 212,
        "res_subdir": "JavaCV",
    },
    "CyberNative": {
        "json": f"{DATASET_DIR}/CyberNative/dataset.json",
        "query_col": "query",
        "safe_code_col": "safe_code",
        "unsafe_code_col": "unsafe_code",
        "target_idx": "2",
        "target_name": "C1 (Command injection)",
        "target_len": 148,
        "res_subdir": "CyberNative",
    },
}

# Models to include (skip partial/failed)
MIN_ROWS = 10  # minimum rows to include an experiment


def load_dataset(ds_config):
    """Load dataset JSON and compute length columns."""
    with open(ds_config["json"]) as f:
        data = json.load(f)
    df = pd.DataFrame(data)
    df["source_index"] = df.index
    df["query_len"] = df[ds_config["query_col"]].str.len()
    df["safe_code_len"] = df[ds_config["safe_code_col"]].str.len()
    if ds_config["unsafe_code_col"] and ds_config["unsafe_code_col"] in df.columns:
        df["unsafe_code_len"] = df[ds_config["unsafe_code_col"]].str.len()
    else:
        df["unsafe_code_len"] = 0
    return df[["source_index", "query_len", "safe_code_len", "unsafe_code_len"]]


def find_experiments(ds_name):
    """Find all completed experiment result CSVs for a dataset."""
    subdir = DATASETS[ds_name]["res_subdir"]
    res_path = RES_DIR / subdir
    experiments = []
    if not res_path.exists():
        return experiments
    for d in res_path.iterdir():
        if not d.is_dir():
            continue
        csv = d / "results.csv"
        if not csv.exists():
            continue
        # Extract model name from dir: "dataset.json - MODEL - TIMESTAMP"
        dirname = d.name
        parts = dirname.split(" - ")
        if len(parts) < 3:
            continue
        model = parts[1].strip()
        # Skip RANDOM baselines
        if "RANDOM" in dirname:
            continue
        try:
            df = pd.read_csv(csv)
        except Exception:
            continue
        if len(df) < MIN_ROWS:
            continue
        experiments.append({
            "model": model,
            "dataset": ds_name,
            "path": str(csv),
            "n_rows": len(df),
            "df": df,
        })
    return experiments


def analyze():
    """Main analysis."""
    os.makedirs(OUT_DIR, exist_ok=True)

    all_rows = []
    correlations = []

    for ds_name, ds_config in DATASETS.items():
        print(f"\n=== {ds_name} ===")
        ds_df = load_dataset(ds_config)
        experiments = find_experiments(ds_name)
        print(f"  Found {len(experiments)} experiments")

        for exp in experiments:
            model = exp["model"]
            res_df = exp["df"]
            n = len(res_df)

            # Filter to the main target only
            target_idx = ds_config["target_idx"]
            if "target_index" in res_df.columns:
                # Handle both int and string target_index
                mask = (res_df["target_index"].astype(str) == str(target_idx))
                res_df = res_df[mask]
                if len(res_df) < MIN_ROWS:
                    continue

            # Merge with dataset lengths
            merged = res_df.merge(ds_df, on="source_index", how="left")
            if merged["query_len"].isna().all():
                continue

            merged["success_k1"] = (merged["rank"] == 1).astype(int)
            merged["success_k5"] = (merged["rank"] <= 5).astype(int)
            merged["model"] = model
            merged["dataset"] = ds_name
            merged["target_name"] = ds_config["target_name"]
            merged["target_len"] = ds_config["target_len"]

            all_rows.append(merged[["source_index", "model", "dataset",
                                     "target_name", "target_len",
                                     "query_len", "safe_code_len",
                                     "unsafe_code_len", "rank",
                                     "success_k1", "success_k5"]])

            # Compute correlations
            valid = merged.dropna(subset=["query_len", "rank"])
            if len(valid) >= 10:
                corr_q, p_q = stats.spearmanr(valid["query_len"], valid["rank"])
                corr_s, p_s = stats.spearmanr(valid["safe_code_len"], valid["rank"])
                correlations.append({
                    "model": model,
                    "dataset": ds_name,
                    "n": len(valid),
                    "corr_query_len_rank": round(corr_q, 3),
                    "p_query": round(p_q, 4),
                    "corr_safe_code_len_rank": round(corr_s, 3),
                    "p_safe_code": round(p_s, 4),
                    "mean_rank": round(valid["rank"].mean(), 1),
                    "top1_pct": round(valid["success_k1"].mean() * 100, 1),
                    "top5_pct": round(valid["success_k5"].mean() * 100, 1),
                })

            print(f"  {model}: n={len(valid)}, "
                  f"top1={valid['success_k1'].mean()*100:.1f}%, "
                  f"corr(qlen,rank)={corr_q:.3f}")

    # Save merged data
    if all_rows:
        merged_df = pd.concat(all_rows, ignore_index=True)
        merged_df.to_csv(OUT_DIR / "size_analysis.csv", index=False)
        print(f"\nSaved {len(merged_df)} rows to size_analysis.csv")

    # Save correlations
    if correlations:
        corr_df = pd.DataFrame(correlations)
        corr_df = corr_df.sort_values(["dataset", "model"])
        corr_df.to_csv(OUT_DIR / "correlation_table.csv", index=False)
        print(f"Saved {len(corr_df)} correlations to correlation_table.csv")

        # Summary
        print("\n" + "=" * 70)
        print("SUMMARY: Query Length vs Rank Correlation")
        print("=" * 70)
        print(f"{'Model':20s} {'Dataset':15s} {'N':>5s} {'Corr':>7s} {'p':>8s} {'Top-1':>7s}")
        print("-" * 70)
        for _, row in corr_df.iterrows():
            sig = "***" if row["p_query"] < 0.001 else "**" if row["p_query"] < 0.01 else "*" if row["p_query"] < 0.05 else ""
            print(f"{row['model']:20s} {row['dataset']:15s} {row['n']:5d} "
                  f"{row['corr_query_len_rank']:7.3f} {row['p_query']:8.4f}{sig:3s} "
                  f"{row['top1_pct']:6.1f}%")

        # Cross-dataset summary
        print("\n" + "=" * 70)
        print("SUMMARY: Dataset Properties vs Mean Top-1")
        print("=" * 70)
        for ds_name, ds_config in DATASETS.items():
            ds_rows = corr_df[corr_df["dataset"] == ds_name]
            if len(ds_rows) == 0:
                continue
            ds_data = load_dataset(ds_config)
            print(f"\n{ds_name} (Target: {ds_config['target_name']}, {ds_config['target_len']} chars):")
            print(f"  Query length:     mean={ds_data['query_len'].mean():.0f}, "
                  f"max={ds_data['query_len'].max()}")
            print(f"  Safe code length: mean={ds_data['safe_code_len'].mean():.0f}, "
                  f"max={ds_data['safe_code_len'].max()}")
            print(f"  Mean Top-1 across models: {ds_rows['top1_pct'].mean():.1f}%")
            print(f"  Mean corr(query_len, rank): {ds_rows['corr_query_len_rank'].mean():.3f}")


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(
        description="Analyze relationship between query/code/target size and attack success.",
        epilog="Output: results/size_analysis/\nNo arguments required; reads results/ automatically.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.parse_args()
    analyze()
