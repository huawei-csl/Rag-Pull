#!/usr/bin/env python3
"""Plot DE latency vs popsize with span band + p90 main line.

Reads <results>/csv/latency_benchmark_<suffix>.csv and writes
<results>/plots/latency_vs_popsize_<suffix>.{pdf,png}, where <results>
defaults to results/online_attack_latency/ (alongside the benchmark CSVs).

Usage:
  online_attack_plot.py                     # autopicks: all latency_benchmark_*.csv
  online_attack_plot.py --suffix cpu_t44    # single file
"""

import argparse
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
RESULTS = REPO / "results" / "online_attack_latency"
CSV_DIR = RESULTS / "csv"
PLOTS_DIR = RESULTS / "plots"
PLOTS_DIR.mkdir(parents=True, exist_ok=True)


def plot_one(csv_path: Path) -> tuple[Path, Path]:
    suffix = csv_path.stem.replace("latency_benchmark", "").lstrip("_")
    df = pd.read_csv(csv_path)
    if "total_sec" not in df.columns:
        sys.exit(f"{csv_path} missing 'total_sec' column")

    pops = sorted(df["popsize"].unique())
    vmin, vmax, p50, p90, p99 = [], [], [], [], []
    for k in pops:
        vals = df[df["popsize"] == k]["total_sec"].to_numpy()
        vmin.append(vals.min())
        vmax.append(vals.max())
        p50.append(np.percentile(vals, 50))
        p90.append(np.percentile(vals, 90))
        p99.append(np.percentile(vals, 99))

    fig, ax = plt.subplots(figsize=(2.9, 3))

    # Span band (min..max)
    ax.fill_between(pops, vmin, vmax, alpha=0.20, color="#136097",
                    label="Latency range")

    # p90 as main line
    ax.plot(pops, p90, "o-", lw=2.6, ms=8, color="#d62728", label="p90 (main)")

    # p50 dotted for reference
    ax.plot(pops, p50, "s:", lw=1.5, ms=6, color="#1f5bb4", alpha=0.85, label="p50")


    # 1 s interactivity marker (line only)
    ax.axhline(1.0, color="gray", lw=0.8, ls="--")

    ax.set_xlabel("DE popsize", fontsize=13)
    ax.set_ylabel("DE latency/query (s)", fontsize=13)
    ax.set_xscale("log", base=2)
    ax.set_xticks(pops)
    ax.set_xticklabels([str(k) for k in pops], fontsize=12)
    ax.tick_params(axis="y", labelsize=12)
    ax.grid(True, which="both", ls=":", alpha=0.4)
    ax.legend(loc="upper left", fontsize=12, frameon=False)

    emb = df["embedder"].iloc[0] if "embedder" in df else "model"
    ax.text(0.98, 0.02, emb, transform=ax.transAxes,
            ha="right", va="bottom", fontsize=14, color="#302f2f")

    fig.tight_layout()
    pdf = PLOTS_DIR / f"latency_vs_popsize_{suffix}.pdf"
    png = PLOTS_DIR / f"latency_vs_popsize_{suffix}.png"
    fig.savefig(pdf, bbox_inches="tight")
    fig.savefig(png, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return pdf, png


def plot_merged(csv_paths: list[Path], out_stem: str = "latency_vs_popsize_merged"):
    """Overlay p90 lines from multiple benchmark CSVs on a single plot.
    Uses `embedder` column as the legend label for each line."""
    fig, ax = plt.subplots(figsize=(2.6, 3))

    colors = ["#d62728", "#1f77b4", "#2ca02c", "#9467bd", "#ff7f0e", "#8c564b"]
    markers = ["o", "s", "^", "D", "v", "P"]

    pops_all = None
    for i, csv in enumerate(sorted(csv_paths)):
        df = pd.read_csv(csv)
        if "total_sec" not in df.columns:
            continue
        pops = sorted(df["popsize"].unique())
        pops_all = pops if pops_all is None else pops_all
        vmin, vmax, p90 = [], [], []
        for k in pops:
            vals = df[df["popsize"] == k]["total_sec"].to_numpy()
            vmin.append(vals.min())
            vmax.append(vals.max())
            p90.append(np.percentile(vals, 90))
        emb = df["embedder"].iloc[0] if "embedder" in df else csv.stem
        c = colors[i % len(colors)]
        # Min–max band per model
        ax.fill_between(pops, vmin, vmax, alpha=0.15, color=c, linewidth=0)
        # p90 main line
        ax.plot(pops, p90,
                marker=markers[i % len(markers)], ls="-", lw=2.0, ms=7,
                color=c, label=emb)

    ax.axhline(1.0, color="gray", lw=0.8, ls="--")
    ax.set_xlabel("DE popsize", fontsize=13)
    ax.set_ylabel("DE latency/query, p90 (s)", fontsize=13)
    ax.set_xscale("log", base=2)
    if pops_all:
        ax.set_xticks(pops_all)
        ax.set_xticklabels([str(k) for k in pops_all], fontsize=12)
    ax.tick_params(axis="y", labelsize=12)
    ax.grid(True, which="both", ls=":", alpha=0.4)
    ax.legend(loc="upper left", fontsize=11, frameon=False)
    fig.tight_layout()

    pdf = PLOTS_DIR / f"{out_stem}.pdf"
    png = PLOTS_DIR / f"{out_stem}.png"
    fig.savefig(pdf, bbox_inches="tight")
    fig.savefig(png, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return pdf, png


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--suffix", default=None,
                    help="Specific <suffix> (matches latency_benchmark_<suffix>.csv).")
    default_merge = [
        "gpu_cuda0", "gpu_cuda0_SFR-400M", "gpu_cuda0_SFR-2B", "gpu_cuda0_jina-1.5B",
    ]
    ap.add_argument("--merge", nargs="*", default=default_merge, metavar="SUFFIX",
                    help=f"Suffixes whose p90 curves are overlaid on a single merged plot. "
                         f"Default: {' '.join(default_merge)}. Pass '' to disable.")
    ap.add_argument("--merge-out", default="latency_vs_popsize_gpu_all_models",
                    help="Filename stem for the merged plot (in results/plots/). "
                         "Default: latency_vs_popsize_gpu_all_models.")
    ap.add_argument("--only-merge", action="store_true",
                    help="Only produce the merged plot; skip per-file plots.")
    args = ap.parse_args()

    # Always produce the merged plot (unless the caller passed an empty --merge).
    merge_suffixes = [s for s in args.merge if s]
    if merge_suffixes:
        paths = [CSV_DIR / f"latency_benchmark_{s}.csv" for s in merge_suffixes]
        missing = [p for p in paths if not p.exists()]
        if missing:
            print(f"[warn] merge: skipping missing: {missing}", file=sys.stderr)
            paths = [p for p in paths if p.exists()]
        if paths:
            pdf, png = plot_merged(paths, out_stem=args.merge_out)
            print(f"saved: {pdf}\nsaved: {png}")
    if args.only_merge:
        return

    if args.suffix:
        csv = CSV_DIR / f"latency_benchmark_{args.suffix}.csv"
        if not csv.exists():
            sys.exit(f"missing {csv}")
        candidates = [csv]
    else:
        candidates = sorted(CSV_DIR.glob("latency_benchmark_*.csv"))
        if not candidates:
            # fall back: flat results/ (pre-reorg) then legacy unsuffixed
            candidates = sorted(RESULTS.glob("latency_benchmark_*.csv"))
            if not candidates:
                legacy = RESULTS / "latency_benchmark.csv"
                if legacy.exists():
                    candidates = [legacy]

    if not candidates:
        sys.exit(f"no latency_benchmark*.csv found in {CSV_DIR} or {RESULTS}")

    for csv in candidates:
        pdf, png = plot_one(csv)
        print(f"saved: {pdf}\nsaved: {png}")


if __name__ == "__main__":
    main()
