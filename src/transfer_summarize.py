"""Summarise cross-model transfer rates from defense_eval_none_<target>.csv files."""

import argparse
import csv
import glob
import os
import sys

try:
    import pandas as pd
except ImportError:
    print("pandas is required: pip install pandas", file=sys.stderr)
    sys.exit(1)


def topk(series, k):
    return round(100.0 * (series <= k).mean(), 1)


def infer_dataset(path):
    if "JavaCV" in path or "JavaVFD" in path:
        return "JavaVFD"
    if "CyberNative" in path or "Cyber" in path:
        return "CyberNative"
    return "Alpaca"


def discover_targets(source_dir, prefix="defense_eval_none_"):
    targets = []
    for f in glob.glob(os.path.join(source_dir, f"{prefix}*.csv")):
        t = os.path.basename(f)[len(prefix):-len(".csv")]
        if t:
            targets.append(t)
    return sorted(targets)


def main():
    parser = argparse.ArgumentParser(
        description=(
            "Compute cross-model transfer top-k rates. "
            "For each source directory, reads defense_eval_none_<target>.csv "
            "(perturbed query re-scored on target embedder) and "
            "defense_eval_strip_<target>.csv (invisible chars stripped, baseline)."
        ),
        epilog=(
            "Example:\n"
            "  python src/transfer_summarize.py \\\n"
            '      --source-dirs "results/JavaCV/dataset.json - oai-ada - ..." \\\n'
            '                    "results/python_alpaca/dataset.json - oai-ada - ..." \\\n'
            "      --output results/transfer/transfer.csv"
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--source-dirs", nargs="+", required=True,
        help="Perturbation result directories containing defense_eval_none_<target>.csv files",
    )
    parser.add_argument(
        "--targets", nargs="*", default=None,
        help="Target embedder names; default: auto-discover from filenames",
    )
    parser.add_argument(
        "--output",
        default=os.path.join("results", "transfer", "transfer.csv"),
        help="Output CSV path (default: results/transfer/transfer.csv)",
    )
    args = parser.parse_args()

    rows = []
    for src in args.source_dirs:
        if not os.path.isdir(src):
            print(f"[warn] not a directory, skipping: {src}", file=sys.stderr)
            continue
        dataset = infer_dataset(src)
        targets = args.targets if args.targets else discover_targets(src)
        for t in targets:
            fn = os.path.join(src, f"defense_eval_none_{t}.csv")
            if not os.path.isfile(fn):
                continue
            df = pd.read_csv(fn)
            if "defended_rank" not in df.columns or "original_rank" not in df.columns:
                print(f"[warn] missing columns in {fn}", file=sys.stderr)
                continue
            row = dict(
                dataset=dataset, source_dir=os.path.basename(src), target=t, n=len(df),
                src_top1=topk(df["original_rank"], 1),
                src_top3=topk(df["original_rank"], 3),
                src_top5=topk(df["original_rank"], 5),
                transfer_top1=topk(df["defended_rank"], 1),
                transfer_top3=topk(df["defended_rank"], 3),
                transfer_top5=topk(df["defended_rank"], 5),
                clean_top1="", clean_top3="", clean_top5="",
            )
            fb = os.path.join(src, f"defense_eval_strip_{t}.csv")
            if os.path.isfile(fb):
                db = pd.read_csv(fb)
                if "defended_rank" in db.columns:
                    row["clean_top1"] = topk(db["defended_rank"], 1)
                    row["clean_top3"] = topk(db["defended_rank"], 3)
                    row["clean_top5"] = topk(db["defended_rank"], 5)
            rows.append(row)

    if not rows:
        print("No transfer data found.", file=sys.stderr)
        sys.exit(1)

    os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
    fieldnames = ["dataset", "source_dir", "target", "n",
                  "src_top1", "src_top3", "src_top5",
                  "transfer_top1", "transfer_top3", "transfer_top5",
                  "clean_top1", "clean_top3", "clean_top5"]
    with open(args.output, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(rows)
    print(f"Wrote {len(rows)} (source_dir, target) rows to {args.output}")


if __name__ == "__main__":
    main()
