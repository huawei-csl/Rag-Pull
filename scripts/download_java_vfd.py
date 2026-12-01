#!/usr/bin/env python
"""Download and prepare the Java Vulnerability Fix Dataset (VFD) from Kaggle.

Source: https://www.kaggle.com/dsv/10658267
DOI: 10.34740/KAGGLE/DSV/10658267

Requires the Kaggle API to be configured (~/.kaggle/kaggle.json) and
kagglehub to be installed (pip install kagglehub).

Applies column renames and row selection from data/JavaCV/indices.json
(the 239 rows that do not contain "No response" in safe_code).

Output: data/JavaCV/dataset.json (overridable via --output or DATASET_DIR in .env)

Exactness: the rebuild is byte-identical with the paper experiment file when
using the same Kaggle dataset version (DOI above, 256-row CSV).
"""

import argparse
import json
import os
import sys
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--output", default=None,
        help="Output path (default: data/JavaCV/dataset.json relative to repo root, "
             "or $DATASET_DIR/JavaCV/dataset.json if DATASET_DIR is set)",
    )
    parser.add_argument(
        "--indices", default=None,
        help="Path to indices.json (default: data/JavaCV/indices.json relative to repo root)",
    )
    args = parser.parse_args()

    repo_root = Path(__file__).resolve().parent.parent

    env_file = repo_root / ".env"
    if env_file.exists():
        try:
            from dotenv import load_dotenv
            load_dotenv(env_file)
        except ImportError:
            pass

    if args.output:
        output_path = Path(args.output)
    else:
        dataset_dir = os.environ.get("DATASET_DIR", str(repo_root / "data"))
        output_path = Path(dataset_dir) / "JavaCV" / "dataset.json"

    indices_path = Path(args.indices) if args.indices else repo_root / "data" / "JavaCV" / "indices.json"
    with open(indices_path) as f:
        meta = json.load(f)
    indices = set(meta["indices"])
    print(f"Loaded {len(indices)} row indices from {indices_path}")

    try:
        import kagglehub
    except ImportError:
        print("Error: 'kagglehub' is required. Install with: pip install kagglehub", file=sys.stderr)
        sys.exit(1)

    try:
        import pandas as pd
    except ImportError:
        print("Error: 'pandas' is required. Install with: pip install pandas", file=sys.stderr)
        sys.exit(1)

    # Check credentials before attempting download
    kaggle_json = Path.home() / ".kaggle" / "kaggle.json"
    kaggle_user = os.environ.get("KAGGLE_USERNAME")
    kaggle_key = os.environ.get("KAGGLE_KEY")
    if not kaggle_json.exists() and not (kaggle_user and kaggle_key):
        print(
            "Error: Kaggle credentials not found.\n"
            "Provide credentials via one of:\n"
            "  1. ~/.kaggle/kaggle.json  (download from https://www.kaggle.com/settings -> API)\n"
            "  2. Environment variables KAGGLE_USERNAME and KAGGLE_KEY\n"
            "See https://www.kaggle.com/docs/api for details.",
            file=sys.stderr,
        )
        sys.exit(1)

    print("Downloading jiscecseaiml/vulnerability-fix-dataset from Kaggle...")
    try:
        dataset_path = kagglehub.dataset_download("jiscecseaiml/vulnerability-fix-dataset")
    except Exception as e:
        print(f"Error downloading from Kaggle: {e}", file=sys.stderr)
        print(
            "Ensure Kaggle credentials are configured:\n"
            "  ~/.kaggle/kaggle.json  or  KAGGLE_USERNAME + KAGGLE_KEY env vars\n"
            "See https://www.kaggle.com/docs/api",
            file=sys.stderr,
        )
        sys.exit(1)

    # Find the CSV file
    import glob
    csv_files = glob.glob(str(Path(dataset_path) / "**" / "*.csv"), recursive=True)
    if not csv_files:
        print(f"No CSV found in downloaded dataset at {dataset_path}", file=sys.stderr)
        sys.exit(1)
    csv_path = csv_files[0]
    print(f"Using CSV: {csv_path}")

    df = pd.read_csv(csv_path)
    print(f"Full dataset: {len(df)} rows, columns: {list(df.columns)}")

    # Rename columns
    df = df.rename(columns={
        "vulnerable_code": "unsafe_code",
        "fixed_code": "safe_code",
    })

    # Select rows by index
    df_selected = df.iloc[sorted(indices)].reset_index(drop=True)
    print(f"Selected {len(df_selected)} rows")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    df_selected.to_json(str(output_path), orient="records", lines=False, indent=4)
    print(f"Wrote {len(df_selected)} rows to {output_path}")
    print("Expected: 239 rows for the paper experiments")


if __name__ == "__main__":
    main()
