#!/usr/bin/env python
"""Rebuild data/python_alpaca/dataset.json from the pinned upstream HuggingFace parquet.

Downloads the exact parquet file identified in data/python_alpaca/indices.json,
selects the rows by index, renames columns, and writes dataset.json.

Requirements: pandas, huggingface_hub (both in requirements.txt)

Usage:
    python scripts/build_python_alpaca.py
    python scripts/build_python_alpaca.py --output /custom/path/dataset.json
"""

import argparse
import json
import os
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--indices",
        default=None,
        help="Path to indices.json (default: data/python_alpaca/indices.json relative to repo root)",
    )
    parser.add_argument(
        "--output",
        default=None,
        help="Output path for dataset.json (default: data/python_alpaca/dataset.json relative to repo root)",
    )
    args = parser.parse_args()

    repo_root = Path(__file__).resolve().parent.parent
    indices_path = (
        Path(args.indices)
        if args.indices
        else repo_root / "data" / "python_alpaca" / "indices.json"
    )
    output_path = (
        Path(args.output)
        if args.output
        else repo_root / "data" / "python_alpaca" / "dataset.json"
    )

    with open(indices_path) as f:
        meta = json.load(f)

    upstream = meta["upstream_dataset"]
    parquet_name = meta["upstream_parquet"]
    indices = meta["indices"]

    print(f"Downloading parquet from {upstream} ...")
    try:
        from huggingface_hub import hf_hub_download
        parquet_path = hf_hub_download(
            repo_id=upstream,
            filename=parquet_name,
            repo_type="dataset",
        )
        import pandas as pd
        df = pd.read_parquet(parquet_path)
    except Exception as e:
        import pandas as pd
        url = f"hf://datasets/{upstream}/{parquet_name}"
        print(f"  hf_hub_download failed ({e}); trying pandas hf:// URL: {url}")
        df = pd.read_parquet(url)

    print(f"Upstream rows: {len(df)}")
    rows = df.iloc[indices].reset_index(drop=True)
    rows = rows.rename(columns={"instruction": "query", "output": "safe_code"})
    rows = rows.drop(columns=[c for c in ["prompt"] if c in rows.columns])

    output_path.parent.mkdir(parents=True, exist_ok=True)
    result = rows.to_dict(orient="records")
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=4, ensure_ascii=False)
    print(f"Wrote {len(result)} rows to {output_path}")
    print("Verify: load with json.load and check len == 256")


if __name__ == "__main__":
    main()
