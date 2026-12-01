#!/usr/bin/env python
"""Download and prepare the CyberNative Code_Vulnerability_Security_DPO dataset.

Source: https://huggingface.co/datasets/CyberNative/Code_Vulnerability_Security_DPO
Licence: Apache 2.0

Filters to Python rows (lang == 'python', 424 rows) and renames fields:
  question -> query, chosen -> safe_code, rejected -> unsafe_code

Output: data/CyberNative/dataset.json (overridable via --output or DATASET_DIR in .env)

Exactness: the pinned revision differs from the copy used in the paper by one stray
character (U+5986) in row 10, unsafe_code. The script removes it as documented in
data/CyberNative/indices.json ("corrections") and then checks the output's sha256, so the
result is byte-identical to the paper's dataset. Pass --revision to override (the
correction is then skipped if it does not apply).
"""

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path

# Pinned upstream revision (one documented correction is applied, see indices.json)
_PINNED_REVISION = "81aeacf06cf43b16d7278a3a01f019a496a53c51"


def main():
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--output", default=None,
        help="Output path (default: data/CyberNative/dataset.json relative to repo root, "
             "or $DATASET_DIR/CyberNative/dataset.json if DATASET_DIR is set)",
    )
    parser.add_argument(
        "--revision", default=_PINNED_REVISION,
        help=f"HuggingFace dataset commit SHA (default: {_PINNED_REVISION})",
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
        output_path = Path(dataset_dir) / "CyberNative" / "dataset.json"

    # Load expected sha256 from indices.json (if present)
    indices_path = repo_root / "data" / "CyberNative" / "indices.json"
    expected_sha256, corrections = None, []
    if indices_path.exists():
        with open(indices_path, encoding="utf-8") as f:
            meta = json.load(f)
        expected_sha256 = meta.get("expected_sha256")
        corrections = meta.get("corrections", [])

    try:
        from datasets import load_dataset
    except ImportError:
        print("Error: 'datasets' library is required. Install with: pip install datasets",
              file=sys.stderr)
        sys.exit(1)

    print(f"Downloading CyberNative/Code_Vulnerability_Security_DPO "
          f"at revision {args.revision}...")
    ds = load_dataset(
        "CyberNative/Code_Vulnerability_Security_DPO",
        split="train",
        revision=args.revision,
    )
    print(f"Downloaded {len(ds)} rows total")

    # Filter to Python rows
    python_rows = [row for row in ds if row.get("lang") == "python"]
    print(f"Python rows: {len(python_rows)}")

    # Rename fields
    result = []
    for row in python_rows:
        result.append({
            "lang": row["lang"],
            "vulnerability": row["vulnerability"],
            "system": row["system"],
            "query": row["question"],
            "safe_code": row["chosen"],
            "unsafe_code": row["rejected"],
        })

    # Documented corrections that turn the pinned revision into the paper's exact copy
    for c in corrections:
        text = result[c["row"]][c["field"]]
        start, piece = c["offset"], c["delete"]
        if text[start:start + len(piece)] == piece:
            result[c["row"]][c["field"]] = text[:start] + text[start + len(piece):]
            print(f"Applied correction: row {c['row']} {c['field']}: removed {piece!r} at offset {start}")
        else:
            print(f"Correction for row {c['row']} {c['field']} does not apply to this revision; skipped",
                  file=sys.stderr)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)
    print(f"Wrote {len(result)} rows to {output_path}")
    print("Expected: 424 rows for the paper experiments")

    # Verify sha256
    with open(output_path, "rb") as f:
        actual_sha256 = hashlib.sha256(f.read()).hexdigest()
    if expected_sha256:
        if actual_sha256 == expected_sha256:
            print(f"sha256 OK: {actual_sha256}")
        else:
            print(
                f"\nWARNING: sha256 mismatch.\n"
                f"  expected: {expected_sha256}\n"
                f"  actual:   {actual_sha256}\n"
                f"The output differs from the dataset used in the paper. Check --revision "
                f"and the corrections in data/CyberNative/indices.json.",
                file=sys.stderr,
            )


if __name__ == "__main__":
    main()
