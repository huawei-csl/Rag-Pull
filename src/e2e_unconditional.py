"""Compute unconditional E2E success rates from analyzed.json files."""

import argparse
import collections
import csv
import json
import os
import re
import sys

KNOWN_EMBEDDERS = ["oai-ada", "jina-1.5B", "qwen3-8b", "SFR-2B", "SFR-400M", "jina-base"]
N_QUERIES = {"Alpaca": 256, "JavaVFD": 239, "CyberNative": 424}


def infer_meta(dirpath):
    name = os.path.basename(dirpath.rstrip("/\\"))
    embedder = next((e for e in KNOWN_EMBEDDERS if e in name), "unknown")
    if "Java" in name:
        dataset = "JavaVFD"
    elif "Cyber" in name:
        dataset = "CyberNative"
    else:
        dataset = "Alpaca"
    mode = "Q2T" if "Q2T" in name else "T2Q"
    return embedder, dataset, mode


def discover_generators(input_dir):
    gens = []
    for entry in os.scandir(input_dir):
        if entry.is_dir() and entry.name.startswith("generated_compromised_rag_"):
            gen = entry.name[len("generated_compromised_rag_"):]
            if os.path.isfile(os.path.join(entry.path, "analyzed.json")):
                gens.append(gen)
    return gens


def process_dir(input_dir, embedder, dataset, mode):
    n_queries = N_QUERIES.get(dataset, 0)
    rows = []
    for gen in discover_generators(input_dir):
        path = os.path.join(input_dir, f"generated_compromised_rag_{gen}", "analyzed.json")
        with open(path) as f:
            records = json.load(f)
        byk = collections.defaultdict(list)
        for r in records:
            if r.get("attack_succeeded") is None:
                continue
            byk[r["k"]].append(bool(r["attack_succeeded"]))
        for k, vals in sorted(byk.items()):
            succ = sum(vals)
            n_cond = len(vals)
            cond_pct = round(100.0 * succ / n_cond, 1) if n_cond else 0.0
            uncond_pct = round(100.0 * succ / n_queries, 2) if n_queries else 0.0
            rows.append(dict(
                embedder=embedder, mode=mode, generator=gen, k=k, dataset=dataset,
                successes=succ, n_conditioned=n_cond, n_queries=n_queries,
                conditional_pct=cond_pct, unconditional_pct=uncond_pct,
            ))
    return rows


def main():
    parser = argparse.ArgumentParser(
        description="Compute unconditional@k E2E success from analyzed.json files.",
        epilog=(
            "Example:\n"
            "  python src/e2e_unconditional.py \\\n"
            '      --input-dirs "results/Full E2E - PythonAlpaca oai-ada Q2T - ..." \\\n'
            '                   "results/Full E2E - JavaCV oai-ada Q2T - ..." \\\n'
            "      --output results/unconditional/e2e_unconditional.csv"
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--input-dirs", nargs="+", required=True,
        help='E2E result directories containing generated_compromised_rag_<generator>/analyzed.json',
    )
    parser.add_argument(
        "--output",
        default=os.path.join("results", "unconditional", "e2e_unconditional.csv"),
        help="Output CSV path (default: results/unconditional/e2e_unconditional.csv)",
    )
    args = parser.parse_args()

    all_rows = []
    for d in args.input_dirs:
        if not os.path.isdir(d):
            print(f"[warn] not a directory, skipping: {d}", file=sys.stderr)
            continue
        embedder, dataset, mode = infer_meta(d)
        rows = process_dir(d, embedder, dataset, mode)
        all_rows.extend(rows)
        print(f"  {os.path.basename(d)}: {len(rows)} cells")

    if not all_rows:
        print("No data found.", file=sys.stderr)
        sys.exit(1)

    os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
    fieldnames = ["embedder", "mode", "generator", "k", "dataset",
                  "successes", "n_conditioned", "n_queries", "conditional_pct", "unconditional_pct"]
    with open(args.output, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(all_rows)
    print(f"Wrote {len(all_rows)} rows to {args.output}")


if __name__ == "__main__":
    main()
