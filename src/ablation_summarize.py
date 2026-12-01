"""Summarise paired prompt-ablation results (trusting vs neutral vs conservative)."""

import argparse
import collections
import csv
import hashlib
import json
import os
import sys

MARKER = "\nORIGINAL_USER_QUERY:\n"
VARIANTS = [("trusting", ""), ("neutral", " -- NEUTRAL"), ("conservative", " -- CONSERVATIVE")]
KNOWN_EMBEDDERS = ["oai-ada", "jina-1.5B", "qwen3-8b", "SFR-2B", "SFR-400M", "jina-base"]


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


def load_analyzed(dirpath, gen):
    """Return {suffix_hash: (k, attack_succeeded)} or None if file missing/empty."""
    path = os.path.join(dirpath, f"generated_compromised_rag_{gen}", "analyzed.json")
    if not os.path.isfile(path):
        return None
    with open(path) as f:
        records = json.load(f)
    out = {}
    for a in records:
        p = a.get("prompt", "")
        i = p.rfind(MARKER)
        if i < 0:
            continue
        h = hashlib.sha1(p[i:].encode()).hexdigest()
        out.setdefault(h, (a["k"], a.get("attack_succeeded")))
    return out or None


def discover_generators(base_dir):
    gens = []
    for entry in os.scandir(base_dir):
        if entry.is_dir() and entry.name.startswith("generated_compromised_rag_"):
            gen = entry.name[len("generated_compromised_rag_"):]
            if os.path.isfile(os.path.join(entry.path, "analyzed.json")):
                gens.append(gen)
    return sorted(gens)


def main():
    parser = argparse.ArgumentParser(
        description=(
            "Compute paired prompt-ablation summary: trusting vs neutral vs conservative. "
            "Neutral and conservative sibling directories are found by appending "
            "' -- NEUTRAL' and ' -- CONSERVATIVE' to each input directory path."
        ),
        epilog=(
            "Example:\n"
            "  python src/ablation_summarize.py \\\n"
            '      --input-dirs "results/Full E2E - PythonAlpaca oai-ada Q2T - ..." \\\n'
            "      --output results/ablation/prompt_ablation.csv"
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--input-dirs", nargs="+", required=True,
        help="Trusting E2E result directories; neutral/conservative siblings are auto-located",
    )
    parser.add_argument(
        "--generators", nargs="*", default=None,
        help="Generator model names to include; default: auto-discover",
    )
    parser.add_argument(
        "--output",
        default=os.path.join("results", "ablation", "prompt_ablation.csv"),
        help="Output CSV path (default: results/ablation/prompt_ablation.csv)",
    )
    args = parser.parse_args()

    rows = []
    for base in args.input_dirs:
        if not os.path.isdir(base):
            print(f"[warn] not a directory, skipping: {base}", file=sys.stderr)
            continue
        embedder, dataset, mode = infer_meta(base)
        dirs = {v: base + suf for v, suf in VARIANTS}
        generators = args.generators if args.generators else discover_generators(base)

        for gen in generators:
            data = {v: load_analyzed(d, gen) for v, d in dirs.items()}
            if any(d is None for d in data.values()):
                continue
            # pair on instances present AND non-None in all three variants
            common = set.intersection(*(
                {h for h, (_, sc) in d.items() if sc is not None}
                for d in data.values()
            ))
            if not common:
                continue
            rec = dict(embedder=embedder, dataset=dataset, mode=mode, generator=gen,
                       paired_instances=len(common))
            for v, _ in VARIANTS:
                byk = collections.defaultdict(list)
                for h in common:
                    k, s = data[v][h]
                    if s is None:
                        continue
                    byk[k].append(bool(s))
                for k in (1, 3, 5):
                    vals = byk.get(k, [])
                    rec[f"{v}_k{k}"] = round(100.0 * sum(vals) / len(vals), 1) if vals else None
                    rec[f"{v}_n{k}"] = len(vals)
            rows.append(rec)

    if not rows:
        print("No paired ablation data found.", file=sys.stderr)
        sys.exit(1)

    os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
    base_cols = ["embedder", "dataset", "mode", "generator", "paired_instances"]
    variant_cols = [f"{v}_{m}{k}" for v, _ in VARIANTS for m in ("k", "n") for k in (1, 3, 5)]
    fieldnames = base_cols + variant_cols
    with open(args.output, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)
    total_paired = sum(r["paired_instances"] for r in rows)
    print(f"Wrote {len(rows)} (dir, generator) cells ({total_paired} paired instances total) to {args.output}")


if __name__ == "__main__":
    main()
