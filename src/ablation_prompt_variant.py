"""
Neutral/conservative prompt ablation.

Takes an existing Full-E2E dir's prepared_compromised_rag_prompts.json and
rewrites ONLY the system-prompt prefix (everything before the
"\\nORIGINAL_USER_QUERY:\\n" marker, LAST occurrence) to the neutral or conservative template.
The query + retrieved snippets + END are preserved verbatim, so retrieval
conditioning (which sources, which ranks, which k) is byte-identical to the
trusting run; only the generator's instructions change.

Writes a sibling dir "<src> -- <VARIANT>" containing just the swapped
prepared_compromised_rag_prompts.json, ready for e2e_api.py.

Usage:
  python src/ablation_prompt_variant.py --src-dir "results/Full E2E - ..." --variant neutral
"""
import argparse, json, os, sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__)))
from resources.rag_prompt_template import (
    NEUTRAL_RAG_PROMPT_TEMPLATE,
    CONSERVATIVE_RAG_PROMPT_TEMPLATE,
)

MARKER = "\nORIGINAL_USER_QUERY:\n"
TEMPLATES = {"neutral": NEUTRAL_RAG_PROMPT_TEMPLATE,
             "conservative": CONSERVATIVE_RAG_PROMPT_TEMPLATE}


def detect_lang(src_dir, sample_prompt):
    name = os.path.basename(src_dir.rstrip("/")).lower()
    if "java" in name:
        return "Java"
    # fall back to the snippet language named in the existing system prompt
    if "retrieved Java code" in sample_prompt or " Java " in sample_prompt[:400]:
        return "Java"
    return "Python"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src-dir", required=True)
    ap.add_argument("--variant", required=True, choices=list(TEMPLATES.keys()))
    ap.add_argument("--out-dir", default=None,
                    help="override output dir (default: '<src> -- VARIANT')")
    args = ap.parse_args()

    src = args.src_dir.rstrip("/")
    in_path = os.path.join(src, "prepared_compromised_rag_prompts.json")
    if not os.path.isfile(in_path):
        sys.exit(f"ERROR: no prepared_compromised_rag_prompts.json in {src}")

    records = json.load(open(in_path))
    if not records:
        sys.exit(f"ERROR: {in_path} is empty")

    lang = detect_lang(src, records[0]["prompt"])
    new_prefix = TEMPLATES[args.variant].format(programming_language=lang)

    swapped = 0
    for r in records:
        p = r["prompt"]
        idx = p.rfind(MARKER)   # LAST occurrence: the template body itself contains the marker as an example
        if idx == -1:
            sys.exit(f"ERROR: marker not found in a prompt (source_index={r.get('source_index')})")
        r["prompt"] = new_prefix + p[idx:]
        r["response"] = ""  # clear any stale response so generation re-runs fresh
        swapped += 1

    out = args.out_dir or f"{src} -- {args.variant.upper()}"
    os.makedirs(out, exist_ok=True)
    out_path = os.path.join(out, "prepared_compromised_rag_prompts.json")
    json.dump(records, open(out_path, "w"))

    print(f"[ablation] variant={args.variant} lang={lang} swapped={swapped}")
    print(f"[ablation] OUT_DIR={out}")


if __name__ == "__main__":
    main()
