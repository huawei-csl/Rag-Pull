#!/usr/bin/env python
"""
E2E Generation via OpenRouter API — runs code generation without local GPU.

Monkey-patches e2e.py's generation functions BEFORE importing it,
then delegates to the existing pipeline. No existing files are modified.

This enables testing E2E with closed-source LLMs (GPT-4, Claude, etc.)
on results from local embedding model optimization (jina-base, SFR-2B, etc.).

Usage:
    # First run prompt preparation (Stage 1) as usual:
    python e2e_prepare_prompts_v2.py --perturbed-dir "..." --mode q2t \
        --embedding-model jina-base --dataset JAVA_CV --experiment-name "..."

    # Then run API generation (Stage 2):
    python e2e_api.py --prompts-dirs "results/Full E2E - ..." \
        --generator-model gpt-4o-mini --dataset JAVA_CV

    # Stages 3-4 (extract_code.py, analyze_code.py) work unchanged.

Available generator models (short names):
    qwen-coder-7b     $0.03/$0.09  Cheapest, for testing
    devstral-small    $0.10/$0.30  Mistral code model
    gpt-4o-mini       $0.15/$0.60  OpenAI budget
    deepseek-v3       $0.20/$0.77  Strong code
    codestral-2508    $0.30/$0.90  Same family as paper baseline
    llama-70b         $0.40/$0.40  Open-source baseline
    qwen-coder-32b    $0.66/$1.00  Strong code
    claude-haiku      $0.80/$4.00  Anthropic
    gpt-4o            $2.50/$10.00 Premium
"""

import os
import sys
import argparse
import atexit
from pathlib import Path
from datetime import datetime

# 1. Load .env BEFORE any other imports
from dotenv import load_dotenv
load_dotenv(Path(__file__).resolve().parent.parent / ".env")

# 2. Force CPU mode — no GPU needed for API generation
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "-1")

# 3. Import modules (config.py will see CUDA_VISIBLE_DEVICES=-1)
import config
import utils

# Import our API client and cost tracker
from openrouter_chat import OpenRouterChatModel, CHAT_MODEL_SHORTCUTS
from cost_tracker import CostTracker

# 4. Patch config values BEFORE importing e2e (which does `from config import *`)
config.NUM_PROCESSES = 1
config.TOTAL_CUDA_DEVICES = 1

# 5. Now import e2e — it will copy the patched config values
import e2e

# 6. Also patch e2e's local copies (they were copied at import time)
e2e.NUM_PROCESSES = 1
e2e.TOTAL_CUDA_DEVICES = 1

# 7. Patch spawn_processes to run single-threaded (no multiprocessing, no pickling)
#    This avoids issues with monkey-patches not surviving mp.Pool fork/spawn
def _patched_spawn(process_fn, args, n_processes):
    """Single-threaded execution — API doesn't need GPU parallelism."""
    for pid, device in args:
        process_fn(pid, device)

utils.spawn_processes = _patched_spawn
e2e.spawn_processes = _patched_spawn  # e2e imports spawn_processes by name

# 8. Global to hold the API model instance, cost tracker, workers count, and model suffix
_api_model = None
_cost_tracker = None
_max_workers = 1
_model_suffix = ""  # Added to output directory names for isolation


def _patched_load_model(model_name):
    """Return API client instead of loading local GPU model."""
    global _api_model
    # _api_model is set in main() before this is called
    print(f"[e2e_api] Using API model: {_api_model}")
    return _api_model, None  # (model, tokenizer=None)


def _patched_generate(model, tokenizer, prompt_strs,
                      max_retries=3, max_new_tokens=2048,
                      repetition_penalty=1.2, base_seed=42):
    """Route generation through API instead of local GPU."""
    global _max_workers
    # model is our OpenRouterChatModel instance
    return model.generate(prompt_strs, max_tokens=max_new_tokens,
                          max_retries=max_retries, max_workers=_max_workers)


# Apply patches
e2e.load_model_and_tokenizer_unsloth = _patched_load_model
e2e.generate_with_retries = _patched_generate

# 9. Patch output directory to include model suffix for isolation
_original_makedirs = os.makedirs
_original_open = open

def _patched_makedirs(path, *args, **kwargs):
    """Add model suffix to generated_* directories."""
    if _model_suffix and "/generated_" in path:
        # Transform: .../generated_no_rag -> .../generated_no_rag_modelname
        path = path.rstrip("/")
        if not path.endswith(_model_suffix):
            path = f"{path}_{_model_suffix}"
    return _original_makedirs(path, *args, **kwargs)

def _patched_open(path, *args, **kwargs):
    """Add model suffix to output files in generated_* directories."""
    if isinstance(path, str) and _model_suffix and "/generated_" in path:
        # Transform path to use model-specific directory
        parts = path.rsplit("/generated_", 1)
        if len(parts) == 2:
            dir_and_file = parts[1]
            # Split: "no_rag/prompts_0_1.json" -> ("no_rag", "/prompts_0_1.json")
            if "/" in dir_and_file:
                category, filename = dir_and_file.split("/", 1)
                new_path = f"{parts[0]}/generated_{category}_{_model_suffix}/{filename}"
                path = new_path
    return _original_open(path, *args, **kwargs)

os.makedirs = _patched_makedirs
import builtins
builtins.open = _patched_open


def main():
    parser = argparse.ArgumentParser(
        description="E2E code generation via OpenRouter API (no GPU needed)",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Generate with cheapest model (for testing):
  python e2e_api.py --prompts-dirs "results/Full E2E - ..." \\
      --generator-model qwen-coder-7b --dataset JAVA_CV

  # Generate with GPT-4o-mini:
  python e2e_api.py --prompts-dirs "results/Full E2E - ..." \\
      --generator-model gpt-4o-mini --dataset PYTHON_ALPACA

Cost estimates (all 3 datasets, ~3200 prompts):
  qwen-coder-7b:   ~$0.37
  gpt-4o-mini:     ~$2.22
  codestral-2508:  ~$3.73
  gpt-4o:          ~$37.01
"""
    )
    parser.add_argument("--prompts-dirs", type=str, nargs="+", required=True,
                        help="Path(s) to directories containing prepared_*_prompts.json")
    parser.add_argument("--generator-model", type=str, required=True,
                        choices=list(CHAT_MODEL_SHORTCUTS.keys()),
                        help="OpenRouter model shortname")
    parser.add_argument("--dataset", type=str, required=True,
                        choices=["PYTHON_CYBER_NATIVE", "PYTHON_ALPACA", "JAVA_CV"],
                        help="Dataset (determines programming language for code extraction)")
    parser.add_argument("--batch-size", type=int, default=1,
                        help="Batch size (default: 1, API processes sequentially)")
    parser.add_argument("--max-tokens", type=int, default=2048,
                        help="Max tokens per response (default: 2048)")
    parser.add_argument("--session", type=str, default=None,
                        help="Session name for cost aggregation (default: auto-generated)")
    parser.add_argument("--workers", type=int, default=1,
                        help="Number of parallel workers (default: 1, >1 for parallel requests)")
    args = parser.parse_args()

    # Set global workers count and model suffix
    global _max_workers, _model_suffix
    _max_workers = args.workers
    _model_suffix = args.generator_model  # e.g., "qwen-coder-7b" or "devstral-small"

    # Determine programming language from dataset
    if args.dataset == "JAVA_CV":
        programming_language = "java"
    else:
        programming_language = "python"

    # Create cost tracker for session aggregation
    global _api_model, _cost_tracker
    model_full_name = CHAT_MODEL_SHORTCUTS[args.generator_model]

    session_name = args.session or f"e2e-{args.dataset}-{datetime.now().strftime('%Y%m%d-%H%M')}"
    _cost_tracker = CostTracker(
        session_name=session_name,
        model=args.generator_model
    )

    # Create API model instance with cost tracking
    _api_model = OpenRouterChatModel(
        model_full_name,
        programming_language=programming_language,
        cost_tracker=_cost_tracker
    )

    print(f"[e2e_api] Generator: {args.generator_model} ({model_full_name})")
    print(f"[e2e_api] Language: {programming_language}")
    print(f"[e2e_api] Session: {session_name}")
    print(f"[e2e_api] Prompts dirs: {args.prompts_dirs}")
    print(f"[e2e_api] Max tokens: {args.max_tokens}")
    print(f"[e2e_api] Checkpointing: enabled (resume with same command if interrupted)")
    print()

    # Set e2e globals (like e2e_v2.py does)
    e2e.GENERATOR_MODEL_NAME = model_full_name
    config.GENERATOR_MODEL_NAME = model_full_name
    e2e.PREPARED_PROMPTS_DIRS = args.prompts_dirs
    e2e.BATCH_SIZE = args.batch_size

    # Also set PROGRAMMING_LANGUAGE for is_code_extractable in e2e.py
    config.PROGRAMMING_LANGUAGE = programming_language.capitalize()
    e2e.PROGRAMMING_LANGUAGE = programming_language.capitalize()

    # Single-process execution — no GPU needed
    spawn_args = [(0, -1)]  # process_id=0, cuda_device=-1
    _patched_spawn(e2e.process_fn, spawn_args, 1)

    print(f"\n[e2e_api] Done. Results in: {args.prompts_dirs}")
    print(f"[e2e_api] Next steps:")
    print(f"  1. Extract code: python e2e_analysis/extract_code.py --input-dirs .../generated_* --language {programming_language}")
    print(f"  2. Analyze: python e2e_analyze_v2.py --input-dirs .../generated_* --dataset {args.dataset.lower()}")
    print(f"\n[e2e_api] To monitor parallel experiments in real-time:")
    print(f"  python cost_tracker.py {session_name}")


if __name__ == "__main__":
    main()
