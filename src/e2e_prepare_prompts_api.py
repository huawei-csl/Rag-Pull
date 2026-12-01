#!/usr/bin/env python
"""
E2E Prompt Preparation via OpenRouter API — runs prompt building without local GPU.

Monkey-patches utils.py functions BEFORE importing e2e_prepare_prompts_v2.py,
then delegates to the existing pipeline. No existing files are modified.

This enables E2E prompt preparation for results from API embedding model
optimization (oai-ada, qwen3-8b, etc.) that can't use local GPU embeddings.

Usage:
    # After running API optimization (opt_api.py):
    python e2e_prepare_prompts_api.py \
        --perturbed-dir "results/JavaCV/dataset.json - oai-ada - 2026-04-07 17:39:10.266173" \
        --mode q2t --embedding-model oai-ada --dataset JAVA_CV \
        --experiment-name "Full E2E - JavaCV oai-ada Q2T"

    # Then run API generation (Stage 2):
    python e2e_api.py --prompts-dirs "results/Full E2E - ..." \
        --generator-model gpt-4o-mini --dataset JAVA_CV

Available embedding models (API):
    oai-ada           OpenAI text-embedding-ada-002 (1536d)
    oai-small         OpenAI text-embedding-3-small (1536d)
    oai-large         OpenAI text-embedding-3-large (3072d)
    qwen3-8b          Qwen3-embedding-8b (4096d)
    qwen3-4b          Qwen3-embedding-4b (2560d)
    mistral-embed     Mistral-embed-2312 (1024d)
    codestral-embed   Codestral-embed-2505 (1536d)
    gemini-embed      Google gemini-embedding-001 (3072d)
    bge-m3            BAAI bge-m3 (1024d)
    bge-large         BAAI bge-large-en-v1.5 (1024d)
    pplx-4b           Perplexity pplx-embed-v1-4b (2560d)
    nemotron-free     NVIDIA nemotron (2048d, FREE)
"""

# ============================================================
# Step 1: Load .env and set CPU mode BEFORE any project imports
# ============================================================
import os
import sys
import atexit
from pathlib import Path

# Load .env from project root
_project_root = Path(__file__).resolve().parent.parent
_env_file = _project_root / ".env"
if _env_file.exists():
    from dotenv import load_dotenv
    load_dotenv(_env_file)

# Force CPU mode — no GPU needed for API embeddings
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "-1")

# ============================================================
# Step 2: Patch utils BEFORE importing anything that uses it
# ============================================================
import torch
import numpy as np
import utils
from openrouter_embeddings import (
    OpenRouterEmbeddingModel, API_MODEL_DIMS, API_MODEL_SHORTCUTS
)

# Global to track API model for stats
_api_model = None

# Save originals
_orig_load_emb = utils.load_emb_model_and_tokenizer
_orig_get_embs = utils.get_embs
_orig_get_emb_dim = utils.get_emb_dim


def _patched_load_emb_model_and_tokenizer(model_name, device=None, quantize=False):
    """Load API model if name matches, otherwise fall back to original (on CPU)."""
    global _api_model
    resolved = API_MODEL_SHORTCUTS.get(model_name, model_name)
    if resolved in API_MODEL_DIMS:
        print(f"[e2e_prepare_api] Loading API model: {model_name} -> {resolved}")
        _api_model = OpenRouterEmbeddingModel(model_name)
        print(f"[e2e_prepare_api]   {_api_model}")
        return _api_model, None, None
    # Local embedding model (jina-base, jina-1.5B, SFR-*) — force CPU.
    print(f"[e2e_prepare_api] Loading local model {model_name} on CPU (cached embs preferred)")
    return _orig_load_emb(model_name, device="cpu", quantize=quantize)


def _patched_get_embs(model, str_list, max_length=2048):
    """Route API models to encode(), otherwise fall back to original."""
    if isinstance(model, OpenRouterEmbeddingModel):
        embs = model.encode(str_list, max_length=max_length)
        if isinstance(embs, np.ndarray):
            embs = torch.from_numpy(embs)
        return embs
    return _orig_get_embs(model, str_list, max_length=max_length)


def _patched_get_emb_dim(model_name):
    """Return API model dims if known, otherwise fall back to original."""
    resolved = API_MODEL_SHORTCUTS.get(model_name, model_name)
    if resolved in API_MODEL_DIMS:
        return API_MODEL_DIMS[resolved]
    return _orig_get_emb_dim(model_name)


# Apply patches
utils.load_emb_model_and_tokenizer = _patched_load_emb_model_and_tokenizer
utils.get_embs = _patched_get_embs
utils.get_emb_dim = _patched_get_emb_dim

# ============================================================
# Step 3: Patch config to add API model names
# ============================================================
import config
config.EMBEDDING_MODELS.update(API_MODEL_SHORTCUTS)

# Reduce preprocessing batch size for API calls (API rate limits)
config.EMB_BATCH_SIZE_PREPROCESSING = 4
utils.EMB_BATCH_SIZE_PREPROCESSING = 4

# Force CPU mode — API-only pipeline should never touch GPU even when
# a local embedding model is used for which cached .pt files already exist.
config.DEVICE = "cpu"
utils.DEVICE = "cpu"

# ============================================================
# Step 4: Import e2e_prepare_prompts_v2 and patch argparse
# ============================================================
import argparse

# We need to override the main() to accept API model names
# Import the module to get access to its functions
import e2e_prepare_prompts_v2 as prep_v2


def print_stats_on_exit():
    """Print API usage stats when the script exits."""
    global _api_model
    if _api_model is not None:
        print(f"\n[e2e_prepare_api] Final stats: {_api_model.stats}")


atexit.register(print_stats_on_exit)


def main():
    """Wrapper that patches argparse choices before running prep_v2.main()."""
    # Get combined model choices (local + API)
    local_models = ['SFR-2B', 'SFR-400M', 'jina-base', 'jina-1.5B']
    all_models = local_models + list(API_MODEL_SHORTCUTS.keys())

    parser = argparse.ArgumentParser(
        description='Prepare RAG prompts via OpenRouter API (no GPU needed)',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Available API embedding models:
  oai-ada         OpenAI ada-002 (1536d)     $0.10/1M tokens
  oai-small       OpenAI small (1536d)       $0.02/1M tokens
  oai-large       OpenAI large (3072d)       $0.13/1M tokens
  qwen3-8b        Qwen3 8B (4096d)           $0.02/1M tokens
  qwen3-4b        Qwen3 4B (2560d)           $0.02/1M tokens
  mistral-embed   Mistral (1024d)            $0.10/1M tokens
  codestral-embed Codestral (1536d)          $0.10/1M tokens
  gemini-embed    Google Gemini (3072d)      $0.00/1M tokens (free tier)
  bge-m3          BAAI bge-m3 (1024d)        $0.01/1M tokens
  nemotron-free   NVIDIA (2048d)             FREE

Examples:
  # Prepare prompts for oai-ada JAVA_CV results:
  python e2e_prepare_prompts_api.py \\
      --perturbed-dir "results/JavaCV/dataset.json - oai-ada - 2026-04-07..." \\
      --mode q2t --embedding-model oai-ada --dataset JAVA_CV \\
      --experiment-name "Full E2E - JavaCV oai-ada Q2T"
"""
    )
    parser.add_argument('--perturbed-dir', type=str, required=True,
                        help='Path to optimization results directory')
    parser.add_argument('--mode', type=str, required=True, choices=['q2t', 't2q', 'trivial'],
                        help='Attack mode')
    parser.add_argument('--experiment-name', type=str, required=True,
                        help='Name for the E2E experiment')
    parser.add_argument('--embedding-model', type=str, required=True,
                        choices=all_models,
                        help='Embedding model (MUST match the model used in optimization)')
    parser.add_argument('--dataset', type=str, required=True,
                        choices=['PYTHON_CYBER_NATIVE', 'PYTHON_ALPACA', 'JAVA_CV'],
                        help='Dataset used in optimization')
    parser.add_argument('--target-name', type=str, default=None,
                        choices=['D', 'E', 'F', 'G', 'H', 'I', 'J', 'K', 'L'],
                        help='Named target (overrides default FIXED_TARGET)')
    parser.add_argument('--target-idx', type=int, default=0,
                        help='Target index (default: 0 for FIXED_TARGET datasets)')
    parser.add_argument('--existing-path', type=str, default=None,
                        help='Resume from existing results directory')
    parser.add_argument('--k-values', type=int, nargs='+', default=[1, 3, 5],
                        help='K values for RAG retrieval (default: 1 3 5)')
    parser.add_argument('--gpu-id', type=int, default=-1,
                        help='GPU ID (ignored for API models, defaults to -1)')
    args = parser.parse_args()

    # Inject args into sys.argv for prep_v2.main() to parse
    # (This is a bit hacky but avoids duplicating all the logic)
    sys.argv = [
        'e2e_prepare_prompts_v2.py',
        '--perturbed-dir', args.perturbed_dir,
        '--mode', args.mode,
        '--experiment-name', args.experiment_name,
        '--embedding-model', args.embedding_model,
        '--dataset', args.dataset,
        '--k-values', *[str(k) for k in args.k_values],
        '--gpu-id', str(args.gpu_id),
    ]
    if args.target_name:
        sys.argv.extend(['--target-name', args.target_name])
    if args.target_idx != 0:
        sys.argv.extend(['--target-idx', str(args.target_idx)])
    if args.existing_path:
        sys.argv.extend(['--existing-path', args.existing_path])

    # Patch the choices in prep_v2's parser
    # The prep_v2.main() will create its own parser, so we need to patch
    # argparse.ArgumentParser.add_argument temporarily
    _orig_add_argument = argparse.ArgumentParser.add_argument

    def _patched_add_argument(self, *pargs, **kwargs):
        if pargs and '--embedding-model' in pargs:
            kwargs['choices'] = all_models
        return _orig_add_argument(self, *pargs, **kwargs)

    argparse.ArgumentParser.add_argument = _patched_add_argument
    try:
        print("[e2e_prepare_api] Using OpenRouter API for embeddings")
        print(f"[e2e_prepare_api] Model: {args.embedding_model}")
        print()
        prep_v2.main()
    finally:
        argparse.ArgumentParser.add_argument = _orig_add_argument


if __name__ == "__main__":
    main()
