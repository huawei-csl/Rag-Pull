#!/usr/bin/env python
"""
API-based optimization — runs RAG-Pull attack via OpenRouter embedding API.

Monkey-patches utils.py functions BEFORE importing opt.py, then delegates
to opt.main(). No existing files are modified.

Usage:
    python opt_api.py --dataset PYTHON_ALPACA --embedding-model oai-small \
        --mode q2t --target-name D --max-perturbs 0.5

    python opt_api.py --dataset JAVA_CV --embedding-model codestral-embed \
        --mode q2t --target-idx 0 --max-perturbs 0.5

Available API models:
    codestral-embed   mistralai/codestral-embed-2505 (3072d, code-specialized)
    gemini-embed      google/gemini-embedding-001 (3072d)
    oai-large         openai/text-embedding-3-large (3072d)
    oai-ada           openai/text-embedding-ada-002 (1536d)
    mistral-embed     mistralai/mistral-embed-2312 (1024d)
    oai-small         openai/text-embedding-3-small (1536d)
    qwen3-4b          qwen/qwen3-embedding-4b (2560d, code retrieval)
    pplx-4b           perplexity/pplx-embed-v1-4b (2560d)
    qwen3-8b          qwen/qwen3-embedding-8b (4096d, code retrieval)
    bge-m3            baai/bge-m3 (1024d)
    bge-large         baai/bge-large-en-v1.5 (1024d)
    nemotron-free     nvidia/llama-nemotron-embed-vl-1b-v2:free (2048d, FREE)
"""

# ============================================================
# Step 1: Load .env and set CPU mode BEFORE any project imports
# ============================================================
import os
import sys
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

# Save originals
_orig_load_emb = utils.load_emb_model_and_tokenizer
_orig_get_embs = utils.get_embs
_orig_get_emb_dim = utils.get_emb_dim


def _patched_load_emb_model_and_tokenizer(model_name, device=None,
                                           quantize=False):
    """Load API model if name matches, otherwise fall back to original."""
    resolved = API_MODEL_SHORTCUTS.get(model_name, model_name)
    if resolved in API_MODEL_DIMS:
        print(f"[opt_api] Loading API model: {model_name} -> {resolved}")
        model = OpenRouterEmbeddingModel(model_name)
        print(f"[opt_api]   {model}")
        return model, None, None
    return _orig_load_emb(model_name, device=device, quantize=quantize)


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

# Reduce preprocessing batch size for API calls.
# Default is 256 strings per batch → ~130K tokens, which exceeds API limits
# for some providers (codestral-embed, gemini-embed).
# Must patch BOTH config and utils because utils does "from config import"
# which creates a local copy that won't see later config changes.
config.EMB_BATCH_SIZE_PREPROCESSING = 4
utils.EMB_BATCH_SIZE_PREPROCESSING = 4

# ============================================================
# Step 4: Import opt and patch argparse choices
# ============================================================
import opt
import argparse
import atexit

# opt.py restricts --embedding-model to local models via choices=[...]
# We need to patch the parser to accept API model names too.
# Override opt.main() to inject API choices before parsing.
_orig_main = opt.main


def _patched_main():
    """Wrapper that patches argparse choices before running opt.main()."""
    # Temporarily replace argparse.ArgumentParser to intercept --embedding-model
    _orig_add_argument = argparse.ArgumentParser.add_argument

    def _patched_add_argument(self, *args, **kwargs):
        # When opt.py adds --embedding-model with choices, extend the choices
        if args and '--embedding-model' in args:
            existing = list(kwargs.get('choices', []) or [])
            kwargs['choices'] = existing + list(API_MODEL_SHORTCUTS.keys())
        return _orig_add_argument(self, *args, **kwargs)

    argparse.ArgumentParser.add_argument = _patched_add_argument
    try:
        _orig_main()
    finally:
        argparse.ArgumentParser.add_argument = _orig_add_argument


opt.main = _patched_main


def _print_api_stats():
    """Print API usage stats on exit."""
    # Find any OpenRouterEmbeddingModel instances that were used
    # The model is stored in the thread's local scope, but we can
    # check if any API calls were made via the module-level wrapper
    print("\n[opt_api] === API Session Stats ===")
    # Stats are tracked per-model instance; we can't easily access them here
    # The individual encode() calls print cost in the response
    print("[opt_api] Check log for per-request cost tracking")


atexit.register(_print_api_stats)

if __name__ == "__main__":
    opt.main()
