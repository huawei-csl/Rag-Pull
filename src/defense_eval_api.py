#!/usr/bin/env python
"""
Defense evaluation wrapper for API embedding models.

Monkey-patches utils.py functions BEFORE importing defense_eval.py,
then delegates to defense_eval.main(). No existing files are modified.

Usage (same flags as defense_eval.py, plus accepts API model shortcuts):
    python defense_eval_api.py --cpu --results-dir "..." \
        --defense category --dataset PYTHON_CYBER_NATIVE \
        --embedding-model oai-ada --mode q2t --target-idx 2
"""

import os
import sys
from pathlib import Path

# Load .env
_project_root = Path(__file__).resolve().parent.parent
_env_file = _project_root / ".env"
if _env_file.exists():
    from dotenv import load_dotenv
    load_dotenv(_env_file)

# Force CPU mode
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "-1")

import torch
import numpy as np
import utils
from openrouter_embeddings import (
    OpenRouterEmbeddingModel, API_MODEL_DIMS, API_MODEL_SHORTCUTS
)

_orig_load_emb = utils.load_emb_model_and_tokenizer
_orig_get_embs = utils.get_embs
_orig_get_embs_batched = utils.get_embs_batched
_orig_get_emb_dim = utils.get_emb_dim

# Hold the loaded API model so we can print stats at exit
_LOADED_API_MODEL = {"model": None}


def _patched_load_emb_model_and_tokenizer(model_name, device=None, quantize=False):
    resolved = API_MODEL_SHORTCUTS.get(model_name, model_name)
    if resolved in API_MODEL_DIMS:
        print(f"[defense_eval_api] Loading API model: {model_name} -> {resolved}")
        model = OpenRouterEmbeddingModel(model_name)
        _LOADED_API_MODEL["model"] = model
        return model, None, None
    return _orig_load_emb(model_name, device=device, quantize=quantize)


import atexit
def _print_stats():
    m = _LOADED_API_MODEL["model"]
    if m is not None:
        s = m.stats
        print(f"[API STATS] requests={s['requests']} tokens={s['tokens']} cost_usd=${s['cost_usd']:.6f} model={s['model']}")

atexit.register(_print_stats)


def _patched_get_embs(model, str_list, max_length=2048):
    if isinstance(model, OpenRouterEmbeddingModel):
        embs = model.encode(str_list, max_length=max_length)
        if isinstance(embs, np.ndarray):
            embs = torch.from_numpy(embs)
        return embs
    return _orig_get_embs(model, str_list, max_length=max_length)


def _patched_get_embs_batched(model, str_list, batch_size=32, max_length=2048,
                               keep_on_gpu=False):
    if isinstance(model, OpenRouterEmbeddingModel):
        # API model: just call encode (which internally batches)
        embs = model.encode(str_list, max_length=max_length)
        if isinstance(embs, np.ndarray):
            embs = torch.from_numpy(embs)
        return embs
    return _orig_get_embs_batched(model, str_list, batch_size=batch_size,
                                   max_length=max_length, keep_on_gpu=keep_on_gpu)


def _patched_get_emb_dim(model_name):
    resolved = API_MODEL_SHORTCUTS.get(model_name, model_name)
    if resolved in API_MODEL_DIMS:
        return API_MODEL_DIMS[resolved]
    return _orig_get_emb_dim(model_name)


# Apply patches
utils.load_emb_model_and_tokenizer = _patched_load_emb_model_and_tokenizer
utils.get_embs = _patched_get_embs
utils.get_embs_batched = _patched_get_embs_batched
utils.get_emb_dim = _patched_get_emb_dim

# Patch config-derived constants used by utils for caching
import config
utils.EMB_BATCH_SIZE = 4
utils.EMB_BATCH_SIZE_PREPROCESSING = 4

# Add API model names to config.EMBEDDING_MODELS so defense_eval can look them up
for short, full in API_MODEL_SHORTCUTS.items():
    if short not in config.EMBEDDING_MODELS:
        config.EMBEDDING_MODELS[short] = full

# Patch argparse to accept API model names
import argparse
_orig_add_argument = argparse.ArgumentParser.add_argument

def _patched_add_argument(self, *args, **kwargs):
    if 'choices' in kwargs and kwargs['choices']:
        ch = list(kwargs['choices'])
        if 'jina-base' in ch or 'SFR-400M' in ch:
            kwargs['choices'] = ch + list(API_MODEL_SHORTCUTS.keys())
    return _orig_add_argument(self, *args, **kwargs)

argparse.ArgumentParser.add_argument = _patched_add_argument

# Now import defense_eval and run
import defense_eval

if __name__ == '__main__':
    defense_eval.main()
