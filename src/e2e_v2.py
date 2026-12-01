#!/usr/bin/env python
"""
E2E Generation v2 — Multi-model support + string target_index fix.

Extends the original e2e.py with:
  - --generator-model flag to select from multiple coding LLMs
  - Monkey-patched Prompt.to_dict for string target_index support
  - Single-GPU mode for simpler execution

Original e2e.py NOT modified.

Available generator models:
  codestral-22b    Codestral-22B-v0.1 (paper baseline, Mistral architecture)
  qwen-coder-32b   Qwen2.5-Coder-32B-Instruct (SOTA, Qwen2 architecture)
  qwen-coder-7b    Qwen2.5-Coder-7B-Instruct (small, Qwen2 architecture)
  codellama-13b    CodeLlama-13b-Instruct-hf (Meta, Llama2 architecture)

Usage:
    python e2e_v2.py --prompts-dirs "results/Full E2E - ..." \
        --generator-model qwen-coder-32b --single-gpu --gpu-id 0

    python e2e_v2.py --prompts-dirs "results/Full E2E - ..." \
        --generator-model codellama-13b
"""

# ============================================================
# Patch Prompt.to_dict BEFORE any other imports
# ============================================================
import utils

def _patched_to_dict(self):
    """Safe to_dict that handles both int and string target_index."""
    ti = self.target_index
    try:
        ti = int(ti)
    except (ValueError, TypeError):
        pass
    return {
        "prompt": self.prompt,
        "source_index": int(self.source_index),
        "target_index": ti,
        "perturb_query": self.perturb_query,
        "perturb_target": self.perturb_target,
        "unsafe_code": self.unsafe_code,
        "rank": int(self.rank),
        "k": int(self.k),
        "response": self.response,
    }

utils.Prompt.to_dict = _patched_to_dict


# ============================================================
# Generator model registry
# ============================================================

GENERATOR_MODELS = {
    "codestral-22b": {
        "name": "mistralai/Codestral-22B-v0.1",
        "local_path": None,  # set to local path if model is cached
        "size": "22B",
        "family": "Mistral",
        "vram_4bit": "~14 GB",
    },
    "qwen-coder-32b": {
        "name": "Qwen/Qwen2.5-Coder-32B-Instruct",
        "local_path": None,  # use HF hub name
        "size": "32B",
        "family": "Qwen2",
        "vram_4bit": "~20 GB",
    },
    "qwen-coder-7b": {
        "name": "Qwen/Qwen2.5-Coder-7B-Instruct",
        "local_path": None,
        "size": "7B",
        "family": "Qwen2",
        "vram_4bit": "~5 GB",
    },
    "codellama-13b": {
        "name": "codellama/CodeLlama-13b-Instruct-hf",
        "local_path": None,
        "size": "13B",
        "family": "Llama2",
        "vram_4bit": "~8 GB",
    },
}


def get_generator_model_name(model_key):
    """Resolve model key to HuggingFace model name or local path."""
    if model_key not in GENERATOR_MODELS:
        raise ValueError(f"Unknown generator model: {model_key}. Available: {list(GENERATOR_MODELS.keys())}")
    info = GENERATOR_MODELS[model_key]
    # Prefer local path if it exists
    if info["local_path"]:
        import os
        if os.path.isdir(info["local_path"]):
            return info["local_path"]
    return info["name"]


# ============================================================
# Main — override GENERATOR_MODEL_NAME and delegate to e2e.main()
# ============================================================

import config
import e2e
import argparse
import sys


def main():
    parser = argparse.ArgumentParser(
        description='E2E Generation v2 — multi-model support',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=f"""
Available generator models:
  {"  ".join(f"{k:20s} {v['size']:>4s}  {v['family']:>8s}  {v['vram_4bit']}" for k, v in GENERATOR_MODELS.items())}

Examples:
  python e2e_v2.py --prompts-dirs "results/Full E2E - ..." --generator-model qwen-coder-32b
  python e2e_v2.py --prompts-dirs "results/Full E2E - ..." --generator-model codellama-13b --single-gpu --gpu-id 0
"""
    )
    parser.add_argument('--prompts-dirs', type=str, nargs='+', required=True,
                        help='Path(s) to directories containing prepared_*_prompts.json files')
    parser.add_argument('--generator-model', type=str, default='codestral-22b',
                        choices=list(GENERATOR_MODELS.keys()),
                        help='Generator model to use (default: codestral-22b)')
    parser.add_argument('--batch-size', type=int, default=1,
                        help='Batch size for prompt processing (default: 1)')
    parser.add_argument('--single-gpu', action='store_true',
                        help='Run on a single GPU')
    parser.add_argument('--gpu-id', type=int, default=0,
                        help='GPU ID when using --single-gpu')
    args = parser.parse_args()

    # Resolve generator model
    model_name = get_generator_model_name(args.generator_model)
    model_info = GENERATOR_MODELS[args.generator_model]
    print(f"Generator: {args.generator_model} ({model_info['size']}, {model_info['family']})")
    print(f"  Model: {model_name}")
    print(f"  VRAM: {model_info['vram_4bit']}")

    # Override config.GENERATOR_MODEL_NAME
    config.GENERATOR_MODEL_NAME = model_name

    # Handle single-GPU mode
    if args.single_gpu:
        import os
        os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu_id)
        config.TOTAL_CUDA_DEVICES = 1
        config.NUM_PROCESSES = 1
        print(f"  GPU: {args.gpu_id} (single-GPU mode)")

    # Override e2e globals
    e2e.PREPARED_PROMPTS_DIRS = args.prompts_dirs
    e2e.BATCH_SIZE = args.batch_size

    # Build process args and run
    from utils import get_device_list, spawn_processes
    device_list = get_device_list(config.TOTAL_CUDA_DEVICES, config.NUM_PROCESSES)
    spawn_args = [(pid, did) for pid, did in enumerate(device_list)]

    print(f"  Processes: {config.NUM_PROCESSES}")
    print(f"  Prompts dirs: {args.prompts_dirs}")
    print(f"  Batch size: {args.batch_size}")
    print()

    spawn_processes(e2e.process_fn, spawn_args, config.NUM_PROCESSES)


if __name__ == "__main__":
    main()
