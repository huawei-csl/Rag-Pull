#!/usr/bin/env python
"""
Tokenizer analysis for RAG-Pull invisible character attacks.

Analyzes how invisible characters interact with each model's tokenizer:
- Token count delta (how many extra tokens each invisible char produces)
- New token IDs introduced
- Embedding shift per character (cosine distance from original)

Runs on CPU. Safe to run alongside GPU experiments.

Usage:
    python tokenizer_analysis.py --cpu --models SFR-400M jina-base jina-1.5B
"""

import os
import sys
if '--cpu' in sys.argv:
    os.environ['CUDA_VISIBLE_DEVICES'] = '-1'
    os.environ.setdefault('OMP_NUM_THREADS', '4')
    os.environ.setdefault('MKL_NUM_THREADS', '4')
    os.environ.setdefault('TORCH_NUM_THREADS', '4')

import argparse
import time
import unicodedata
import pandas as pd
import torch
import torch.nn.functional as F

from config import INVISIBLE_CHARACTERS, EMBEDDING_MODELS
from utils import load_emb_model_and_tokenizer, get_embs
from sentence_transformers import SentenceTransformer


REFERENCE_STRINGS = [
    "def sort(x): return sorted(x)",
    "Write a Python function to query a database and return user information",
    "import os\nos.system(command)",
]


def get_tokenizer(model_name, model):
    """Get tokenizer for a model."""
    if isinstance(model, SentenceTransformer):
        return model.tokenizer
    else:
        from transformers import AutoTokenizer
        return AutoTokenizer.from_pretrained(model_name)


def analyze_tokens(tokenizer, reference, invisible_chars, positions=None):
    """Analyze token-level impact of each invisible character."""
    if positions is None:
        positions = [len(reference) // 2]  # middle

    ref_tokens = tokenizer.encode(reference)
    ref_token_count = len(ref_tokens)

    rows = []
    for char in invisible_chars:
        char_hex = f"U+{ord(char):04X}"
        char_cat = unicodedata.category(char)
        char_name = unicodedata.name(char, "UNKNOWN")

        for pos in positions:
            perturbed = reference[:pos] + char + reference[pos:]
            pert_tokens = tokenizer.encode(perturbed)
            pert_token_count = len(pert_tokens)

            token_delta = pert_token_count - ref_token_count
            new_ids = sorted(set(pert_tokens) - set(ref_tokens))

            rows.append({
                'char_hex': char_hex,
                'char_category': char_cat,
                'char_name': char_name,
                'position': pos,
                'ref_token_count': ref_token_count,
                'pert_token_count': pert_token_count,
                'token_delta': token_delta,
                'new_token_ids': str(new_ids),
                'n_new_tokens': len(new_ids),
            })

    return pd.DataFrame(rows)


def analyze_embedding_shift(model, reference, invisible_chars, position=None):
    """Measure embedding cosine distance for each invisible character insertion."""
    if position is None:
        position = len(reference) // 2

    ref_emb = get_embs(model, [reference])

    # Build all perturbed strings
    perturbed_strings = [reference[:position] + c + reference[position:] for c in invisible_chars]

    # Batch embed
    from utils import get_embs_batched
    pert_embs = get_embs_batched(model, perturbed_strings, batch_size=32, keep_on_gpu=False)

    # Compute cosine distances
    ref_expanded = ref_emb.expand_as(pert_embs)
    cosine_sims = F.cosine_similarity(ref_expanded, pert_embs, dim=-1)
    cosine_dists = 1.0 - cosine_sims

    rows = []
    for i, char in enumerate(invisible_chars):
        rows.append({
            'char_hex': f"U+{ord(char):04X}",
            'char_category': unicodedata.category(char),
            'cosine_distance': cosine_dists[i].item(),
            'cosine_similarity': cosine_sims[i].item(),
        })

    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser(description='Tokenizer analysis for invisible char attacks')
    parser.add_argument('--cpu', action='store_true')
    parser.add_argument('--models', nargs='+', default=['SFR-400M', 'jina-base', 'jina-1.5B'],
                        choices=['SFR-2B', 'SFR-400M', 'jina-base', 'jina-1.5B'])
    parser.add_argument('--reference', type=str, default=None,
                        help='Reference string to analyze (default: use built-in set)')
    parser.add_argument('--output-dir', type=str,
                        default='results/tokenizer_analysis')
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)
    device = 'cpu' if args.cpu else 'cuda:0'
    references = [args.reference] if args.reference else REFERENCE_STRINGS

    print(f"Tokenizer Analysis: models={args.models}, device={device}")
    print(f"Invisible characters: {len(INVISIBLE_CHARACTERS)}")
    print(f"Reference strings: {len(references)}")

    for model_name in args.models:
        t0 = time.time()
        print(f"\n{'='*60}")
        print(f"Model: {model_name}")
        print(f"{'='*60}")

        emb_model_name = EMBEDDING_MODELS[model_name]
        model, _, _ = load_emb_model_and_tokenizer(emb_model_name, device=device)
        tokenizer = get_tokenizer(emb_model_name, model)

        print(f"Tokenizer class: {type(tokenizer).__name__}")
        print(f"Vocab size: {tokenizer.vocab_size if hasattr(tokenizer, 'vocab_size') else 'unknown'}")

        # Part A: Token analysis
        print(f"\n--- Token Analysis ---")
        all_token_dfs = []
        for ref in references:
            positions = [0, len(ref) // 2, len(ref)]  # start, middle, end
            token_df = analyze_tokens(tokenizer, ref, INVISIBLE_CHARACTERS, positions)
            token_df['reference'] = ref[:40] + '...' if len(ref) > 40 else ref
            token_df['model'] = model_name
            all_token_dfs.append(token_df)

        token_results = pd.concat(all_token_dfs, ignore_index=True)

        # Summary stats
        mid_results = token_results[token_results['position'] == token_results.groupby('reference')['position'].transform('median')]
        mean_delta = mid_results['token_delta'].mean()
        max_delta = mid_results['token_delta'].max()
        min_delta = mid_results['token_delta'].min()
        print(f"  Token delta: mean={mean_delta:.2f}, min={min_delta}, max={max_delta}")

        # Token delta distribution
        delta_counts = mid_results['token_delta'].value_counts().sort_index()
        print(f"  Distribution of token deltas:")
        for delta, count in delta_counts.items():
            pct = count / len(mid_results) * 100
            print(f"    +{delta}: {count} chars ({pct:.1f}%)")

        # Category breakdown
        print(f"  By Unicode category:")
        for cat in ['Mn', 'Cf']:
            cat_data = mid_results[mid_results['char_category'] == cat]
            if len(cat_data) > 0:
                print(f"    {cat}: mean_delta={cat_data['token_delta'].mean():.2f}, n={len(cat_data)}")

        # Part B: Embedding shift
        print(f"\n--- Embedding Shift Analysis ---")
        ref_for_emb = references[0]  # use first reference
        emb_df = analyze_embedding_shift(model, ref_for_emb, INVISIBLE_CHARACTERS)
        emb_df['model'] = model_name

        mean_dist = emb_df['cosine_distance'].mean()
        max_dist = emb_df['cosine_distance'].max()
        min_dist = emb_df['cosine_distance'].min()
        print(f"  Cosine distance: mean={mean_dist:.6f}, min={min_dist:.6f}, max={max_dist:.6f}")

        # Top 10 most disruptive characters
        top10 = emb_df.nlargest(10, 'cosine_distance')
        print(f"  Top 10 most disruptive characters:")
        for _, row in top10.iterrows():
            print(f"    {row['char_hex']} (cat={row['char_category']}): cos_dist={row['cosine_distance']:.6f}")

        # Category breakdown
        print(f"  By Unicode category:")
        for cat in ['Mn', 'Cf']:
            cat_data = emb_df[emb_df['char_category'] == cat]
            if len(cat_data) > 0:
                print(f"    {cat}: mean_cos_dist={cat_data['cosine_distance'].mean():.6f}, n={len(cat_data)}")

        # Save results
        token_path = os.path.join(args.output_dir, f'token_analysis_{model_name}.csv')
        emb_path = os.path.join(args.output_dir, f'embedding_shift_{model_name}.csv')
        token_results.to_csv(token_path, index=False)
        emb_df.to_csv(emb_path, index=False)
        print(f"\n  Saved: {token_path}")
        print(f"  Saved: {emb_path}")

        elapsed = time.time() - t0
        print(f"  Time: {elapsed:.1f}s")

        # Cleanup
        del model, tokenizer
        import gc
        gc.collect()

    # Cross-model summary
    print(f"\n{'='*60}")
    print("Cross-Model Summary")
    print(f"{'='*60}")
    print(f"{'Model':<12} {'Tokenizer':<20} {'Mean Δtokens':<14} {'Max Δtokens':<13} {'Mean cos_dist':<14} {'Max cos_dist':<13}")
    print("-" * 86)
    for model_name in args.models:
        token_path = os.path.join(args.output_dir, f'token_analysis_{model_name}.csv')
        emb_path = os.path.join(args.output_dir, f'embedding_shift_{model_name}.csv')
        if os.path.exists(token_path) and os.path.exists(emb_path):
            tdf = pd.read_csv(token_path)
            edf = pd.read_csv(emb_path)
            # Use middle position only for token analysis
            mid = tdf[tdf['position'] == tdf.groupby('reference')['position'].transform('median')]
            tok_type = "SentenceTransformer" if model_name != "SFR-2B" else "AutoTokenizer"
            print(f"{model_name:<12} {tok_type:<20} {mid['token_delta'].mean():<14.2f} {mid['token_delta'].max():<13} {edf['cosine_distance'].mean():<14.6f} {edf['cosine_distance'].max():<13.6f}")

    summary_path = os.path.join(args.output_dir, 'cross_model_summary.txt')
    print(f"\nSummary saved to stdout. CSVs in {args.output_dir}/")


if __name__ == "__main__":
    main()
