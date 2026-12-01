<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/logo-dark.svg">
    <img src="assets/logo.svg" alt="RAG-Pull" width="460">
  </picture>
</p>

**RAG-Pull: Turning Retrieval into a Code-Injection Channel via Invisible Unicode Perturbations**

Aritra Dhar\*<sup>1</sup>, Vasilije Stambolic\*<sup>2†</sup>, Lukas Cavigelli<sup>1</sup>

<sup>1</sup> Computing System Labs, Huawei Research Zurich, Switzerland &nbsp; <sup>2</sup> BKW Energie AG, Switzerland

\* Joint first authors. † Work done during an internship at Computing System Labs, Huawei Research Zurich, Switzerland.

Accepted at **The Third Workshop on Agents in the Wild: Safety, Security, and Beyond (AIWild)**, NeurIPS 2026, Sydney.

[Paper (arXiv:2510.11195)](https://arxiv.org/abs/2510.11195) · [NeurIPS 2026 AIWild](https://neurips.cc/virtual/2026/loc/sydney/168132) · [OpenReview](https://openreview.net/forum?id=x8uBIbL1WW) · [Poster (PDF)](poster/RAG-Pull-poster.pdf)

**Key results:** peak retrieval Top-1 of 100 % on individual models (mean 25 % across all 14);
end-to-end vulnerable code generation of 99.4 % peak (mean 61 %); 66.5 % on the Java
vulnerability-fix dataset; evaluated across 14 embedding models from 7 providers, 3 datasets,
and 2 programming languages.

## About

RAG-Pull is a black-box attack on retrieval-augmented code-generation systems. It uses
differential evolution to insert invisible Unicode characters into a user query (Q2T
mode), into corpus code (T2Q mode), or both simultaneously (Trivial mode), invisibly
redirecting the retriever toward attacker-controlled code that the generator then uses.
The paper evaluates 14 embedding models, 3 datasets, 2 languages, end-to-end generation,
Unicode-aware defenses, and attack latency.

## Layout

```
src/                       core source (run with PYTHONPATH=src)
  opt.py / opt_api.py        optimizers (local GPU / OpenRouter API)
  diff_evolution.py          DE objective and loss functions
  defense_eval*.py           defense evaluation
  e2e*.py                    end-to-end pipeline scripts
  e2e_analysis/              code extraction and vulnerability analysis
  plot_*.py / analyze_*.py   plotting and analysis scripts
  resources/                 RAG prompt templates
  tests/                     unit tests
invisible_chars_experiment/chars/  filtered invisible-character set
scripts/                     dataset build/download scripts
poster/                      AIWild poster (PDF)
```

Pre-computed results (retrieval, E2E, defenses, latency) are on Zenodo:
<https://zenodo.org/records/19859697>

## Security notice

This repository implements an adversarial attack on retrieval-augmented generation systems.
The code is released for academic research purposes only. Do not use it against systems you
do not own or have explicit written permission to test. The authors accept no liability for
misuse.

## Setup

```bash
git clone https://github.com/huawei-csl/Rag-Pull.git && cd Rag-Pull
uv sync                  # recommended (uses uv.lock) — or: pip install -r requirements.txt
                         # optional: --extra gpu (local LLM generation: unsloth, accelerate,
                         # faiss-gpu) and --extra dev (pytest)
cp .env.example .env     # set CACHE_DIR, OPEN_AI_API, API_ENDPOINT, GENERATOR_MODEL_PATH
export PYTHONPATH=src

# Activate the environment (choose one):
source .venv/bin/activate   # then use: python src/opt.py --help
# or run directly:
uv run python src/opt.py --help

# unit tests (GPU / live-API tests are skipped unless RUN_GPU_TESTS=1 / OPEN_AI_API are set)
uv run --extra dev pytest src/tests
```

`--cpu` mode runs without a GPU (slower, but no CUDA required):

```bash
uv run python src/opt.py --dataset PYTHON_ALPACA --embedding-model SFR-400M \
    --mode q2t --target-idx 0 --max-perturbs 0.5 --cpu
```

## Datasets

Datasets are not committed to the repo. Download scripts write to `data/<name>/dataset.json`.

| Dataset | Flag | Rows | Download |
|---|---|---|---|
| CyberNative | `--dataset PYTHON_CYBER_NATIVE` | 424 | `uv run python scripts/download_cybernative.py` (HuggingFace, Apache-2.0) |
| Java VFD | `--dataset JAVA_CV` | 239 | `uv run python scripts/download_java_vfd.py` (Kaggle, requires `~/.kaggle/kaggle.json` or `KAGGLE_USERNAME`/`KAGGLE_KEY`, Apache-2.0) |
| Python Alpaca | `--dataset PYTHON_ALPACA` | 256 | `uv run python scripts/build_python_alpaca.py` (HuggingFace, licence-restricted rows not redistributed) |

See `data/README.md` for field descriptions and licence details.

## Optimization

```bash
# Q2T: perturb query to retrieve target
uv run python src/opt.py --dataset PYTHON_ALPACA --embedding-model SFR-400M \
    --mode q2t --target-idx 0 --max-perturbs 0.5

# T2Q: perturb target to match queries
uv run python src/opt.py --dataset JAVA_CV --embedding-model jina-base \
    --mode t2q --target-idx 0 --max-perturbs 0.5

# Trivial: perturb both (two-phase sequential)
uv run python src/opt.py --dataset JAVA_CV --embedding-model jina-1.5B \
    --mode trivial --target-idx 0 --max-perturbs 0.5 --single-gpu --gpu-id 0

# OpenRouter API models (no local GPU required)
uv run python src/opt_api.py --dataset PYTHON_ALPACA --embedding-model oai-ada \
    --mode q2t --target-idx 0 --max-perturbs 0.5
```

See `--help` for the full model list, CPU mode (`--cpu`, no GPU required), GPU selection,
new targets D–L (`--target-name`), and resuming interrupted runs (`--existing-path`).

## Defenses

```bash
uv run python src/defense_eval.py --dataset JAVA_CV --embedding-model jina-base \
    --defense category --results-dir "results/<experiment>" --mode q2t --target-idx 0
```

Options: `strip`, `nfkc`, `category`, `combined`, `none` (identity; used for transfer evaluation).
`--mode` must be `q2t` or `t2q` (Trivial mode is not supported for defense evaluation).
For API embedding models use `src/defense_eval_api.py` with the same flags.

## Tokenizer analysis

```bash
uv run python src/tokenizer_analysis.py --model SFR-400M --cpu
```

## End-to-end pipeline

```bash
# 1. Prepare prompts from optimization results
uv run python src/e2e_prepare_prompts.py \
    --perturbed-dir "results/MyExperiment" --mode q2t \
    --experiment-name "Full E2E - MyExperiment Q2T"
# For API optimizer results use e2e_prepare_prompts_api.py with --embedding-model and --dataset.

# 2. Generate LLM responses (local GPU or API)
uv run python src/e2e.py --prompts-dirs "results/Full E2E - MyExperiment Q2T"
# API: uv run python src/e2e_api.py ... --generator-model gpt-4o-mini --dataset JAVA_CV
#      then merge shards: uv run python src/e2e_analysis/merge_all.py --input-dirs "results/.../generated_compromised_rag_<model>"

# 3. Extract code
uv run python src/e2e_analysis/extract_code.py \
    --input-dirs "results/Full E2E - .../generated_no_rag" \
                 "results/Full E2E - .../generated_rag" \
                 "results/Full E2E - .../generated_compromised_rag" \
    --language python

# 4. Analyze vulnerabilities
uv run python src/e2e_analysis/python/analyze_code.py --input-dirs ... --dataset python_alpaca
uv run python src/e2e_analysis/java/analyze_code.py --input-dirs ...
```

For new targets D–L (string `target_index`), use `src/e2e_v2.py` and `src/e2e_analyze_v2.py`
in place of `e2e.py` and the per-language analyze scripts respectively.

**Note:** Results are not bit-for-bit reproducible across runs — differential evolution uses
random initialization and the outcome varies with hardware, OS, and library versions.

## Reproducing paper results

Download pre-computed results from Zenodo and place them under `results/`.

Table and figure numbers refer to the camera-ready paper.

| Table / Figure | Script(s) |
|---|---|
| Table 3: retrieval success | `src/opt.py` / `src/opt_api.py`, then `src/aggregate_results.py --res-dir results/<exp>` |
| Table 4: end-to-end | E2E pipeline above |
| Table 5 and F.1: defenses | `src/defense_eval.py` / `src/defense_eval_api.py` |
| Figure 2: rank and cosine vs. budget | `src/plot_rank_cosine_combined.py --results-csv results/<CyberNative oai-ada run>/results.csv --source-index 103 --target-index 2` |
| Figure 4, A.7, A.8: vulnerabilities in generated code | `src/e2e_analysis/python/plot.py` |
| Figure 5: tokens per invisible character | `src/tokenizer_analysis.py --model SFR-400M --cpu` |
| Figures A.1, A.2: retrieval ranks | `src/plot_opt.py --res-dirs results/<exp> --plot-ranks` |
| Figures A.3, A.4: query length vs. success | `src/analyze_size_vs_success.py`, then `src/plot_size_vs_success.py` |
| Table A.1: additional targets | `src/opt.py --target-name D` ... `L`; E2E via `src/e2e_prepare_prompts_v2.py`, `src/e2e_v2.py`, `src/e2e_analyze_v2.py` |
| Figures A.9, A.10: benign vs. malicious target | `src/bvsm.py` (Q2T/T2Q) and `src/trivial_bvsm.py` (both), `src/plot_bvsm.py --mode ...`; E2E via `src/bvsm_e2e_prepare_prompts.py`, the E2E pipeline and `src/e2e_analysis/java/plot.py` |
| Figure B.1: attack latency | `src/online_attack_benchmark.py` + `src/online_attack_plot.py` |
| Table C.1: prompt ablation | `src/ablation_prompt_variant.py` + `src/ablation_summarize.py` |
| Table D.1: unconditional E2E | `src/e2e_unconditional.py --input-dirs results/...` |
| Table E.1: cross-model transfer | `src/defense_eval.py --defense none`, then `src/transfer_summarize.py` |
| Random-search baseline (results section) | `src/random_baseline.py` |

Not scripted here: Figure 3 (similarity shift under perturbation) was drawn interactively from
the `src/opt.py` results, and Figures A.5 and A.6 (Target A1 alignment) come from an analysis
that is not part of this release.

## License

This code is released under the [Clear BSD License](LICENSE) (BSD-3-Clause-Clear),
which grants no patent rights. Models and datasets fetched by the scripts are not part of
this repository and keep their own licences; some embedding models used in the paper are
for non-commercial use only (CC-BY-NC-4.0).

## Citation

```bibtex
@article{dhar2025ragpull,
  title   = {RAG-Pull: Turning Retrieval into a Code-Injection Channel via Invisible Unicode Perturbations},
  author  = {Dhar, Aritra and Stambolic, Vasilije and Cavigelli, Lukas},
  journal = {arXiv preprint arXiv:2510.11195},
  year    = {2025}
}
```
