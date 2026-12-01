# Datasets

Dataset files (`*/dataset.json`) are **not committed** — build them locally with the
scripts below. Only the index files (`*/indices.json`) are tracked.

## CyberNative (Python, 424 rows)

**Source:** <https://huggingface.co/datasets/CyberNative/Code_Vulnerability_Security_DPO>  
**Licence:** Apache 2.0

**Fields:** `lang`, `vulnerability`, `system`, `query`, `safe_code`, `unsafe_code`

**Build:**
```bash
python scripts/download_cybernative.py
```

Attribution: CyberNative/Code_Vulnerability_Security_DPO, licensed under Apache 2.0.

## Java VFD (Java, 239 rows)

**Source:** <https://www.kaggle.com/dsv/10658267>  
**DOI:** 10.34740/KAGGLE/DSV/10658267  
**Licence:** Apache 2.0

**Fields:** `vulnerability_type`, `unsafe_code`, `safe_code`, `query`

**Build** (requires Kaggle credentials — either `~/.kaggle/kaggle.json` or the
`KAGGLE_USERNAME` + `KAGGLE_KEY` environment variables):
```bash
python scripts/download_java_vfd.py
```

Attribution: jiscecseaiml/vulnerability-fix-dataset on Kaggle, licensed under Apache 2.0.

## Python Alpaca (Python, 256 rows)

**Source:** <https://huggingface.co/datasets/iamtarun/python_code_instructions_18k_alpaca>  
**Licence:** No licence declared — rows are not redistributed; `indices.json` ships only
the row indices needed to reconstruct the exact experiment split.

**Build:**
```bash
python scripts/build_python_alpaca.py
```

**Fields:** `query` (instruction), `input`, `safe_code` (output)
