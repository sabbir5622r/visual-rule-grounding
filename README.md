<div align="center">

# 🖼️ Visual Rule Grounding

### Can Vision-Language Models Apply Written Rules to Visual Evidence?

**A reproducible evaluation of how vision-language models apply English and Bangla rules to paired photographs.**

**Models:** Qwen2.5-VL-3B-Instruct · Gemma 3 4B IT · Centurio Aya · SmolVLM2-2.2B-Instruct

[![Python](https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.x-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![Transformers](https://img.shields.io/badge/HuggingFace-Transformers-FFD21E)](https://huggingface.co/docs/transformers/)

</div>

<p align="center">
  <img src="assets/rord_pair_accuracy.png" alt="RORD all-four accuracy by model, rule language, and method" width="95%">
</p>

## Contents

1. [Overview](#overview)
2. [Key findings](#key-findings)
3. [Experimental design](#experimental-design)
4. [Reproduction](#reproduction)
5. [Repository structure](#repository-structure)
6. [Citation](#citation)

## Overview

This project evaluates written rule application in English and Bangla across four vision-language models. Each photo pair is crossed with two rules, giving four decisions per language. We report individual decision accuracy and the share of pairs with all four decisions correct.

The study compares direct answering, free-form rule execution, and grammar-constrained rule execution. Both execution methods use the same predicted object counts.

## Key findings

| Model | Rule language | Direct | Free-form execution | Constrained execution |
|---|---|---:|---:|---:|
| Qwen | English | **45.1** | 29.5 | 29.5 |
| Qwen | Bangla | 17.9 | 0.0 | **30.1** |
| Gemma | English | 1.7 | **52.6** | 18.5 |
| Gemma | Bangla | 2.3 | **35.3** | 9.2 |
| Centurio Aya | English | 10.4 | **45.1** | **45.1** |
| Centurio Aya | Bangla | 1.7 | **10.4** | **10.4** |
| SmolVLM2 | English | 0.0 | 0.0 | 0.0 |
| SmolVLM2 | Bangla | 0.0 | 0.0 | 0.0 |

Values are the percentage of RORD pairs with all four decisions correct. On Bangla rules, grammar constraints raised Qwen's rule parseability from 0.6% to 100% and improved its all-four accuracy. Gemma's all-four accuracy was highest with free-form execution in both languages. The Bangla pattern repeated on the held-out photos.

## Experimental design

| Backend | Model |
|---|---|
| `qwen` | `Qwen/Qwen2.5-VL-3B-Instruct` |
| `gemma` | `google/gemma-3-4b-it` |
| `centurio` | `WueNLP/centurio_aya` |
| `smolvlm` | `HuggingFaceTB/SmolVLM2-2.2B-Instruct` |

| Dataset | Role | Photo pairs |
|---|---|---:|
| RORD | Main evaluation | 173 |
| Something’s Missing Here (Remove360 subset) | Held-out evaluation | 24 |
| SceneDiff | Exploratory Qwen evaluation | 5 |

The English and Bangla conditions use the same photographs and object descriptions. Dataset sources and preparation are documented in [`data/README.md`](data/README.md).

## Reproduction

### 1. Install

```bash
git clone https://github.com/sabbir5622r/visual-rule-grounding.git
cd visual-rule-grounding
python -m venv .venv
source .venv/bin/activate
python -m pip install -e .
```

### 2. Prepare the datasets

Obtain the validation archive and original review CSV as described in the [data guide](data/README.md).

```bash
python data/prepare_rord.py --source-zip data/raw/rord-validation.zip --review data/review/rord-audits-01-to-15-reviewed.csv
python -m visual_rules validate --data data/processed/rord-main-v1/data
```

### 3. Run a smoke test

```bash
python -m visual_rules run --backend oracle --data data/processed/rord-main-v1/data --output runs/oracle-smoke --take 1 --methods direct execute
```

### 4. Run the full matrix

```bash
python -m pip install -r requirements.txt
python experiments/run_rord.py --backend qwen --state data/processed/rord-main-v1
```

See [`experiments/README.md`](experiments/README.md) for the other backends and their requirements. Evaluations save checkpoints and export one result archive per backend.

### 5. Reproduce tables and figures

Place the four `rord-main-v1-<backend>-results.zip` files, or the combined `rord results.zip`, in `results/`. To include the secondary sets, add the four `visual-rule-photo-heldout-<backend>-results.zip` files and `scenediff-replication-v2-qwen-results.zip`.

```bash
python -m pip install -r requirements-analysis.txt
python analysis/analyze_results.py
python analysis/make_figures.py
```

The scripts write to `results/paper_analysis/`. Figure generation requires Times New Roman. Use `--font-dir` if Matplotlib cannot find it.

### 6. Audit rule generation

Use the Qwen and Gemma result archives from step 5. The first command checks Qwen's Bangla parsing failures and both models' thresholds. The second replays Gemma's saved predictions with shortened final thresholds as a sensitivity check.

```bash
python analysis/audit_rules.py
python experiments/gemma_decoder_audit.py replay
```

With access to the Gemma checkpoint, inspect token prefixes or rerun the decoder with alternative stop tokens. The GPU run uses the same two-GPU setup as the original Gemma evaluation.

```bash
python experiments/gemma_decoder_audit.py tokens
python experiments/gemma_decoder_audit.py gpu
```

Outputs are saved in `results/paper_analysis/rule_audit/`.

## Repository structure

```text
visual-rule-grounding/
├── analysis/                 # tables, statistics, and figures
├── assets/                   # README figure
├── data/                     # dataset preparation and documentation
├── experiments/              # experiment orchestration
├── visual_rules/             # prompts, model loading, and rule execution
├── record_run.py             # run logging
├── pyproject.toml
├── requirements.txt
├── requirements-centurio.txt
└── requirements-analysis.txt
```

Datasets, model weights, raw predictions, and generated outputs are excluded from Git. The original review files are required for an exact rebuild.

## 📚 Citation

If you use this repository or its experimental framework, please consider citing the associated study:

```bibtex
@misc{hossen2026visualrules,
  title = {Can Vision-Language Models Apply Written Rules to Visual Evidence?},
  author = {Hossen, Md. Sabbir},
  year = {2026},
  howpublished = {Research code repository},
  url = {https://github.com/sabbir5622r/visual-rule-grounding}
}
```

---

<div align="center">

**Built with love ❤️ for reproducible research on multilingual vision-language models.**

*If this repository supports your research, consider giving it a ⭐ and citing the paper.*

**❤️ Md. Sabbir Hossen ❤️**

</div>
