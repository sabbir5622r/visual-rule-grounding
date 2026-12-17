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
| Gemma | English | 1.7 | 52.6 | **53.2** |
| Gemma | Bangla | 2.3 | **35.3** | **35.3** |
| Centurio Aya | English | 10.4 | **45.1** | **45.1** |
| Centurio Aya | Bangla | 1.7 | **10.4** | **10.4** |
| SmolVLM2 | English | 0.0 | 0.0 | 0.0 |
| SmolVLM2 | Bangla | 0.0 | 0.0 | 0.0 |

Values are the percentage of RORD pairs with all four decisions correct. On Bangla rules, grammar constraints raised Qwen's rule parseability from 0.6% to 100% and improved its all-four accuracy. Gemma's two execution methods tied at 35.3% in Bangla. Changing the permitted stop tokens affected 55 of Gemma's 86 rules and none of the other models' rules.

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

<a id="4-reproduce-tables-and-figures"></a>

### 2. Reproduce tables and figures

The saved responses and review records in `data/paper_inputs.zip` support offline analysis without a GPU.

```bash
python -m pip install -r requirements-analysis.txt
python analysis/analyze_results.py
python analysis/make_figures.py
```

Outputs are in `results/paper_analysis/`. Figures 4 and 7 use `06_paired_method_effects.pdf` and `11_decision_change_consistency.pdf`. Photo galleries require the image-bearing run archives in `results/`.

### 3. Check rule generation

```bash
python analysis/audit_rules.py
python experiments/gemma_decoder_audit.py replay --backend gemma
```

Use any backend above. Replace `replay` with `tokens` to inspect the tokenizer or `gpu` to regenerate the controls. For the original scores, run `python analysis/analyze_results.py --tokenizer-only --output results/original`.

### 4. Run inference

Follow the [data guide](data/README.md) and [model setup](experiments/README.md). The decoder accepts tokenizer and model stop tokens by default. Use `--stop-policy tokenizer` in a fresh state for the original policy.

```bash
python experiments/run_rord.py --backend qwen --state data/processed/rord-main-v1
```

After running all four RORD models, use `python analysis/analyze_results.py --results data/processed --output results/rerun` to score the exported archives.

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
