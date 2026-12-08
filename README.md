# Visual Rule Grounding

Can vision-language models apply written rules to visual evidence?

![RORD pair accuracy by model and rule language](assets/rord_pair_accuracy.png)

## Overview

We evaluate four vision-language models on written rules in English and Bangla. Each photo pair is crossed with two rules, giving four decisions per language. We report decision accuracy and the share of pairs where all four decisions are correct.

## Key findings

On RORD with Bangla rules, grammar-constrained execution increased Qwen's all-four accuracy from 0.0% to 30.1% and reduced Gemma's from 35.3% to 9.2%. Free-form and constrained execution used the same predicted object counts.

## Experimental design

| Dataset | Photo pairs | Use |
|---|---:|---|
| RORD | 173 | Main evaluation |
| Something’s Missing Here (Remove360 subset) | 24 | Held-out evaluation |
| SceneDiff | 5 | Exploratory Qwen evaluation |

| Backend | Model |
|---|---|
| `qwen` | `Qwen/Qwen2.5-VL-3B-Instruct` |
| `gemma` | `google/gemma-3-4b-it` |
| `centurio` | `WueNLP/centurio_aya` |
| `smolvlm` | `HuggingFaceTB/SmolVLM2-2.2B-Instruct` |

We compare direct answering, free-form rule execution, and grammar-constrained rule execution.

## Reproduction

### 1. Install

Use Python 3.11 or later.

```bash
git clone https://github.com/sabbir5622r/visual-rule-grounding.git
cd visual-rule-grounding
python -m pip install -e .
```

### 2. Prepare the data

Follow [the data guide](data/README.md) to obtain the source images and the review files used in the study. The original review files are required for an exact rebuild.

### 3. Run the evaluation

The [experiment guide](experiments/README.md) covers the CPU smoke test, dependencies, and commands for all four models.

### 4. Reproduce tables and figures

Place the four `rord-main-v1-<backend>-results.zip` files, or the combined `rord results.zip`, in `results/`. For the secondary evaluations, add the four `visual-rule-photo-heldout-<backend>-results.zip` files and `scenediff-replication-v2-qwen-results.zip`.

```bash
python -m pip install -r requirements-analysis.txt
python analysis/analyze_results.py
python analysis/make_figures.py
```

Output goes to `results/paper_analysis/`. Figure generation requires Times New Roman. Use `--font-dir` if Matplotlib cannot find it.

## Repository structure

| Path | Contents |
|---|---|
| `data/` | Dataset preparation |
| `experiments/` | RORD evaluation |
| `visual_rules/` | Prompts, model loading, and rule execution |
| `analysis/` | Tables and figures |

## Citation

```bibtex
@misc{hossen2026visualrules,
  title = {Can Vision-Language Models Apply Written Rules to Visual Evidence?},
  author = {Hossen, Md. Sabbir},
  year = {2026},
  howpublished = {Research code repository},
  url = {https://github.com/sabbir5622r/visual-rule-grounding}
}
```
