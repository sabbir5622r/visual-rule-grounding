<div align="center">

# 🖼️ Visual Rule Grounding

### Can Vision-Language Models Apply Written Rules to Visual Evidence?

**Evaluating how four vision-language models apply English and Bangla rules to paired photographs.**

[![Python](https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.x-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![Transformers](https://img.shields.io/badge/HuggingFace-Transformers-FFD21E)](https://huggingface.co/docs/transformers/)
[![License](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

</div>

<p align="center">
  <img src="assets/rord_pair_accuracy.png" alt="RORD all-four accuracy by model, rule language, and method" width="95%">
</p>

---

## 📖 Overview

This project studies whether vision-language models can read visual evidence and apply a written rule. The benchmark crosses two image states with two rules in English and Bangla. The same object descriptions are used in both language conditions.

We compare direct answering with free-form and grammar-constrained rule execution. The two execution methods share the same extracted counts. This lets us examine how formal rule parsing affects decisions while holding visual evidence extraction fixed.

## 📚 Datasets

| Source | Pairs | Images | Examples | Role |
|---|---:|---:|---:|---|
| RORD validation subset | 173 | 346 | 1,384 | Larger robustness evaluation using blended references |
| Something’s Missing Here, Remove360-based subset | 24 | 48 | 192 | Held-out photo evaluation across six capture environments |
| SceneDiff | 5 | 10 | 40 | Exploratory Qwen evaluation |

Each pair yields four conditions per rule language. We report individual decision accuracy and the percentage of pairs for which a model gets **all four decisions correct** in a given language. The earlier DeTaken and chart/table pilots informed development.

Dataset provenance, access instructions, and the RORD preparation procedure are documented in [`data/README.md`](data/README.md).

## 🤖 Models

| Backend | Checkpoint | Inference setting |
|---|---|---|
| `qwen` | [Qwen2.5-VL-3B-Instruct](https://huggingface.co/Qwen/Qwen2.5-VL-3B-Instruct) | FP16, one T4, 512 visual tokens |
| `gemma` | [Gemma 3 4B IT](https://huggingface.co/google/gemma-3-4b-it) | FP32, two T4s, 256 visual tokens |
| `centurio` | [Centurio Aya](https://huggingface.co/WueNLP/centurio_aya) | 4-bit NF4 language weights, FP16 compute, one T4 |
| `smolvlm` | [SmolVLM2-2.2B-Instruct](https://huggingface.co/HuggingFaceTB/SmolVLM2-2.2B-Instruct) | FP16, one T4, 634 px resize with image splitting disabled |

The loaders in [`visual_rules/models.py`](visual_rules/models.py) pin each checkpoint revision. Review each model card and its terms before downloading. Gemma requires access to the checkpoint through your Hugging Face account.

## 📊 Main Results

Percentage of RORD pairs with all four decisions correct.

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

For Qwen on Bangla rules, grammar constraints raised rule parseability from 0.6% to 100% using identical extracted counts. Gemma achieved its highest all-four accuracy with free-form execution in both languages. These patterns also appeared in the earlier held-out photo evaluation.

The four RORD evaluations logged **6.14 GPU-hours** on Kaggle’s free Tesla T4 tier. This total covers timed evaluation stages. Run archives record precision, software and checkpoint revisions, wall time, peak GPU memory, and model-call counts.

---

## 🚀 Reproduction

### 1. Clone and set up the project

```powershell
git clone https://github.com/sabbir5622r/visual-rule-grounding.git
cd visual-rule-grounding
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -e .
```

### 2. Prepare and verify the study data

Follow [`data/README.md`](data/README.md) to obtain the source archives and frozen review inputs locally. With the RORD validation archive and review CSV in place, run:

```powershell
python data/prepare_rord.py --source-zip data/raw/rord-validation.zip --review data/review/rord-audits-01-to-15-reviewed.csv
python -m visual_rules validate --data data/processed/rord-main-v1/data
```

The validator should report 1,384 examples and this dataset fingerprint:

```text
88c3ca953d50ed1ac3289106fe682e9f237dc1f122a8d82162d4ec097340e036
```

### 3. Run a CPU smoke test

```powershell
python -m visual_rules run --backend oracle --data data/processed/rord-main-v1/data --output runs/oracle-smoke --take 1 --methods direct execute
```

The oracle uses the verified rule and counts to check the scoring pipeline.

### 4. Run the full evaluation

Install the dependencies in a CUDA-enabled environment with PyTorch and torchvision available. The archived Kaggle runs used Python 3.13.16 and PyTorch 2.11.0 with CUDA 13.0. Use [the experiment guide](experiments/README.md) for per-model environments, Kaggle settings, checkpoint recovery, and the secondary evaluation notebooks.

For Qwen on a single GPU:

```bash
python -m pip install -r requirements.txt
python experiments/run_rord.py --backend qwen --state data/processed/rord-main-v1
```

The full runner scores English and Bangla rules with all three methods, checkpoints predictions, and exports a result ZIP alongside the state directory. The historical notebook, revisions, and hardware settings are listed in the experiment guide.

### 5. Reproduce tables and figures on CPU

Place the result archives in the local `results/` directory. Use the single `rord results.zip` bundle or the four individual `rord-main-v1-<backend>-results.zip` archives. Add the four `visual-rule-photo-heldout-<backend>-results.zip` archives for the held-out comparison and `scenediff-replication-v2-qwen-results.zip` for the exploratory comparison.

```powershell
python -m pip install -r requirements-analysis.txt
python analysis/analyze_results.py
python analysis/make_figures.py
```

Tables and figures are saved under `results/paper_analysis/`. The full set produces eight CSV tables and 16 figures in PDF and 300-DPI PNG. The statistical analysis uses paired bootstrap resampling over capture environments. The figures use Times New Roman. If the font is installed on Windows and Matplotlib cannot locate it, append `--font-dir "C:\Windows\Fonts"` to the figure command.

---

## 📁 Repository Structure

```text
visual-rule-grounding/
├── analysis/
│   ├── analyze_results.py
│   ├── dataset_figures.py
│   └── make_figures.py
├── assets/
│   └── rord_pair_accuracy.png
├── data/
│   ├── README.md
│   └── prepare_rord.py
├── experiments/
│   ├── README.md
│   └── run_rord.py
├── visual_rules/
├── record_run.py
├── pyproject.toml
├── requirements.txt
├── requirements-centurio.txt
├── requirements-analysis.txt
└── LICENSE
```

The repository provides code and documentation. Keep datasets, frozen result archives, model weights, caches, and generated figures in local directories. Each third-party dataset and model remains subject to its source terms.

## 📚 Citation

If you use the evaluation protocol or code, cite the study repository:

```bibtex
@misc{hossen2026visualrules,
  title        = {Can Vision-Language Models Apply Written Rules to Visual Evidence?},
  author       = {Hossen, Md. Sabbir},
  year         = {2026},
  howpublished = {Research code repository},
  url          = {https://github.com/sabbir5622r/visual-rule-grounding}
}
```

See [LICENSE](LICENSE) for the repository code and documentation.

---

<div align="center">

**Built with love ❤️ for reproducible research on multilingual vision-language models.**

**Md. Sabbir Hossen**

</div>
