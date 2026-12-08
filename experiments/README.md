# 🧪 Experiment Reproduction

## RORD model setup

| Backend | Requirements | GPU configuration |
|---|---|---|
| `qwen` | `requirements.txt` | One Tesla T4, FP16 |
| `gemma` | `requirements.txt` | Two Tesla T4s, FP32 |
| `centurio` | `requirements-centurio.txt` in a separate environment | One Tesla T4, NF4 language weights with FP16 compute |
| `smolvlm` | `requirements.txt` | One Tesla T4, FP16 |

Install a CUDA-enabled build of PyTorch and matching torchvision. The original runs used PyTorch 2.11.0 and torchvision 0.26.0 with CUDA 13.0. The standard historical environment used Transformers 4.57.6, tokenizers 0.22.2 and Accelerate 1.12.0. The Centurio requirements pin its historical runtime. The archive logs retain the exact package versions. Use a Hugging Face account with Gemma access and supply its token locally, for example through the `HF_TOKEN` secret.

### Run from the repository root

Use a fresh study state for a reproduction against a different code revision. A state directory contains `data/` and `provenance/`, including `provenance/sources.json`, as produced by the RORD builder.

```bash
python -m pip install -r requirements.txt
CUDA_VISIBLE_DEVICES=0 python experiments/run_rord.py --backend qwen --state data/processed/rord-main-v1
CUDA_VISIBLE_DEVICES=0 python experiments/run_rord.py --backend smolvlm --state data/processed/rord-main-v1
CUDA_VISIBLE_DEVICES=0,1 python experiments/run_rord.py --backend gemma --state data/processed/rord-main-v1
```

In the separate Centurio environment:

```bash
python -m pip install -r requirements-centurio.txt
CUDA_VISIBLE_DEVICES=0 python experiments/run_rord.py --backend centurio --state data/processed/rord-main-v1
```

Run each model separately. Kaggle users can run the same commands in a GPU notebook after cloning the repository, pointing `--state` at a writable copy under `/kaggle/working`. Add `--compute-provider kaggle --usd-cost 0` for a free Kaggle run. The runner records the actual Git revision and software settings and writes `rord-main-v1-<backend>-results.zip` next to the state folder. Put the ZIP in `results/` for local analysis. The archive includes the prepared images, so keep it within the access allowed by the sources.

To resume, rerun the same command with the same state, code revision, and model environment. In a new session, restore the locally saved checkpoint archive first. Intermediate baseline blocks are checkpointed. Constrained execution reuses the saved visual counts. GPU-hours are summed over timed stages using the number of active GPUs.

## Historical notebooks

The archived RORD runs used repository commit `f01409558588939f520f0be3f8ccb00a198a7e27` with the notebook’s separate evaluation engine. The standalone runner is adapted from that engine and records its own code hash. Use the original notebook and runtime to replay the historical configuration.

| Evaluation | Original notebook |
|---|---|
| RORD, four models | `visual-rule-rord-main.ipynb` |
| Held-out photos, Qwen and Gemma | `visual-rule-photo-heldout.ipynb` |
| Held-out photos, Centurio and SmolVLM2 | `visual-rule-photo-centurio-smolvlm.ipynb` |
| SceneDiff, Qwen | `visual-rule-scenediff.ipynb` |

Ask the maintainer for the archived notebooks and the matching frozen manifests. For the held-out evaluation, reproduce the original Qwen data preparation first and carry the same sealed dataset into the other three model runs. For SceneDiff, use the frozen verified subset and original frame files. [Dataset access and provenance](../data/README.md).
