# Run the RORD evaluation

Prepare the RORD state directory using the [data guide](../data/README.md). Run these commands from the repository root.

## CPU smoke test

```bash
python -m visual_rules run --backend oracle --data data/processed/rord-main-v1/data --output runs/oracle-smoke --take 1 --methods direct execute
```

The oracle uses verified counts and rules to check the evaluation pipeline.

## Model runs

Install a CUDA-enabled build of PyTorch and a matching torchvision. Gemma requires two CUDA devices in the current FP32 configuration and access to the checkpoint through Hugging Face. Set `HF_TOKEN` locally if needed.

```bash
python -m pip install -r requirements.txt
python experiments/run_rord.py --backend qwen --state data/processed/rord-main-v1
python experiments/run_rord.py --backend gemma --state data/processed/rord-main-v1
python experiments/run_rord.py --backend smolvlm --state data/processed/rord-main-v1
```

Use a separate environment for Centurio:

```bash
python -m pip install -r requirements-centurio.txt
python experiments/run_rord.py --backend centurio --state data/processed/rord-main-v1
```

Rerun the same command with the same state directory, code revision, and dependencies to resume. The runner saves `rord-main-v1-<backend>-results.zip` next to the state directory. Use these archives with the [analysis commands](../README.md#4-reproduce-tables-and-figures).
