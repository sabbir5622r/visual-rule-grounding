# Datasets

| Dataset | Source | Study input required |
|---|---|---|
| RORD | [Project](https://github.com/IIDA-AILab/RORD), [960 × 540 validation ZIP](https://drive.google.com/file/d/1zTkGd6oDNxU7E7XUSl7x2GJDj06l__pY/view) | Original review CSV |
| Something’s Missing Here | [Remove360-based dataset revision](https://huggingface.co/datasets/Shay85Gil/somethings_missing_here/tree/93ba2423b240233504aa3310ce3a573f71fa1a17) | Reviewed photo-pair manifest |
| SceneDiff | [Dataset revision](https://huggingface.co/datasets/yuqun/SceneDiff/tree/d9e2115fae13daf219ed547bfb072a875aae4d7c) | Reviewed frame pairs |

The review records and selections are included in `data/paper_inputs.zip`. Download the photographs and videos from the sources above.

## RORD

Save the validation ZIP as `data/raw/rord-validation.zip`. From the repository root run

```bash
python -m zipfile -e data/paper_inputs.zip data/review
python data/prepare_rord.py --source-zip data/raw/rord-validation.zip --review data/review/rord/rord-audits-01-to-15-reviewed.csv
python -m visual_rules validate --data data/processed/rord-main-v1/data
```

## Held-out photographs and SceneDiff

Use the pinned revisions above. Point the first command at the directory containing `test/Remove360_based/` and the second at the directory containing the extracted `scenediff_benchmark/`. Video extraction requires FFmpeg.

```bash
python data/prepare_secondary.py heldout data/raw/somethings_missing_here
python data/prepare_secondary.py scenediff data/raw/scenediff
```

The builder also accepts images arranged as listed in each `pairs.jsonl`. It checks the resulting manifest against the study copy. Use `data/processed/visual-rule-photo-heldout` or `data/processed/scenediff-replication-v2` as the inference state. Only Qwen was evaluated on SceneDiff.
