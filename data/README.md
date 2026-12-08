# Datasets

| Dataset | Source | Study input required |
|---|---|---|
| RORD | [Project](https://github.com/IIDA-AILab/RORD), [960 × 540 validation ZIP](https://drive.google.com/file/d/1zTkGd6oDNxU7E7XUSl7x2GJDj06l__pY/view) | Original review CSV |
| Something’s Missing Here | [Remove360-based dataset revision](https://huggingface.co/datasets/Shay85Gil/somethings_missing_here/tree/93ba2423b240233504aa3310ce3a573f71fa1a17) | Reviewed photo-pair manifest |
| SceneDiff | [Dataset revision](https://huggingface.co/datasets/yuqun/SceneDiff/tree/d9e2115fae13daf219ed547bfb072a875aae4d7c) | Reviewed frame pairs |

Use the upstream sources for the images. [Contact the maintainer](https://github.com/sabbir5622r/visual-rule-grounding/issues) for the original review CSV and pair selections.

## Prepare RORD

Save the validation archive as `data/raw/rord-validation.zip` and the original review CSV as `data/review/rord-audits-01-to-15-reviewed.csv`. Keep both files as downloaded. The builder checks their contents against the study inputs.

From the repository root:

```bash
python data/prepare_rord.py --source-zip data/raw/rord-validation.zip --review data/review/rord-audits-01-to-15-reviewed.csv
python -m visual_rules validate --data data/processed/rord-main-v1/data
```

The build produces 173 photo pairs and 1,384 examples. If you have the original audit packets, use `--audit-packets data/raw/rord-audits` in place of `--source-zip`.
