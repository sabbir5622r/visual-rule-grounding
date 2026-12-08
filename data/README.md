# 📚 Dataset Access and Preparation

| Study set | Upstream source | Reproduction input |
|---|---|---|
| RORD | [Original RORD project](https://github.com/IIDA-AILab/RORD), [BMVC paper](https://pdf-files.bmvc2022.org/0542.pdf) | The 960 × 540 validation archive and the frozen review CSV |
| Something’s Missing Here | [Dataset repository used in the study](https://huggingface.co/datasets/Shay85Gil/somethings_missing_here/tree/93ba2423b240233504aa3310ce3a573f71fa1a17) | Remove360-based images at revision `93ba2423b240233504aa3310ce3a573f71fa1a17` and the frozen held-out pair manifest |
| SceneDiff | [Dataset card](https://huggingface.co/datasets/yuqun/SceneDiff/tree/d9e2115fae13daf219ed547bfb072a875aae4d7c), [project](https://yuqunw.github.io/SceneDiff/) | Source captures at revision `d9e2115fae13daf219ed547bfb072a875aae4d7c` and the exact reviewed frame pairs |

Obtain the data from the upstream providers under their applicable terms. A code license in an upstream repository may have a different scope from its dataset terms. The repository MIT license covers this project’s code and documentation. Keep source media, benchmark inputs, and result archives containing source images in local storage.

## RORD

### Local files

```text
data/
├── raw/
│   └── rord-validation.zip
├── review/
│   └── rord-audits-01-to-15-reviewed.csv
└── processed/
    └── rord-main-v1/
        ├── data/
        │   ├── examples.jsonl
        │   ├── images/
        │   └── manifest.json
        └── provenance/
            └── sources.json
```

Use the [low-resolution validation ZIP referenced in the study](https://drive.google.com/file/d/1zTkGd6oDNxU7E7XUSl7x2GJDj06l__pY/view) and save it locally as `rord-validation.zip`. The build reads the exact archive member paths from the review CSV and checks every accepted JPEG against its recorded SHA-256.

The frozen review CSV lists the candidate and frame IDs, source members, image hashes, approval decisions, recording group labels, object descriptions, and counts. Keep the original CSV bytes. Its SHA-256 is:

```text
b044717d0ac628fd21163b3c5b883e61a64ffec42ec154964e4086055e23a27c
```

Use the repository’s [Issues page](https://github.com/sabbir5622r/visual-rule-grounding/issues) to contact the maintainer about access to the frozen review metadata and the held-out manifests. An upstream archive alone is insufficient to recover the exact audited selections. For the author’s own run, the frozen artifacts are stored locally with the study records.

### Image selection

The audit covered 343 RORD clip IDs. For each clip, we took the middle frame from the ordered list of frames shared by the original and the released reference. We interleaved the indoor/outdoor code groups in a shuffled order using seed 417 and reviewed 15 batches. A pair needed one countable category that changed and a second category whose count stayed fixed. We excluded repeated recording groups, visually likely repeat venues, ambiguous counts, and conspicuous editing artifacts.

The audit retained 173 pairs and 346 images. It used assistant-led visual review of contact sheets and targeted image crops. There was one review pass without an independent agreement estimate. The RORD references blend photographed backgrounds into the original frames. We therefore report RORD as an edited-reference robustness evaluation.

### Build and validate

```powershell
python data/prepare_rord.py --source-zip data/raw/rord-validation.zip --review data/review/rord-audits-01-to-15-reviewed.csv
python -m visual_rules validate --data data/processed/rord-main-v1/data
```

If you retained the original audit packets, use the following equivalent local route. The directory must contain `rord-audit-01.zip` through `rord-audit-15.zip`. You can keep batches 9–15 inside the original `9-15.zip`.

```powershell
python data/prepare_rord.py --audit-packets data/raw/rord-audits --review data/review/rord-audits-01-to-15-reviewed.csv
```

The two preparation commands write to the same default destination. Use either command, or use `--output` to give a second rebuild a fresh destination. The expected manifest SHA-256 is `88c3ca953d50ed1ac3289106fe682e9f237dc1f122a8d82162d4ec097340e036`.

## Held-out photos and SceneDiff

The held-out set contains 24 pairs across six capture environments. The exploratory SceneDiff set contains five verified pairs. For the historical experiments and exact assembly steps, follow the corresponding notebook instructions in [`experiments/README.md`](../experiments/README.md). The frozen source manifests and verified images are needed to reconstruct the exact subsets. Check the manifest SHA-256 before running inference.

| Dataset | Manifest SHA-256 |
|---|---|
| Held-out photos | `561ee32410ae577caf2c592c7fecc9bf961b0cc72c2d8c04a52c40194f07ecd6` |
| SceneDiff | `6c273bb740b924724104183c293f40fde4625c3334d0fcbfad296107d19275a9` |

The earlier DeTaken and chart/table runs were development pilots.
