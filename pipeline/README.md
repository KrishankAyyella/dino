# Kaziranga Mammal ID — pipeline

Frozen **DINOv2** features + a light classifier head, behind a **MegaDetector**
detection stage. Runs on a MacBook Air M1; no GPU required.

```
01_download_inaturalist.py   labelled images per species (deduplicated)
02_run_megadetector.py       detect + crop animals, drop blank frames
03_train_dino_probe.py       simple baseline trainer (kept for comparison)
06_download_lila.py          REAL camera-trap images from LILA BC
07_augment_night.py          simulate infrared night frames
08_train_advanced.py         ★ full trainer: TTA, head search, calibration, open-set
09_batch_predict.py          folder -> CSV, multi-animal, review flags
04_predict.py                single-image CLI
05_eval_on_dataset.py        evaluate on external data, report domain gap
report_metrics.py            metrics_*.json -> markdown tables
heads.py / md_compat.py      shared components
species.yaml                 the roster (tier 1 / 2 / 3)
```

## Setup

```bash
cd pipeline
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
pip install megadetector          # for the detection stage
```

Apple Silicon: use the default PyPI torch wheels (MPS support). Do **not** use
the CUDA index URLs from the old `requirements-mac.txt`.

## Recommended run order

```bash
# 1. data — 31 species across tiers 1 and 2
python 01_download_inaturalist.py --tier 1,2 --per-class 400 --skip-existing

# 2. detect + crop (this is what makes it work on messy frames)
python 02_run_megadetector.py --in ../data/inat_raw --out ../data/crops

# 3. simulated night frames — check realism first
python 07_augment_night.py --in ../data/crops --preview night_preview.png
python 07_augment_night.py --in ../data/crops --out ../data/crops_night

# 4. REAL camera-trap images (first run downloads a ~1 GB index, once)
python 06_download_lila.py --per-class 120

# 5. train the full model
python 08_train_advanced.py --data ../data/crops \
    --extra-data ../data/crops_night ../data/lila_real \
    --aug-views 2 --tta --head all

# 6. the number that matters: accuracy on REAL trap frames
python 05_eval_on_dataset.py \
    --model models_advanced/probe_dinov2_vits14.joblib \
    --data ../data/lila_real --detect --reference-f1 0.951

# 7. results tables
python report_metrics.py --models-dir models_advanced
```

Then the web app:

```bash
cd ../webapp && python server.py      # http://127.0.0.1:8000
```

## Why the design looks like this

**Frozen backbone.** DINOv2 is used for inference only; a small head is the
only thing trained (~5,400 parameters vs ~21M). A linear model on frozen
features cannot memorise 5,000 images, which is what caused the earlier
EfficientNet attempts to overfit. It also means no GPU is needed and features
can be cached, so retraining takes seconds.

**Detect, then classify.** Cropping to the animal stops the classifier reading
the *background* instead of the animal — the documented "Terra Incognita"
failure mode where models memorise camera-site backgrounds and collapse at new
locations. Measured effect: +1.8 macro-F1 overall, concentrated almost entirely
on the confusable brown ungulates.

**Calibration.** Raw scores are overconfident, so a "0.55 confidence gate" would
be meaningless. Temperature scaling makes the number honest without changing
any prediction.

**Open-set detection.** A softmax score is normalised across *known* classes, so
an unfamiliar animal can still look confident. Mahalanobis distance in feature
space catches species outside the roster — the difference between "unknown" and
confidently logging a pangolin as a wild boar.

## Model outputs

| Directory | Contents |
|---|---|
| `models/` | baseline, full images |
| `models_crops/` | baseline, detector crops |
| `models_advanced/` | ★ calibrated + open-set, used by the web app |

Each holds `probe_*.joblib`, `metrics_*.json`, `confusion_*.png`, and
`RESULTS.md`. The web app picks the best available automatically.

## Known environment issues (already handled)

`md_compat.py` transparently fixes three incompatibilities between
MegaDetector 5.0.4 and modern Python stacks:

- **package layout** — v5 installs top-level (`detection.*`), v6 uses
  `megadetector.*`; both are tried.
- **`pkg_resources` removed in setuptools ≥ 81** — yolov5 still imports it, so a
  minimal shim is installed (no downgrade needed).
- **`torch.load(weights_only=True)` default since PyTorch 2.6** — blocks the
  MDv5a checkpoint; relaxed only for that one load, then restored.

## Notes

- Splits are **stratified random**. Once real data with camera-station metadata
  arrives, switch to **location-disjoint** splits — training on some stations
  and testing on others is the only honest measure of field readiness.
- Reported scores are on human-composed photographs. **Field accuracy will be
  lower.** Step 6 above is how you find out by how much.

## Field-deployment options (added after experiments/; see experiments/LOG.md and PLAN.md)

```bash
# clean probe (no leakage) is the default for the web app: pipeline/models_clean/
python 09_batch_predict.py --model models_clean/probe_dinov2_vits14.joblib --in /path/to/SD_dump --out results.csv \
    --sequence-gap 60 \              # average over bursts (+7.7 pt on field frames)
    --records site_species.csv \     # per-camera species list: >= 0.9 confidence in >= 2 sequences
    --species-list park_checklist.txt --adapt-unlabelled     # optional label-free site adaptation
```
Statuses: `ok`, `higher_taxon` (genus/family/order answer), `review`, `unknown`, `unidentifiable`, `empty`, `human`, `vehicle`.
`policy.py` holds the logic (unit-tested in `../tests`); DINOv2 code is vendored in `vendor/dinov2` so nothing needs github.com.
Tests: `pytest -q tests` (the end-to-end tests need `models_clean/probe_dinov2_vits14.joblib`; they skip otherwise).
Versions used for all experiments: `requirements.lock`.
