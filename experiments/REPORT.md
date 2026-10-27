# Technical report — Dino: trust at a new site and abstention (Kaziranga species identifier)

Companion to `paper/paper.md` (research paper) and `experiments/SUMMARY.md` (results table). `LOG.md` holds the exact commands, runtimes and problems for every run.
Repository: `devilhunter695/dino`, branch `main` (also `claude/dino-paper-setup-experiments-2ccnr0`).

## 1. Purpose and scope

Turn the "Dino" project (MegaDetector crops → frozen DINOv2 ViT-S/14 → small trainable head, Kaziranga roster of 32 mammals) into evidence for the thesis *"Can the classifier be trusted at a new site, and does it know when it doesn't know?"*. Eight planned experiments plus a leakage audit and a day/night extra were completed on a CPU-only cloud container. No Kaziranga camera-trap images or station metadata were available; real LILA BC camera-trap data (SWG and WCS Camera Traps, Asian sites) is used as the field proxy.

## 2. Environment and data pipeline

| Item | Value |
|---|---|
| Machine | 4 vCPU Xeon 2.1 GHz, 15 GB RAM, **no GPU**, ~31 GB writable disk |
| Software | Python 3.13 venv, torch 2.14 (CPU), scikit-learn 1.9, megadetector 10.0.28; separate venv for SpeciesNet / Ultralytics (AGPL) |
| Workarounds | torch.hub blocked by the egress proxy → DINOv2 repo cloned into the hub cache and the venv's `torch/hub.py` patched (environment only) |
| iNaturalist | `01_download_inaturalist.py`, 32 species (tiers 1–2), 11,829 images (short classes: hog badger 106, large civet 166, fishing cat 199, barking deer 274, binturong 284) |
| Crops | `02_run_megadetector.py` (MDv5a, 640 px for ≤ 500 px photos), 10,772 crops; script gained `--image-size`, `--save-detections`, resume |
| LILA | `06_download_lila.py` (reference recipe only), plus `00_build_lila_eval.py` (3,325 crops / 18 species / 1,340 cameras), `00b` (975 unknown-taxon crops), `00c` (12,985-crop pool, 6 species), `00d` (764 empty frames), `00e` (camera-dense set, 2,598 crops, 10 species, 161 cameras) |
| Features | DINOv2 CLS features cached once (`data/feature_cache`, `data/feats`); every head trained on cached features |
| Seeds | 42 (split, head); experiments use seeds 0–4 where repeated (stated in `LOG.md`) |

Git hygiene: only scripts, logs, JSON, PNG and markdown are tracked; data, crops, weights and caches stay in git-ignored `data/` (two ~2 MB trained heads were committed by mistake and untracked in the following commit).

## 3. Experiments, methods and findings

### 3.0 Baseline reproduction and leakage audit (`exp00`)
* Reference `metrics_dinov2_vits14.json`: 92.34% / 0.9214. Reproduced with the same command: **93.87% / 0.9386** (n_test 1,616; MLP(256) selected; T = 1.5; ECE 0.026 → 0.011).
* Clean recipe (`--head mlp`, no extra data): **92.76% / 0.9276**.
* Audit: `07_augment_night.py` produces an infrared twin of *every* crop and `08` merges the folder into training, so test crops have twins in training. Macro-F1: clean 0.9277, + twins of train crops only 0.9255, + twins of all crops 0.9437, + `lila_real` 0.9432. The leak is worth ≈ +1.8 points.
* Consequence: the reference model must not be scored on LILA (its training included LILA frames).

### 3.1 External field accuracy (`exp01`, `exp01b`)
`05_eval_on_dataset.py` run unmodified on the LILA crops with the clean probe: accuracy **72.6%** (CI 70.6–74.7 by camera), macro-F1 over classes with ≥ 20 crops **0.730** (0.696–0.749), all-present-class macro-F1 0.617; −20 points vs in-domain. The stale `pipeline/models/eval_external/eval.json` was ignored. Weakest: small civet F1 0.36 (absorbs palm/large civet and leopard cat), wild boar recall 0.45, palm civet recall 0.50; strongest: tiger 0.95, leopard 0.90. Day 75.0% vs night 70.1%.

### 3.2 Split design (`exp02`)
Five seeds × random / sequence-disjoint / camera-disjoint 60/20/20 splits of the same frames (stratified, StratifiedGroupKFold), heads: LILA-only, iNat + LILA-train, iNat-only. Dense set macro-F1 (LILA-only): 0.900 / 0.834 / 0.829. Sparse set: 0.872 / 0.875 / 0.853. The repo's own `08 --groups-csv` was run as a cross-check (it crashes when a class is absent from a group split — documented, not patched).

### 3.3 Background-only control (`exp03`)
Animal boxes painted with the ImageNet mean; same frozen backbone and head. iNat 38.2% (chance 3.1%); LILA 47.7 / 40.7 / 36.6% by split (chance 7.1%). Box-geometry-only gradient boosting: 15.5% (iNat), 34–36% (LILA) — the mask itself leaks size.

### 3.4 Open-set and calibration (`exp04`)
Unknowns: 975 crops of 50 non-roster SWG taxa (479 birds, 356 mammals of roster families, 140 other mammals). AUROC (LILA known vs unknown): kNN 0.816, energy 0.789, Mahalanobis 0.788, MSP 0.751; FPR@95TPR 0.68 / 0.83 / 0.82 / 0.85. Birds easy, mammals hard. Calibration: ECE 0.151 on LILA at T = 1, 0.067 with the iNat temperature, 0.031 with T re-fitted on other cameras.

### 3.5 Taxonomy-aware abstention (`exp05`)
Tree from `species.yaml` (genus) and the iNaturalist taxa API (family, order). Policies: flat threshold, conformal LAC set + LCA fallback, conformal tree-mass. α = 0.10 with calibration on other LILA cameras (40 camera splits): LAC+LCA review 35%, answered accuracy 97.7%, species-level answers 43%; flat review 33%, 89.6%, 67%. Calibration on iNat and test on LILA: coverage 0.73 vs 0.90. Fifty field images suffice for calibration. Tree-mass: 100% review at α ≤ 0.10 (negative result).

### 3.6 Data scaling (`exp06`)
iNat-trained: in-domain 0.553 / 0.660 / 0.821 / 0.854 / 0.891 / 0.911 / 0.917 and LILA 0.419 / 0.528 / 0.613 / 0.659 / 0.692 / 0.703 / 0.705 at 5 / 10 / 25 / 50 / 100 / 200 / max (≈ 235). LILA-trained 6-way: 0.746 / 0.844 / 0.872 / 0.888 / 0.897 / 0.902 at 25 / 100 / 250 / 500 / 1,000 / 2,000.

### 3.7 BioCLIP 2 and SpeciesNet (`exp07`, `exp07b`)
Small identical subsets (≤ 30 iNat train crops/class, 400 test crops, ≤ 50 LILA crops/class). BioCLIP 2 + same head vs DINOv2: 0.860 vs 0.840 (iNat), 0.716 vs 0.660 (iNat→LILA), 0.833 vs 0.779 (camera-disjoint); zero-shot 0.732 on LILA. SpeciesNet (no geofence): 67.6% species-correct on 587 LILA frames, 8.0% wrong, 12.6% rolled up to class level or above; 74.3% vs Dino 67.8% on the 534 frames MDv5a boxes.

### 3.8 MegaDetector v5a vs v6 (`exp08`)
764 empty + 587 animal-labelled frames. At 0.2: blank false positives 8.0% (v5a) vs 6.9% (v6c); animal-frame detection 91.0% vs 79.9%; at 1% blank false positives 74% vs 52%. End-to-end species accuracy with each detector's crops: 61.7% vs 58.4% of all animal frames. Licence: v6 YOLO weights AGPL-3.0 (from project documentation; verify before hosting).

## 4. Interpretation for the thesis

1. **Trust at a new site:** not without recalibration. The model loses ≈ 20 points, is overconfident, and its conformal guarantee breaks under shift.
2. **Knowing what it doesn't know:** partly. Unknown mammals — the case that matters — are barely separable; kNN/energy beat max-softmax but not by enough to be a stand-alone gate. Taxonomic abstention plus site-specific calibration is the more effective safeguard.
3. **Evaluation practice:** report sequence- and camera-disjoint results; audit augmentation pipelines for test leakage; separate background shortcut from mask geometry.
4. **Scale vs site:** more web photos plateau; ~100 field images per class gives more than all web data.

## 5. Limitations and open items

No Kaziranga images/site IDs/real night-IR; LILA labels are sequence-level; 14 of 32 species have ≥ 20 field frames; BioCLIP/SpeciesNet comparisons are small; only one MDv6 variant; CPU-only (no larger backbones/fine-tuning); the published 92.3% leak magnitude was reproduced on rebuilt data, not on the original files. See `SUMMARY.md` for the full list.

## 6. Reproducing

```
python3 -m venv .venv && . .venv/bin/activate && pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu \
    && pip install numpy pillow requests scikit-learn pandas matplotlib tqdm pyyaml joblib scipy megadetector open_clip_torch
# data (see LOG.md for the exact parallel invocations) then:
python experiments/exp00_baseline.py ; python experiments/exp01_lila_external.py ; python experiments/exp02_site_disjoint.py --set dense
python experiments/exp03_background_only.py ; python experiments/exp04_open_set.py ; python experiments/exp05_taxonomy_abstention.py
python experiments/exp06_data_scaling.py ; python experiments/exp07_bioclip2.py ; python experiments/exp07b_speciesnet.py ; python experiments/exp08b_compare.py
```
Wall-clock on 4 CPU cores was ≈ 30 h end to end (dominated by MegaDetector on CPU and feature extraction).


## 7. Addendum — Phase 1–2 work (shipped model, field options, ablations)

See `PLAN.md` (STATUS table), `LOG.md` and `ROADMAP.md`. Headline: the shipped probe is now `pipeline/models_clean_v2` (LILA 74.8 % / 0.746; +2.2 pt accuracy over the clean baseline), the batch tool supports burst averaging, species-at-camera records, unidentifiable / higher-taxon routing and label-free site adaptation (all validated against exp09 numbers, 14 unit/smoke tests), and the research additions are: mask-free background control (exp03b), Mondrian / cost-sensitive abstention (exp05b), region-data / partial-view / outlier-exposure ablations (exp10), BioCLIP-2 distillation (exp12). Open items are human- or data-dependent: expert re-labelling, species metadata review, pre-registration, partner data, GPUs.
